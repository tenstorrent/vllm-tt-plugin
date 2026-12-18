# TT Decode Reload Contract

Async device sampling deliberately allows the plugin's host token state to
trail the TT device by one decode step. Only the plugin runner knows whether
the host tensors are authoritative. A contract-aware tt-metal adapter declares
`decode_input_update_contract = 1` and receives four independent boolean
commands on every decode.

For model construction, forward-call arguments, output conversion, and state
ownership, see the [model-plugin interface](MODEL_INTERFACE.md).

## Commands

| Command | Required action |
| --- | --- |
| `reload_inputs` | Copy every forward input: token, position, RoPE inputs, and page tables. |
| `reload_page_table` | Copy only page-table inputs. Ignore when `reload_inputs` is true. |
| `reload_sampling_params` | Upload temperature, top-k/top-p, penalties, seeds, and logprob configuration. |
| `reset_sampling_state` | Rebuild mutable penalty and RNG state for the current request layout. |

`reload_inputs` already includes page tables, so the legal forward-input modes
are "everything", "page tables only", and "nothing". With `MambaSpec` groups,
`mamba_state` is a page-table input, and the plugin sets `reload_page_table`
when `mamba_state` changes while the page tables stay the same; see
[recurrent state blocks](MODEL_EXECUTION.md#recurrent-state-blocks). The plugin asserts that
`reload_inputs` and `reload_page_table` are never both true. It also asserts
that `reset_sampling_state` implies `reload_inputs`, because a sampler may align
seed counters from host positions only on a step that makes those positions
authoritative.

These are commands, not hints. A version-1 adapter must not replace them with
model-local sampling-mode checks, tensor comparisons, or prior-call
heuristics.

### Command defaults

The plugin sends all four commands explicitly on every version-1 decode. If an
adapter exposes defaults for direct callers, only the host-authoritative
defaults are safe: `reload_inputs=True` and the other three commands `False`.
An adapter that accepts arbitrary `**kwargs` must still reject the legacy
`reset_batch` keyword after declaring version 1, so an older plugin fails
loudly instead of silently taking an unintended reload path.

`decode_layout_changed` is internal plugin lifecycle state. The runner
translates it into the four commands for version 1 and into the historical
`reset_batch` keyword for a legacy device-sampling call. It is not forwarded to
a version-1 adapter.

`slot_remap` is data rather than reload policy. `remap[i] = j` means row `i`
reads the state currently in slot `j`. It is an absolute permutation, not a
delta, and applying it twice is incorrect. The standalone plugin sends it for
both host- and device-sampling decode, including to legacy adapters, because
model-owned recurrent, convolution, or RoPE state remains slot-indexed even
when sampling runs on the host. Every slot-owning subsystem, including a
temporarily dormant device sampler, must apply the remap exactly once before it
reads that state. A full forward-input reload does not implicitly remap model
or sampling state.

The indices belong to the submission that carries them. For ordinary and
standard-DP execution they are local to that independent runner's slot space.
For single-process lane-DP they index the one merged lane batch. There is no
cross-rank/global standard-DP remap and no rebasing between ranks.

Two superficially reasonable implementations are wrong:

1. **Deliver only during device sampling.** Host sampling can still compact or
   reassign rows. Withholding the remap leaves model-owned recurrent,
   convolution, or cached RoPE state attached to the previous request.
2. **Apply only inside the active device sampler.** Delivering the remap during
   host sampling is insufficient if dormant seed/RNG/penalty state ignores it.
   A later return to device sampling then resumes another request's state.

Every slot-addressable subsystem must therefore consume each supplied remap
exactly once on the accepted decode that carries it. State that is not
addressable by vLLM slot is exempt because it cannot be moved. The known
example is unseeded on-device RNG: its
state lives in per-core hardware PRNG registers with no slot-to-slot gather
primitive. The adapter must document such state and reset/reinitialize it on a
commanded sampling-state transition; the exemption never permits silently
ignoring state that does have a move primitive.

The plugin derives a remap while building the input but advances its state-slot
ownership map only after `decode_forward` accepts the submission. Advancing it
earlier would make a raised call claim a gather the device never ran and would
derive every later remap from a false layout. The sticky layout-change signal is
retired at the same accepted-submission boundary.

Prefill placement is explicit through `empty_slots`: it initializes a new or
resumed request's state in its scheduler-owned destination slot. Lane-DP keeps
live decode rows stable, so merely omitting a live request from a prefill step
does not constitute a layout change.

During lane decode, `TTLaneInputBatch` keeps requests with incomplete prefill or replay at position `-1`, with token `0` and zero page tables. `TTLaneInputBatch` retains prefill status across scheduler omission; an omitted ordinary decoder keeps its own page tables even if completed output has advanced beyond its computed-token snapshot. Prefill submission invalidates resident inputs, and row ownership changes invalidate the layout, so the next decode reloads inactive positions together with zero page tables. A page-table-only refresh must not turn a row inactive while its device position remains active.

A remap describes only continuing ownership: new slot `i` takes existing state
from old slot `j`. It has no "new request / no predecessor" sentinel. When a
newly admitted request takes a slot formerly owned by another request, prefill
and `empty_slots` initialize its model state. `decode_layout_changed` records
the transition so the next device-sampling decode rebuilds sampling state from
authoritative parameters. Continuing requests that move during the same
transition are still represented by `slot_remap`.

## Modes

- **Host sampling:** tt-metal returns logits and vLLM selects the token. Host
  token and position tensors are authoritative, so every decode fully reloads
  forward inputs.
- **Device sampling:** tt-metal selects the token. A supporting adapter writes
  the selected token into the persistent token buffer for the next decode and
  advances its persistent position in the forward trace.
- **Transition decode:** the first decode; the first decode after prefill; the
  first ordinary decode after a speculative verification or after an ordinary
  decode the model's drafter answered from the host
  ([SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md) section 4d); a
  request-layout, sampling-mode, or resume transition. Pending work is drained
  and applied first, then host-authoritative inputs and required sampling
  state are reloaded.
- **Chunked-prefill continuation:** a later prompt chunk for a request already
  present in the persistent batch. Membership can remain unchanged, so the
  plugin classifies it using the scheduler's context-phase marker rather than
  a token-count heuristic. A final prompt chunk can contain one token, while a
  speculative decode may schedule several.
- **Steady device decode:** request layout and sampling mode remain unchanged
  after a valid device-sampling decode. Token and position stay resident and a
  full input reload is omitted.
- **Page-table-only refresh:** a steady device decode whose allocated KV block
  mapping changed. Only page-table trace inputs are copied; token, position,
  and RoPE state remain untouched.

## Transition table

| Transition | Inputs | Page only | Sampling params | Sampling state |
| --- | ---: | ---: | ---: | ---: |
| First decode or prefill → decode | reload | no | reload on device | reset on device |
| Request add/remove/reuse/condense, preemption, or resume | reload | no | reload on device | reset on device |
| Chunked-prefill continuation | reload | no | reload on device | reset on device |
| Speculative verification → ordinary decode | reload | no | reload on device | reset on device |
| Drafter-answered ordinary decode → ordinary decode | reload | no | reload on device | reset on device |
| Decode accepted but its read raised → ordinary decode | reload | no | reload on device | reset on device |
| Host → device sampling | reload | no | reload | reset |
| Steady host sampling | reload every step | no | n/a | n/a |
| Steady device sampling | keep resident | only if allocation changed | keep | keep |
| Decode tracing disabled | reload every step | no | on transition | on transition |
| Adapter without `supports_async_decode` | reload every step | no | on transition | on transition |

Any transition requiring full inputs or sampling-state mutation drains pending
decode work first. Complete a pending step before the batch layout changes.
Lane output extraction needs the layout used to submit that step. Apply its
token only after the next `SchedulerOutput` updates request state. Apply all
valid tokens before building reload inputs from host state.

"Publish" means that a decode result stays visible to vLLM. "Apply" means that
the runner adds its token to local request state. The plugin uses these rules:

- Normal result for a live request: publish and apply.
- Ordinary preemption or resume: publish and apply.
- Forced-reset result: publish, but do not apply. vLLM discards it.
- Request already finished or aborted: remove any late result and do not apply
  it. The result that ended the request was already accepted.

An ordinary preemption does not invalidate an in-flight decode. Its forward
completed before the KV blocks were reused, so its token is valid. vLLM marks
that output stale: it sets `Request.num_stale_output_tokens` to the request's
in-flight scheduled tokens and resets `num_output_placeholders` to zero. The
stale output is still delivered and accepted, because `drop_stale_output` stays
false. The scheduler does not resume the request until that deliverable stale
output has drained (`num_stale_output_tokens` is zero). Resumed prefill
therefore includes the token and gets a new output placeholder. This prevents
two physical results from using one placeholder. It also prevents an extra
sample from advancing seeded RNG state.

A forced prefix-cache reset calls
`reset_prefix_cache(reset_running_requests=True)`. It preempts live requests so
all KV blocks can be freed, with `drop_stale_output` set. vLLM resumes each
request from committed token history in the same step and drops its stale
output instead of delivering it. The two sides count different units:

- vLLM's `num_stale_output_tokens` counts scheduled tokens. Each step's output
  reduces it by the number of tokens scheduled in that step.
- The plugin's forced-reset discard counts count output frames. One TT output
  frame can carry several tokens, for example 1+K with speculative decoding.

The plugin keeps forced-reset results visible to vLLM, which drops them, but
does not add their tokens to local request state. This control path is used by
an explicit live-request reset or by pause/sleep with cache clearing. Normal
completion, ordinary scheduler preemption, and cache eviction do not use it. An
ordinary `reset_prefix_cache()` only succeeds when no running request holds KV
blocks.

Under upstream async scheduling, a synchronously sampled final-prefill result
uses the same deferred state-apply queue as an async decode result. This lets a
forced reset reject its token before the runner adds it to local state.
Page-table-only refresh remains overlap-safe because page tables come from the
current scheduler allocation even when token and position tensors are stale.

## Host sampling output and selective reads

Host sampling can reduce CPU work by processing only the scheduled rows.
These output capabilities are independent of `decode_input_update_contract`:

| Model capability | Default | Required adapter support |
| --- | --- | --- |
| `supports_compact_host_logits` | `False` | `process_decode_output_host` accepts `sample_rows` and returns logits in that order. |
| `supports_selective_host_readback` | `False` | `read_decode_output` also accepts `sample_rows` and retains the data needed to complete the selected read. |

An adapter that declares selective readback must also declare compact host
logits support. Compact host logits alone permit a full device read followed
by host compaction. These capabilities do not change device sampling or the
rules for reloading forward inputs.

### Row selection

The current plugin supplies `sample_rows` for lane-DP host sampling when no
active slot-indexed or custom logits processor requires the full slot layout.
The indices belong to the merged lane batch for that submission. They are
not tensor-parallel shard indices or global indices across independent runners.

`sample_rows` is a nonempty list of unique, valid slot indices. The list can
contain gaps and need not be sorted. Output row `i` must represent slot
`sample_rows[i]`. An adapter may gather or slice device data internally, but
must preserve this order in its final output. It must reject invalid indices.

### Adapter callbacks

For a selective read, the plugin calls:

```python
host_output, read_events = model.read_decode_output(
    tt_output, async_read=True, sample_rows=sample_rows
)
```

The plugin stores the selected rows as an immutable tuple in the submission.
It rejects a different row list at finalization. The adapter must retain any
temporary device slices and host transfer buffers until the read completes.
Each returned event must cover the corresponding transfer. The plugin waits
for these events before it processes the host output.

For selective reads, `host_output` must be an adapter-owned handle that requires
`process_decode_output_host`. A plain PyTorch tensor or a tuple of PyTorch
tensors bypasses that callback. Such values use the existing full slot path
and cannot carry compact rows through this interface.

Host processing then uses the same row list:

```python
logits = model.process_decode_output_host(
    host_output, is_tokens=False, sample_rows=sample_rows
)
```

The callback returns a CPU logits tensor, or `(logits, None)` when its normal
interface returns a pair. For `N` selected rows and vocabulary size `V`, the
shape must be `[N, V]` or `[N, 1, V]`. The last dimension must contain the real
vocabulary without padding. FP32 output avoids a later conversion for sampling.
The returned tensor must own writable storage independent of any buffer that
the adapter reuses or that another request can modify. The host sampler may
modify logits in place.

The plugin wraps this result in `TTCompactedHostLogits`, with the captured row
tuple. Extraction verifies the row order and count before sampling. Sampling
metadata, output history, token constraints, and grammar masks must use that
same order. Host sampling computes its own logprobs on this path. An adapter
must not discard model-provided logprobs to enter it.

### Full slot fallback

Adapters without these capabilities keep their existing callback signatures.
The plugin omits `sample_rows` during device sampling and when active or custom
logits processors require persistent slot indices. Such requests use the full
slot layout, including gaps. Compact-logit support must therefore retain the
adapter's existing behavior when `sample_rows` is absent.

The plugin fixes selective transfer rows before starting the read. A later
metadata change cannot change which rows the adapter transferred. Extraction
rejects compact output if the processor state then requires the full layout.

Model-interface tests must cover unsorted rows, gaps, asynchronous completion,
and mismatched row lists. They must also cover adapters without either
capability, device sampling, and active/custom processor fallback.

## Host input authority

The `tokens` and `start_pos` arguments are authoritative only when
`reload_inputs` is true. When it is false they are deliberately one step
behind. An adapter must derive no forward inputs, sampling state, or RNG
counters from `tokens` or `start_pos` when `reload_inputs=False`.

For example, an adapter that ties seeded sampling to the absolute decode
position must align its counter from `start_pos` on a reloading step and then
advance its resident counter exactly once per sampled token. Re-reading stale
`start_pos` on a steady step makes a seeded stream depend on async readback
timing and batch composition.

This holds after an ordinary decode the model answered from its drafter
([SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md) section 4d) as after any
other step. The runner makes the next ordinary decode a reloading transition
(table above), so an adapter whose decode trace keeps tokens and positions
resident refills them from that reload; it must not refill them from the
`tokens` of a step sent `reload_inputs=False`.

## Correctness invariant

Immediately after device-sampling step `k`, the resident token slot contains
sampled token `t_k` and the resident position is the position at which `t_k`
must be consumed by step `k+1`.

The base case is a full reload. Before issuing it, the runner finalizes the
older step, suppresses late results for request IDs already reported finished,
excludes explicitly marked forced-reset results from runner state, and applies
every accepted token, including an ordinary preemption's in-flight token, to
host request state. It then copies the authoritative token, position, layout,
and requested sampling state.

For the induction step, a steady device decode issues no full or
sampling-state reload. The trace consumes resident `t_k`, writes exactly one KV
position, advances position once, and sampling writes `t_(k+1)` back to the
persistent token slot. Readback is observational and may finish later. A
page-table-only copy can change KV addressing but cannot overwrite resident
token or position state.

Host sampling always returns to the base case. Prefill and request-layout,
sampling-mode, preemption, and resume transitions also break the steady
invariant and re-establish it through a drain and full reload.

By default, upstream vLLM adds a random suffix to each external request ID
before scheduling. An abort and resubmit therefore gets a new runner ID. The
upstream `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION` setting disables this safety;
when it is set, the caller must keep active and resubmitted IDs unique.

When `SchedulerOutput` reports that a request is finished, the plugin removes
any later result that vLLM has not consumed and does not add its token to runner
state. The result that finished the request was already accepted. Ordinary
preemption does not suppress its in-flight result. vLLM delivers that stale
output and does not resume the request until it has drained. Resumed prefill
therefore includes the accepted token and owns a new placeholder for its next
result.

Forced-reset discard counts are scheduler-owned sidecar metadata on
`SchedulerOutput`. They count output frames, not tokens, and prevent
runner-state updates for only the newest counted results. The results stay
visible to vLLM, which drops them itself.

## Requirements for `decode_input_update_contract = 1`

Every version-1 adapter must satisfy these requirements, whether or not it
advertises async decode:

1. **Exact command handling:** honor all four commands independently and reject
   unsupported combinations loudly instead of adding a heuristic fallback.
2. **Sampling-state ordering:** apply slot remaps before parameter/state reset;
   reset RNG and penalty state only when requested; advance seed state once per
   sampled token; initialize and upload it even when both the requested and
   cached seed are `None`. Explicitly seeded, slot-addressable counters follow
   the request through a remap. Unseeded per-core PRNG state cannot move and is
   instead reinitialized on a commanded reset.
3. **Complete slot remapping:** apply each remap exactly once to all persistent
   state indexed by the vLLM slot, including model recurrent/conv state and a
   dormant device sampler during host sampling.
4. **Stable-buffer lifetime:** keep persistent forward and sampling buffers
   valid through readback and until an explicit command replaces them.

### Partial adapters

An adapter that structurally requires `reload_inputs=True` can still implement
version 1 if it leaves `supports_async_decode` false and rejects any unsupported
resident combination. Silently treating `reload_inputs=False` as true is not a
compatible fallback.

## Additional requirements for `supports_async_decode`

For a version-1 adapter, set
`model_capabilities["supports_async_decode"] = True` only when all of the
following are true:

1. **Split submission and readback:** `decode_forward(...,
   read_from_device=False)` submits without synchronizing, and
   `read_decode_output(..., async_read=True)` can read that exact submission
   later. Readback must not sample, advance position, or mutate decode state.
2. **Persistent token feedback:** device sampling writes the selected token
   into the same persistent token buffer consumed by the next decode.
3. **One position advance:** each successful decode forward advances the
   resident position exactly once. Sampling and readback do not advance it.
4. **Independent page-table refresh:** changed page tables can be uploaded
   without copying or rebinding token, position, or RoPE inputs.
5. **Host input authority:** treat `tokens`, `start_pos`, and RoPE host inputs
   as stale whenever `reload_inputs=False`; derive no forward or sampling state
   from them on that step.

The capability is fail-closed. Without it, the plugin disables async scheduling
for that model and requests a full forward-input reload on every version-1
decode.

This document defines the ordinary single-token decode contract only: a launch
that also configures speculative decoding adds a wider verify call, a
`supports_async_spec_decode` capability and the step-selection and KV
reservation rules that go with them, all stated in
[SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md).

For a speculative verification step, `TTAsyncDecodeController.plan_decode_reload`
always sets `reload_inputs=True`: `TTModelRunner` builds the candidate block
from the current drafts and each request's last committed token.
`TTAsyncDecodeController` drains pending work before verification and marks
deferred verification output as ineligible for overlap. Deferred readback
therefore does not imply concurrent verification steps. A speculative launch
can also issue ordinary width-1 decode steps when the admitted model supports
that transition; those ordinary steps follow the reload rules in this
document. The first of them after a verification is a transition decode: the
verification commits a number of tokens the host decides after the forward and
writes none of them into the resident token and position buffers, which still
hold what the last ordinary decode fed back. See [Generic speculative decoding](SCHEDULING.md#generic-speculative-decoding)
for step selection and [Model capabilities](MODEL_CAPABILITIES.md) for the
separate ordinary and speculative async declarations.

## Negotiation and rollout

Adapters opt in with `decode_input_update_contract = 1`. Missing or zero means
legacy mode: the plugin omits the four new keywords, translates the internal
layout signal to `reset_batch` on device-sampling calls, preserves the
adapter's previous overlap behavior, and emits a one-time warning. Existing
standalone-plugin `slot_remap` delivery in both sampling modes is unchanged.
The exact v0 drain points are also preserved: new v1 residency, sampling-mode,
and context-phase checks do not make a legacy adapter drain more often.
Contract version does not select async scheduling. The platform gates it on
`supports_async_decode`; both standard-DP ranks and lane-DP runners have a local
`data_parallel_size` of one and retain their existing eligibility. TT rejects
the remaining upstream case that would expose `data_parallel_size > 1` to a
runner: standard-DP MoE.

| Plugin | tt-metal adapter | Result |
| --- | --- | --- |
| Old | Legacy / version 0 | Existing behavior |
| New | Legacy / version 0 | Compatibility behavior plus warning |
| New | Version 1+ | Explicit commands and eligible resident overlap |
| Old | Strict version 1 | Unsupported: required commands are absent |

This permits the plugin change to merge before tt-metal adapters are migrated.
`supports_async_decode` remains independent of protocol version: it certifies
resident decode behavior, while `decode_input_update_contract` selects the call
interface.

### Marker placement and inheritance

The marker belongs on the vLLM-facing generator implementation that executes
the commands. Subclasses inherit both the implementation and marker. Moving a
marker onto a shared base changes the opt-in set, so every existing subclass
must be audited first. A subclass that overrides `decode_forward` no longer
inherits the behavior the marker attests to: the override must execute every
command itself or set `decode_input_update_contract = 0` and remain legacy.
Merely re-declaring the marker does not make an override conformant.

Versions greater than 1 must remain backward-compatible supersets of version
1. A later adapter cannot require a new keyword from this plugin because there
is no reverse handshake. Any added command must be keyword-only with a default
that reproduces version-1 behavior; a breaking interface needs a distinct
negotiation key or supported-version range.

Standard multi-process DP needs no TT-specific negotiation. Upstream vLLM runs
one independent scheduler, plugin runner, model, TT mesh, and async submission
stream per DP rank, so each rank plans and applies its own reload commands. No
rank combines inputs or votes on overlap. Single-process lane-DP is separate:
it submits one merged stable-slot device batch and uses the lane coordinator's
exact `TTStepPlan` layout transition. It likewise has no process gather/scatter
or cross-rank vote.

The paired tt-metal implementation initializes decode-only seed state
unconditionally when `reset_sampling_state=True`, including `seed=None`. It
implements the same correctness fix as tt-metal#51556 but does not depend on
that PR.
