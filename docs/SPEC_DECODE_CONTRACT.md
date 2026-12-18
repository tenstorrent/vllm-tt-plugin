# Speculative decoding: what a tt-metal model must implement

This is the model-side contract the plugin admits against. A tt-metal model
class that wants speculative decoding through this plugin implements everything
below. The plugin side that reads it is
`src/vllm_tt_plugin/spec_admission.py`, and the value types it exchanges are
`src/vllm_tt_plugin/spec_decode.py`.

The design this implements is
https://github.com/tenstorrent/vllm-tt-plugin/issues/110. For launch settings and
current model adapters, see [Speculative decoding](SPECULATIVE_DECODING.md).
For every `model_capabilities` key consumed by the plugin, see
[MODEL_CAPABILITIES.md](MODEL_CAPABILITIES.md).
For common model construction, KV allocation, execution, and lifecycle hooks,
start with the [model-plugin interface](MODEL_INTERFACE.md).

## Status

Plugin `main` includes configuration admission, candidate construction, greedy
and sampled acceptance and model-owned proposals. A model implementing this contract can
serve speculative decoding within the following execution limits:

- two drafting methods: **`ngram`**, which runs on the host and needs no
  model-side proposer (the target still implements `spec_plan` and verification),
  and **`custom_class`**, which is the model's own drafter
  proposing on device through `propose_draft_tokens`. Every other method vLLM
  knows is refused at configuration time rather than admitted to draft
  nothing.
- three accept modes, **`argmax_ids`**, **`logits`** and **`fused_sample`**,
  chosen per step from what the model declares (section 4h). A plan must
  offer at least one of them. `fused_sample` stands in for `argmax_ids` on a
  model that offers it: it certifies the same rows, and the runner takes the
  device's committed ids as the walk's result, so a model may commit more
  tokens per call than the drafts it was sent (several device steps per
  call), at most the block's `1 + effective_k` columns. Section 4f states
  the KV the scheduler reserves for such a call, what a commit past the
  drafts does to vLLM's counters, and why such a plan is served with
  synchronous scheduling only. An ordinary narrow decode does not send
  `spec_mode`.
- **speculation for every admitted request, on a model serving `logits`.** The
  runner rejection-samples each verify row on the host against the target
  distribution under the row's own temperature, top-k, top-p, presence,
  frequency and repetition penalties and seed, its grammar bitmask,
  `allowed_token_ids`, `bad_words` and `min_tokens`, and returns the logprobs
  of every committed token (section 4h). These are the controls upstream's
  rejection sampler applies under speculation.
- **speculation for greedy requests only, on a model serving only
  `argmax_ids`.** That accept walk compares token ids and never sees logits,
  so it can certify only an argmax continuation. On such a model declaring
  `supports_narrow_decode`, a request with a non-zero temperature or a penalty
  is admitted and decoded without speculation:
  `TTModelRunner._publish_draft` offers no drafts for it, and every step it is
  part of runs as the ordinary decode, so it is never answered with the target
  argmax (on a model declaring `spec_ids_are_sampled` a non-zero temperature
  alone no longer rules a request out on a device-sampled step: section 4d,
  rule 2). On such a model without `supports_narrow_decode` every decode step
  is a verify, so such a request is refused per request. `min_p`, `top_p` and
  `top_k` alone do not change the argmax, so they do not stop a request
  speculating. Section 4d.
- on a plan without the `logits` accept mode (`argmax_ids` or `fused_sample`
  only), a request carrying logprobs, structured output, `bad_words`,
  `allowed_token_ids` or a nonzero `min_tokens` is refused per request: such a
  verify cannot apply those, so it would answer the request without them.
  Structured output is the exception on a launch whose SpecPlan keeps
  `supports_narrow_decode`: such a request is admitted and decoded without
  speculation like a sampled one, and its ordinary decode applies the
  grammar (section 4d, rule 2). In both modes `logit_bias` is refused. vLLM's
  own request validation refuses `logit_bias`, and a `min_p` above 1e-5, whenever
  speculation is configured, before the plugin sees the request. The plugin's
  `build_logitsprocs` builds no min_p processor for a speculating launch, so a
  smaller `min_p` has no effect, and it refuses custom logits processors
  (`--logits-processors`) when `TTModelRunner` is constructed. A launch
  whose `argmax_ids` verifies can carry a device token mask admits structured
  output, `bad_words`, `allowed_token_ids` and `min_tokens` (section 4j).
- **ordinary decode steps inside a speculating launch**, for a model
  declaring `supports_narrow_decode`: a step with nothing to verify is sent as
  that model's own decode call and can overlap, so configuring speculation does
  not cost a server its asynchronous batched decoding. Section 4d.
- both decode tails. The **synchronous** tail accepts and commits inside the
  step. The **asynchronous** tail defers: acceptance is walked where the
  readback completes, and the commit and the next proposal run on the engine
  thread at the top of the following step. A launch combining speculation with
  asynchronous scheduling is admitted only for a model declaring
  `supports_async_spec_decode`, which is about the model's readback and hidden
  handle rather than about step order: a speculative step never overlaps the
  next one, so verify, accept and propose stay ordered per request.
- **both batch layouts**: the front-packed batch of single-process and
  standard-DP execution, and the slot batch of single-process lane-DP. A lane
  verify is the slot batch widened, with the scheduled slots as its live rows
  and every other slot a padding row between them (section 4), so a lane
  adapter sees the `[B, 1+K]` block in the slot order its plain lane decode
  already uses.

`resolve_speculative_plan` rejects unsupported speculative configurations.
`TTPlatform.validate_request` rejects request controls that the speculative
launch cannot apply. Each of those refusals raises with the offending values.
Only vLLM's Python frontend calls it, so `TTPlatform.check_and_update_config`
refuses a speculative launch with `VLLM_USE_RUST_FRONTEND=1`. The one
exception does not raise: on a model that does not serve `logits` but declares
`supports_narrow_decode`, temperature and penalties suppress draft publication
and keep every step they are part of an ordinary decode, which uses the
selected model's normal sampling path (section 4d). Separately, `TTPlatform`
can disable async scheduling when `supports_async_decode` is absent (section
4c). Use of `DraftOutput.draft_scores` and a scheduler-owned paged drafter
cache each need their own execution path before the matching refusal can go.

The plugin's `logits` path is validated against tt-metal's
`DummySpecDecodeModel` (host tests in `tests/spec/`, server tests in
`tests/tt/spec/test_sampled_speculation.py`). No production tt-metal model
declares `logits` yet, so lossless sampled speculation is not available for a
production model until its adapter returns full-vocabulary verify logits and
is validated on a device.

## 1. Capability declarations

Speculative decoding uses the entries below together with the ordinary
`supports_async_decode` capability. Absent keys default as shown.
`supports_async_decode` is checked for every asynchronous launch, including
launches without `speculative_config`.

| Key | Default | Meaning |
| --- | --- | --- |
| `supports_spec_decode` | `False` | Master gate. Absent means the model cannot serve any speculative configuration. |
| `spec_requirements` | `[]` | What the drafter can serve: `device_propose`, `hidden_feed`, `drafter_scores`, `paged_drafter_cache`. |
| `spec_hidden_handoff` | `[]` | How the target hidden state reaches a device drafter: `on_device`, `roundtrip`. Required when `speculative_config.method` needs `hidden_feed`. |
| `output_tokens_per_step` | `1` | Must stay `1`. A value above 1 selects the block-output rail, which cannot be combined with speculation. |
| `spec_ids_are_sampled` | `False` | On a device-sampled step an `argmax_ids` verify returns the device sampler's draws: for a drafted row one draw per candidate column under the row's own temperature, top-k, top-p and seed, for an undrafted row the plain decode's own draw. The id walk is then exact rejection sampling against the drafts, so a sampled request is speculable on such a step (a penalised one stays plain unless the model also declares `supports_spec_device_penalties`: the draws carry no penalty history otherwise). On a model that serves both modes the device draws take precedence over the host `logits` walk on a device-sampled step: `_spec_mode_for_step` picks `argmax_ids` where it picked `logits` before (section 4d, rule 2). Greedy rows stay the target argmax; a host-sampled step certifies nothing it did not before. |
| `supports_spec_device_mask` | `False` | An `argmax_ids` verify of a device-sampled step may defer its sampling to `sample_tokens` and draw every column of a row from the target masked by a packed token mask: the grammar bitmask with `allowed_token_ids`, `bad_words` and a pending `min_tokens`. Such rows are then certifiable by the id walk, on a plan offering `argmax_ids` (also beside `fused_sample`). Section 4j. |
| `supports_spec_device_penalties` | `False` | Requires `spec_ids_are_sampled`. On a device-sampled step the model applies a row's presence, frequency and repetition penalties to every column it answers, drawn or greedy, scoring column `t` after the row's committed output and its first `t` drafts, so a penalised request is speculable on such a step and its verify stays `argmax_ids` (section 4l). |
| `supports_async_decode` | `False` | Ordinary decode supports split submission/readback and the applicable decode reload contract. The platform disables async scheduling when this capability is absent. |
| `supports_async_spec_decode` | `False` | Verification output and any hidden handle remain valid through deferred readback and proposal: see section 4c. Required when speculation is configured and async scheduling remains enabled after the ordinary capability check. |
| `supports_spec_device_logprobs` | `False` | An `argmax_ids` verify sent `spec_num_logprobs` returns a `SpecLogprobs` payload with its ids, so a request with `logprobs` 0 to 20 stays on `argmax_ids` verifies and chains: see section 4k. |
| `supports_spec_device_top_p` | `False` | An `argmax_ids` verify of a device-sampled step draws a sampled row with top-k off and `top_p` below 1 from the full-vocabulary nucleus, so such a row stays on device verifies that never chain: see section 4m. |

A model never names a vLLM speculative method. The plugin owns the mapping from
a method name to the requirements that method places on the model, so a new
upstream method is a plugin change rather than a model release.

## 1a. What each static declaration promises, and what it does not

Five declarations decide, before any request arrives, which call shapes a
launch can use at all. The model states each one once, at configuration time,
and the plugin does not revise it while the server runs. None of the five
names a batch size, and none of them turns asynchronous scheduling on. A model
author can predict which input shape the plugin sends from these five plus the
per-step `DraftOutput.num_valid` counts of section 4b, without reading any
other model's adapter.

**`SpecPlan.supports_narrow_decode`** is a field of the `SpecPlan` the model's
`spec_plan` classmethod returns, not a `model_capabilities` key.
`supports_narrow_decode=True` promises two things: the model's
`decode_forward` also serves the ordinary `[B, 1]` decode call of section 4
inside a launch that is otherwise speculating, and the adapter keeps or
rebuilds whatever drafter state a later `propose_draft_tokens` call needs
across such a step. `supports_narrow_decode` selects no batch size at which
the plugin changes shape, enables no asynchronous scheduling, and does not
promise that any step will actually be narrow:
`vllm_tt_plugin.model_runner._step_verifies` decides that per step, from the
runtime values of section 4d. `resolve_speculative_plan` revokes
`supports_narrow_decode` in the plan it returns for exactly one declared
pairing, named under `spec_hidden_handoff` below. The plan's value decides
per-request admission too: a launch whose plan does not keep
`supports_narrow_decode` refuses a request with a non-zero temperature or a
penalty (section 4d).

**`supports_async_decode`** is a `model_capabilities` key, and it is not
speculative. It promises the split submission and readback of an ordinary
decode plus the resident-input behavior of
[DECODE_RELOAD_CONTRACT.md](DECODE_RELOAD_CONTRACT.md). `TTPlatform` reads it
for every launch: when the operator asked for asynchronous scheduling and the
model does not declare `supports_async_decode`, `TTPlatform` logs a warning
and sets `scheduler_config.async_scheduling=False`. Declaring it does not
switch asynchronous scheduling on either. The operator still has to ask for
it, and the per-step overlap decision still belongs to
`TTAsyncDecodeController`.

**`supports_async_spec_decode`** is a `model_capabilities` key. It promises
that `read_decode_output` serves a verify's return in its mode, `[B, 1+K]` ids
or `[B, 1+K, V]` logits, whose committed length the host decides after the
forward returns, and that the
`VerifyOutput.hidden` handle stays valid until the next step's
`propose_draft_tokens` consumes it. `TTPlatform` requires it only when
`speculative_config` is set and `scheduler_config.async_scheduling` is still
true after the `supports_async_decode` check. It does not authorize one verify
to overlap another, and it promises no speedup. Section 4c gives the check
order.

**`spec_requirements`** is a `model_capabilities` key naming what the model's
drafter can serve: `device_propose`, `hidden_feed`, `drafter_scores`,
`paged_drafter_cache`. `resolve_speculative_plan` compares it against what the
requested speculative method requires and raises naming the missing entries.
It describes the drafter's needs; it does not say when the drafter will offer
drafts.

**`spec_hidden_handoff`** is a `model_capabilities` key naming how the target
hidden state reaches the drafter: `on_device`, `roundtrip`.
`resolve_speculative_plan` requires it to be non-empty whenever `hidden_feed`
is required by `speculative_config.method` or declared by the model.
`resolve_speculative_plan` also reads `spec_requirements` and
`spec_hidden_handoff` together for the model-owned drafter (`custom_class`):
a model declaring `hidden_feed` and `roundtrip` gets its plan back without
`supports_narrow_decode`, for the whole launch, because an ordinary decode
returns no `VerifyOutput` and so hands that drafter no hidden handle. A model
declaring `on_device`, or declaring no `hidden_feed`, keeps
`supports_narrow_decode`. The decision is made at configuration time rather
than when the model loads, because per-request admission runs in the
front-end process, where no model is loaded.

None of the five is evidence. Each is a statement by the model author that the
adapter behaves that way. The plugin enforces shapes, dtypes and value ranges
at run time; it enforces nothing about whether the adapter's drafter state
actually survives a step it promised to survive.

## 2. The `spec_plan` classmethod

```python
@classmethod
def spec_plan(cls, vllm_config, max_num_seqs: int, requested_k: int) -> SpecPlan | SpecReject
```

Called once per process at configuration time, before any instance exists. The
plugin calls it positionally, so parameter names are not part of the contract.

**Arguments.** `max_num_seqs` is the concurrency the plan is dimensioned
against, and it is the value that is final for the launch, after the platform
has folded data parallelism into lanes: in lane mode the folded total across
lanes, not one lane's share, because one device launch verifies every lane's
rows together. `k_by_rows` is read against the live rows of the whole lane
batch for the same reason. `requested_k` is the operator's
`num_speculative_tokens`.

**Tenstorrent platform state on `vllm_config` is not guaranteed during
`spec_plan`.** A `spec_plan` implementation must not depend on
`get_tt_output_tokens_per_step`, `get_tt_data_parallel_size`, or other
`get_tt_*` helpers. Some platform values may already exist in a particular
call path, but speculative admission does not guarantee complete resolved TT
state. Use the supplied `max_num_seqs`, `requested_k`, and ordinary
`vllm_config` fields to determine feasibility.

**Returns** a `SpecPlan` when the model can serve that point, or a `SpecReject`
when it cannot. It must not raise, and it must not return anything else.

**Rules the plugin enforces.** `effective_k` must not exceed `requested_k`; a
model that can serve less returns a lower value and a model that can serve
nothing returns `SpecReject`. `drafter_state` must not be `paged`, which needs
a scheduler-owned drafter cache the plugin does not yet allocate.
`accept_modes` must include `argmax_ids`, `logits` or `fused_sample`, the
return formats the runner executes. A `fused_sample` verify returns
`accepted_token_ids` `[B, 1+K]` (each row's committed prefix, its tail padded
with `PLACEHOLDER_TOKEN_ID`; every submitted row, each committing at least its
column 0, a padding row included, and at least one and at most `1+K` columns)
and `accepted_counts` `[B]` in `[1, 1+K]`, which must agree;
the runner refuses an answer that breaks any of these, and commits the
prefixes as they are, under the certification rules
of `argmax_ids`. The runner reads both on the host as soon as `decode_forward`
returns, before any `read_decode_output`, so they are host tensors even on a
`read_from_device=False` call: the commit is complete when the verify
returns. Declaring `logits` enables sampled speculation for
every request admission lets through (section 4h); declaring both lets a greedy
step keep the smaller `argmax_ids` readback. A non-empty `k_by_rows` must reach
`max_num_seqs`: its last `max_rows` must be at least `max_num_seqs`, so that
every live batch size the launch admits has a draft cap.

**`SpecReject.supported_k`** carries the draft lengths that would have worked at
that concurrency, and the plugin quotes it to the operator. Populate it.

## 3. `SpecPlan` fields

See `src/vllm_tt_plugin/spec_decode.py` for the authoritative definitions and
their validation. In summary: `effective_k` is the draft length the model will
actually serve; `lanes_per_request` is the decode rows one speculating request
occupies, which is not a lane-DP lane; `extra_bytes_per_seq` and
`extra_bytes_per_token` are the device bytes a speculating request costs, fixed
and per KV token respectively; `accept_modes` names what the verify call
returns; `drafter_state` says where the drafter's own state lives;
`drafter_target_cache_requires` carries what a drafter sharing the target's
caches needs to stay true of them; `supports_narrow_decode` is the
second-call-shape promise of section 1a; and `k_by_rows` caps the drafts per
row by the number of live rows.

`k_by_rows` is optional. It is a tuple of `(max_rows, k)` entries in strictly
ascending `max_rows` order. `SpecPlan.draft_cap(R)` returns the `k` of the
first entry whose `max_rows` is at least `R`, and returns `effective_k` when
`k_by_rows` is empty. Every `k` is in `[1, effective_k]`, and at least one entry
has `k` equal to `effective_k`, because the platform publishes `effective_k` as
`num_speculative_tokens` and the scheduler reserves lookahead for that many
drafts. A model uses `k_by_rows` when its verify cost grows with rows times
columns: for example, `((4, 7), (8, 3))` gives up to 7 drafts per row to 1 to 4
live rows, and up to 3 drafts per row to 5 to 8 live rows. `k_by_rows` changes
only how many columns of a row are real. It does not change the call shape, so
it is not one of the static declarations of section 1a. Section 4 says how the
runner applies it.

`lanes_per_request`, `extra_bytes_per_seq` and `extra_bytes_per_token` are
declared but not yet budgeted against. The byte fields need a bytes-per-KV-token
conversion the block-count function does not have, and the row check needs the
runner. Declare them accurately anyway: they are what the budgeting will read.

## 4. What the runner sends on a decode step

For a verification step, `TTModelRunner` builds the candidate block described
below. Section 4d defines when a speculative launch instead uses ordinary
decode. `TTModelInput` carries the verification inputs as four values.

| Value | Shape | Meaning |
| --- | --- | --- |
| `input_tokens` | `[B, 1+K]` int32 | Column 0 is the row's last committed token; columns 1..K are its pending drafts |
| `input_positions` | `[B, 1+K]` int32 | Column j is that row's position for column j's token |
| `num_valid_drafts` | `[B]` int32 | How many of a row's K draft columns are real, in `[0, K]`, and never above `SpecPlan.draft_cap` for the step's live rows |
| `accepted_counts` | `[B]` int32 | How many tokens that row's previous step committed, in `[1, 1+K]` |

`B` is the padded decode batch, the same capacity a plain decode is padded to,
so the block carries rows for requests that do not exist. A padding row holds
token 0 and position -1 in every column, `num_valid_drafts` 0, and
`accepted_counts` 1.

In lane mode `B` is the slot batch, `lanes x per_lane` rows in slot order,
exactly as the plain lane decode submits it: a scheduled request's row is its
slot, and every other slot is the padding row described above, which sits
between live rows rather than after them. That holds for an occupied slot the
step did not schedule as much as for an empty one. The plain lane decode of a
launch that does not speculate fills such a slot with its real last token at
its real position, which is harmless there: decoding that row again is
idempotent. A verify or a proposal is not: a drafter keeping a session per
slot would advance a request the step commits nothing for, and the position
is the one thing that marks a row as owned by no request. So a speculating
launch sends the row inactive on every decode step, the ordinary decode of
section 4d included, and the request's next scheduled step rebuilds its row
from host state. The slot's page table stays its own; the row is inactive by
position. Nothing else differs between the layouts: the side tensors,
`spec_mode`, the return layout of section 6 and the proposal's rows are all
the slot batch's. One occupied slot is a gap on every launch, speculating or not: a slot whose request still has prefill work, a chunked prefill or the replay of a request resumed after preemption. `TTLaneInputBatch` tracks this status from placement, scheduled prefill/decode steps, and completed prefill chunks, retaining the status when the scheduler omits a request. The scheduler's computed-token snapshot can be stale for an omitted ordinary decoder whose completed output has advanced its token count; that difference does not make the decoder a replay. Decoding an actual prefill row again is not idempotent, since its last position's K / V is not written yet and its block table covers only the chunks so far, so it gets position -1 and no blocks. Prefill submission invalidates resident decode inputs, and row ownership changes invalidate the decode layout, so the next decode reloads the inactive positions together with the cleared tables. An omitted ordinary decoder keeps its valid tables and resident inputs.

A row with fewer than K valid drafts pads its own tail columns, and the cap is
per row: one request whose drafter ran short never shortens another request's
speculation. A padded column carries `PLACEHOLDER_TOKEN_ID` for the token and
-1 for the position, which is the same no-position marker a padding row
carries. A padded column must not be verified, and `num_valid_drafts` is what
says where a row's real columns stop.

A model that declares `SpecPlan.k_by_rows` also gets a cap that depends on the
batch. `TTModelRunner._prepare_model_inputs` calls `SpecPlan.draft_cap` with
the number of live rows in the step, without the padding rows, and
`TTModelRunner._spec_row_state` keeps at most that many drafts on each row. The
block stays `[B, 1+K]` wide, where K is `effective_k`, and the columns past the
cap are padded as on any other short row. With `k_by_rows=((4, 7), (8, 3))`, a
step with five live rows sends a `[B, 8]` block in which no row has a
`num_valid_drafts` entry above 3. The runner does not send the cap as a
separate argument: `num_valid_drafts` is the per-step signal.

`accepted_counts` is a count and not an index. It is never 0, it is 1 after a
prefill and after a non-speculating step, and a model selecting a per-candidate
state slot selects slot `accepted_counts - 1`. A prefill drops a row's pending
drafts and resets its count to 1, because a request resumed from preemption
replays its own history and its drafts no longer sit at the positions they were
drafted for.

`accepted_counts` counts every token the previous step committed for that row,
which includes the correction or bonus token the verify appended after the
matching drafts, not only the drafts that matched. A row whose first draft was
rejected records 1, because the only token committed was the model's own
correction. A row whose K drafts were all accepted records `1 + K`, the K
drafts plus the bonus.

### The two call shapes

A model that does not declare `supports_narrow_decode` sees the verify call on
every decode step of a speculating launch, including a step where no row
carries a draft: that step's `num_valid_drafts` is 0 on every row and its
verify commits one token per row.

A model that declares `supports_narrow_decode` also serves its **own ordinary
decode call** inside a speculating launch, and a step that verifies nothing is
sent as exactly that: no `spec_mode`, no `num_valid_drafts`, and the sampling
path a non-speculating launch uses. So such a model implements two calls and no
third shape, and section 4d explains which steps take which.

| | verify call | ordinary decode call |
| --- | --- | --- |
| `tokens` | `[B, 1+K]` int32 | `[B, 1]` int32 |
| `start_pos` | `[B, 1+K]` int32 | `[B]` int32, 1-D |
| `num_valid_drafts` | `[B]` int32 | absent |
| `accepted_counts` | `[B]` int32 | `[B]` int32 while a live row has an unresolved commit, otherwise absent |
| `spec_mode` | present | absent |
| `sampling_params` | present only on an `argmax_ids` verify of a launch that samples on device; absent on a `logits` verify | present when the step samples on device |
| `spec_num_logprobs` | `[B]` int32, present only on an `argmax_ids` verify of a model declaring `supports_spec_device_logprobs` whose live rows ask for logprobs (section 4k) | absent |
| return | `VerifyOutput` in the requested `spec_mode`: `argmax_ids` `[B, 1+K]` or `logits` `[B, 1+K, V]` | whatever this model's decode already returns |

`TTModelInput.draft_token_ids` is a separate `[B, K]` tensor retained by the
runner for host acceptance. `submit_decode` does not pass
`draft_token_ids` to the model; the verify call already carries draft IDs in
`tokens[:, 1:]`.

`spec_mode` and `num_valid_drafts` arrive together or not at all, so their
absence is what makes a call the ordinary one. `accepted_counts` reaches an
ordinary decode call only on a step that follows a multi-token commit of some
live row, which happens when a request that is not speculable shares that step
(section 4d). It has the same meaning and domain as on a verify: a model that
selects a per-candidate state slot selects slot `accepted_counts - 1` before it
decodes. A model with no candidate state can ignore it. `SpecPlan.block_width`
describes the verify call only.

## 4a. The verify call

Verify is not a new entry point. It is the model's existing `decode_forward`,
whose `tokens` and `start_pos` arrive `1+K` wide, plus three added keyword
arguments:

```python
def decode_forward(
    self,
    tokens,            # [B, 1+K]
    start_pos,         # [B, 1+K]
    *,
    num_valid_drafts,  # [B] int32
    accepted_counts,   # [B] int32
    spec_mode: str,    # the accept mode the runner wants
    **kwargs,          # page_table, kv_cache, sampling_params, reload commands
) -> VerifyOutput
```

Everything a decode already receives it still receives, under the name it
already has. A model implementing this grows three keyword arguments and a
wider block; it does not grow a second call.

The `VerifyOutput` return is required, not conventional. A step that sends
`spec_mode` is refused at the submission boundary unless the model answers
with one, so a model that declares `supports_spec_decode` and whose
`decode_forward` serves no verify fails by name on its first speculative step.
Nothing further down can catch it instead: a plain decode's `[B, 1]` id tensor
has the two dimensions the accept walk expects, and the walk reads it as a
verify that claimed one token on every row, so the server commits one token
per step for its whole life and reports no error. The reverse is refused too:
a `VerifyOutput` returned from a step that sent no `spec_mode` has no accepted
count to be read against.

**A verify may be answered from a result computed at proposal time.** A model
whose drafter and target run in one device program can evaluate the block it
proposes inside the `propose_draft_tokens` call that proposed it, keep the
result, and answer the following `decode_forward` from it without a device
forward. The permission is conditional on equivalence: the returned columns
must equal what a target forward over the block as sent would produce. The
block as sent has the row's committed token in column 0 at the position the
proposal continued from, and the proposal's own drafts in columns
`1..num_valid_drafts`, possibly fewer than were proposed (section 4e). A model
answering this way checks all three before it answers, and raises rather than
answer for a block it did not evaluate; the plugin cannot tell a kept result
from a fresh one and does not try.

## 4b. The propose call, for a model that drafts

A launch whose method requires `device_propose` calls the model after every
commit:

```python
def propose_draft_tokens(
    self,
    num_drafts,            # K
    committed_tokens,      # [B, 1+K] int32, this step's committed block
    committed_positions,   # [B, 1+K] int32, where those tokens sit
    accepted_counts,       # [B] int32 in [1, 1+K], how much of the block is real
    hidden=None,           # the HiddenHandle this step's verify returned
) -> DraftOutput
```

The rows are the verify's rows, padding included, because a drafter's state is
indexed by row and a device graph has one shape. Which entry of the committed
block is a row's last token is `accepted_counts - 1`, the same arithmetic the
verify uses to select a candidate state slot; reading a fixed column instead
continues every row from the same place. `DraftOutput.draft_token_ids` is
`[B, K]` int32, every offered id inside the vocabulary: the runner checks the
dtype and the range before the scheduler stores them, because a stored draft is
verified next step and committed if the model agrees with it, and a fractional
value would be truncated on the way in.

`DraftOutput.num_valid` is `[B]` int32 and optional, how many of each row's `K`
drafts the drafter is offering. A count of 0 declines drafting for that row.
A fully draftless batch can use ordinary decode only when narrow decoding is
available and no live row has an unresolved multi-token commit (section 4d).
Another row with drafts still requires a verification call. `None` means every row offers
all `K`, which is what a drafter that always drafts returns, so a drafter
written before this field keeps working. A drafter with nothing for a row still
returns ids in that row, because a device graph has one shape; those ids are
not read, and not range-checked either, so the row may be padded with
`PLACEHOLDER_TOKEN_ID`. Never encode an empty proposal as a dummy token id:
the runner cannot tell that from a real draft and would verify it. Each count
is checked for dtype, shape and the range `[0, K]` before any of it is used.

**What a `DraftOutput` answers for.** `DraftOutput` answers for the step that
just completed, and for the rows that step ran on. `DraftOutput.num_valid` is
per row and independent per row: row 3 returning 0 does not shorten row 4's
proposal, and row 4 returning 5 does not oblige row 3 to offer anything. The
token storage of a row whose `DraftOutput.num_valid` entry is 0 is ignored
completely, so an adapter with nothing to offer leaves that row's ids as
whatever its device graph produced.

This per-row count is the whole of the runtime half of the contract. An
adapter that wants a policy such as "draft while one request is live, decline
otherwise" implements it by returning `num_valid=[5]` after a step with one
row and `num_valid=[0, 0]` after a step with two rows. The plugin holds no
matching rule: there is no `should_speculate` callback, no batch-size
threshold and no model-class test anywhere in the selection of section 4d. The
two inputs to the plugin's choice are the static declarations of section 1a
and these counts.

Because `DraftOutput` describes the completed step, it does not bind the next
one. The scheduler can add or remove requests between the proposal and the
step that verifies it. Section 4e states what the plugin does with a proposal
that is already outstanding when that happens.

The call has one shape. A model that also declares `supports_narrow_decode`
still receives `[B, 1+K]` here after an ordinary decode step, with the columns
past each row's `accepted_counts` padded, exactly as a row that accepted less
than the full width looks after a verify. After such a step `hidden` is `None`,
which is why that path is closed to a drafter needing a fed hidden state: see
section 4d.

`hidden` is whatever this step's own `VerifyOutput.hidden` carried, handed back
without being interpreted. A model that needs none returns none and receives
none. Selecting this drafter uses the `custom_class` speculative method, which
`register_tt_speculative_methods` registers with vLLM's custom-speculator
registry (`vllm.v1.worker.gpu.spec_decode.speculator_config.register_speculative_method`)
using a TT `SpeculatorConfig` subclass whose `speculator_class` is
`vllm_tt_plugin.model_owned_drafter`. TT admission (`resolve_speculative_plan`)
requires the speculative config's `model` key to be that exact fixed TT marker,
`vllm_tt_plugin.model_owned_drafter`. The TT runner never imports or
instantiates `speculator_class` and loads no separate draft checkpoint from
`model`; it calls the loaded model adapter's `propose_draft_tokens` directly.

## 4c. The verify call under asynchronous scheduling

`supports_async_decode` and `supports_async_spec_decode` are separate model
promises. Neither capability enables scheduling by itself, and neither means
the drafter and target may execute concurrently for the same request.

- **`supports_async_decode` covers ordinary decode.** The model supports
  `decode_forward(..., read_from_device=False)` followed by
  `read_decode_output(..., async_read=True)`. When ordinary device sampling
  permits overlap, the model also preserves resident forward inputs, token
  feedback, positions, and reload behavior described in
  [DECODE_RELOAD_CONTRACT.md](DECODE_RELOAD_CONTRACT.md).
- **`supports_async_spec_decode` adds deferred verification support.** The same
  readback mechanism must return the verification block, whose accepted length
  the plugin decides later. The model must preserve verification output and
  any hidden state needed by the subsequent proposal until their consumers
  finish. Ordinary single-token decode support does not establish these
  multi-token and lifetime requirements.

For a launch requesting speculation and async scheduling, `TTPlatform` applies
these checks in this order:

1. `TTPlatform` checks `supports_async_decode`. If false or absent,
   `TTPlatform` logs a warning and sets `async_scheduling=False`. The launch
   can proceed synchronously if the remaining speculative checks pass, even
   if `supports_async_spec_decode=True`.
2. If async scheduling remains enabled, `TTPlatform` requires
   `supports_async_spec_decode=True`. A missing or false declaration raises
   `ValueError`; the operator can select `--no-async-scheduling`.
3. `TTPlatform` also requires `supports_spec_decode` and an admissible
   `SpecPlan`. Both async declarations are necessary for the combined path,
   but do not replace the other admission checks.
4. `TTPlatform` refuses a `SpecPlan` that offers `fused_sample` while async
   scheduling is enabled, whatever else the plan offers (section 4f). The
   model can leave `fused_sample` out of `accept_modes` when
   `vllm_config.scheduler_config.async_scheduling` is set.

vLLM resolves asynchronous scheduling in `VllmConfig.__post_init__`, before
platform validation. Under vLLM's V2 model runner, which
`TTPlatform.pre_register_and_update` pins before vLLM builds the `VllmConfig`,
that resolution does not check the speculative method, so a `custom_class`
launch keeps asynchronous scheduling until the checks above decide.
`--no-async-scheduling` selects synchronous execution explicitly.

Asynchronous scheduling changes when the runner applies a step, not what it
sends. `execute_model` submits and returns nothing; the engine collects the
output later when the deferred result is resolved; and the runner applies the
result to request state at the top of the following step. Output resolution
may run on the caller thread, depending on the executor; asynchronous
scheduling does not require a separate output thread. For a speculative step
the accept walk runs where the readback completes, and the commit of the
accepted prefix plus the next proposal run on the engine thread when the next
step drains this one.

Ordering first, because it bounds everything below. A speculative step is
registered as not overlap-safe, so the runner drains it before it builds the
next step, and it applies the drained result before it builds. A verify is
therefore never submitted while the previous verify's acceptance is still
unapplied, and verify, accept and propose stay serialized per request. The one
exception is a model declaring `supports_chained_spec_verify`: there the
runner may submit a verify that continues the unread one row for row, a moved
row naming its predecessor row through `slot_remap` (greedy
rows, and with `spec_ids_are_sampled` the sampled rows of a device-sampled
step; section 4i),
and the model builds its rows on the device from the unread result
([chained verification](MODEL_INTERFACE.md#chained-speculative-verification)).
With `MambaSpec` groups such a verify names, for the count the model computes,
the state blocks that a drained verify of the step names, also next to a block
boundary. The runner then reads, commits and proposes for the unread verify
before it builds anything else, so accept and propose still run once per
verify, in step order. A model declaring `supports_prefill_over_pending_spec`
also takes a join's prefill behind the unread verify: the runner submits the
prefill first, and reads, commits and proposes for the verify after it
([prefill behind an unread verify](MODEL_INTERFACE.md#prefill-behind-an-unread-verify)). What
this path defers is the readback and the commit, not the order of the steps. A
lane verify takes this same deferred path
(`TTAsyncDecodeController.submit_async_lane_decode` routes a `spec_mode` step
to it), and is read back whole rather than by scheduled slot, because the walk
reads every row of the mode's return.

Two demands nevertheless reach the model, and they are what
`supports_async_spec_decode` declares:

1. **`read_decode_output` serves a verify.** On a synchronous speculative step
   the hook is never called: the runner asks for the output with the
   submission. On this path the runner calls
   `read_decode_output(tt_out, async_read=True)` with the tensor unwrapped from
   the `VerifyOutput`, so the hook is handed the mode's `[B, 1+K]` ids or
   `[B, 1+K, V]` logits rather than a decode's single column, and the number
   of tokens per row that will be committed out of it is decided by the host
   after the forward returns. For `logits`, the host also samples there.
2. **The hidden handle outlives the step's submission.** The model returns it
   from `decode_forward`, the runner carries it across the readback and a
   queue, and `propose_draft_tokens` receives it at the next step's drain. A
   model declaring `spec_hidden_handoff: ["on_device"]` is promising that the
   device state behind the handle is still valid then.

Neither is covered by `supports_async_decode`, whose requirements in
[`DECODE_RELOAD_CONTRACT.md`](DECODE_RELOAD_CONTRACT.md) are written for a
decode that commits one token per forward: they speak of a persistent token
buffer holding the selected token and of one resident position advance per
forward. A model can satisfy every one of them for an ordinary decode and be
wrong for a deferred verify, which is why this is a separate declaration
rather than the conjunction of the two existing ones. Deriving it would
enlarge what a model that already declares `supports_async_decode` promised.

## 4d. Which steps verify, and which are ordinary decodes

`vllm_tt_plugin.model_runner._step_verifies` makes this choice once per decode
step, from four values the input builder hands it: the effective
`supports_narrow_decode`, whether every live row's request is speculable
(`TTModelRunner._request_is_speculable`), the step's `num_valid_drafts` row
vector, and the step's `accepted_counts` row vector. The rules apply in this
order, and the first one that holds decides.

1. **Narrow decode is unavailable: verify.** The `SpecPlan` did not set
   `supports_narrow_decode`, or `resolve_speculative_plan` revoked it for the
   `hidden_feed` plus `roundtrip` drafter described below. Such a model
   implements one input shape, so every decode step of the launch is a verify,
   including a step whose `num_valid_drafts` is 0 on every row.
2. **A live row's request is not speculable: ordinary decode.**
   `TTModelRunner._request_is_speculable` is false for a request with a
   non-zero temperature, a penalty or structured output on a model that does
   not serve `logits`; on a model that does, every admitted request is
   speculable (section 4h). An id-mode verify (`argmax_ids` or `fused_sample`)
   answers such a row with the target's own pick, which ignores its
   penalties (unless the model declares `supports_spec_device_penalties`)
   and grammar, and its temperature unless the model declares
   `spec_ids_are_sampled`. The step is an ordinary decode instead, whatever
   the other rows carry. On a model declaring `spec_ids_are_sampled` a
   request whose only such control is its temperature (a penalty keeps it
   plain, unless the model also declares `supports_spec_device_penalties`:
   section 4l) is speculable on a step that samples on the device
   (`TTModelRunner._decode_device_sampled`, read before the block is built):
   that model's `argmax_ids` verify of such a step returns the device
   sampler's draws, which the id walk accepts as exact rejection sampling, and
   its proposal publishes drafts for the request only after a device-sampled
   step. A host-sampled step keeps the rule as written. Without `logits`, a
   request with structured output, `allowed_token_ids`, `bad_words` or a
   pending `min_tokens` is admitted only on a launch whose verifies can carry
   a device token mask (section 4j): it is speculable on a step whose verify
   carries the mask, and any other step it shares is an ordinary decode.
3. **Some row carries a draft: verify.** `num_valid_drafts` is nonzero
   somewhere, so there is something to verify. One row is enough: a batch in
   which one row offers five drafts and every other row offers none is still
   sent as the `[B, 1+K]` candidate block, with the draftless rows padded.
4. **Some live row's previous step committed more than one token: verify.**
   `accepted_counts` is how a model finds which candidate state slot that
   commit landed on, so the step after such a commit carries the count even
   when it drafts nothing. `vllm_tt_plugin.model_runner._has_unresolved_commit`
   reads only the live rows: a padding row sits at the post-prefill default
   of 1 and owns no request. One step resolves it, because that step commits
   a single token and records a count of 1, so leaving speculation costs
   exactly one verify.

When no rule makes the step a verify, the step is an ordinary decode.
`TTModelRunner._prepare_model_inputs` then discards the candidate block it
would have built and sends the plain `[B, 1]` tokens and 1-D `start_pos`, with
no `spec_mode`, no `num_valid_drafts`, and the sampling path a non-speculating
launch uses. `accepted_counts` is sent only when rule 2 overruled rule 4, so a
live row still has an unresolved commit. `TTModelRunner._prepare_model_inputs`
then drops each row's `TTModelRunner._req_accepted_counts` entry, because the
step commits one token per row and the ordinary commit path records no count.

**A sampled or penalized request is never answered by an `argmax_ids`
verify.** On a model serving `logits`, a verify carrying such a row asks for
`logits` and samples it (section 4h). On a plan without `logits`, with narrow
decode, rule 2 keeps such a request out of every verify. The cost
falls on the other rows of its steps: their drafts are dropped, which the
scheduler counts as rejected, so no request speculates on a step that such a
request shares. A structured-output request admitted under narrow decode
costs the same, for its whole lifetime: rule 2 reads the request's
parameters, so it also covers a reasoning model's thinking tokens, before the
grammar constrains anything. vLLM turns `response_format`, `tool_choice`
`required` and named tools into such a request, and also every request with
tools whose call format the server constrains: `--tool-strict-level function`
or `parameter`, or a tool parser whose default level is one of those (vLLM
0.33's `glm47`), while `VLLM_ENFORCE_STRICT_TOOL_CALLING` is on. Under
`--tool-strict-level auto`, a `tool_choice` `auto` request whose tools are not
`strict`, and which does not set `parallel_tool_calls: false`, carries no
grammar and keeps speculating.

On a launch with neither narrow decode nor `logits`, every step is an
`argmax_ids` verify, so
`TTPlatform._reject_unsupported_speculative_request` refuses a request with a
non-zero temperature or a penalty when it arrives, using the same conditions
under which vLLM's `InputBatch.add_request` files the request into
`random_reqs` or a penalty set. Speculating for such a request on a model that
serves only `argmax_ids` means declaring `logits`.

`_install_tt_input_processor_patch` binds the requesting
`InputProcessor.vllm_config` while `InputProcessor.process_inputs` runs, so
`TTPlatform.validate_request` uses that engine's `SpecPlan` even when several
engines share a Python process. Concurrent and nested calls keep separate
request contexts. A direct `TTPlatform.validate_request` call outside
`InputProcessor.process_inputs` uses the process-level admission handle.

**Overlap follows from that choice, and only an ordinary decode is eligible.**
`TTAsyncDecodeController.submit_async_decode` reads `TTModelInput.spec_mode`:
a step carrying one is registered through
`TTAsyncDecodeController.register_pending_async_step` with `overlap_ok=False`,
because the next candidate block is built from this step's committed tokens,
and with `steady=False`, because it was never built to overlap an outstanding
step (the controller drained before it).
Nothing else marks a verify unsafe. `check_perform_device_sampling` does not
look at speculation, so on a launch that samples on device a verify otherwise
passes every condition of
`TTAsyncDecodeController.can_use_steady_decode_fast_path`. A step with no
`spec_mode` is registered with whatever verdict those ordinary checks
produced, so an ordinary decode inside a speculating launch is eligible for
overlap on exactly the terms an ordinary decode in a non-speculating launch
is. Those terms are not restated here. They are
`TTAsyncDecodeController.can_use_steady_decode_fast_path` and the resident
input, reload command and slot remap rules of
[DECODE_RELOAD_CONTRACT.md](DECODE_RELOAD_CONTRACT.md). Eligible is not the
same as overlapped: the controller still refuses overlap on a layout change,
a host-sampling step, a structured-output step and the rest of the conditions
that document lists.

Three obligations come with the declaration.

**The drafter is still asked, after an ordinary decode too.** The proposer is
called once per step, so a launch that skipped it on these steps would never
draft again whatever the batch did afterwards.
`TTModelRunner.propose_after_plain_step` is the call site, after a
front-packed and after a lane ordinary decode alike. The committed block
is one column wide, that column being the token the step committed, every
`accepted_counts` is 1, and `TTModelRunner._propose_model_drafts` pads the
block to the uniform `1+K` before the call, so the drafter sees one shape. On
an asynchronous launch this runs at the next step's drain, because the drafts
continue a token that had to be read back first, so a drafter that starts
offering again is acted on one step later. Under overlap two ordinary decodes
can be outstanding at once, so their drains can call `propose_draft_tokens`
twice with no verify in between; `TTModelRunner._publish_draft` keeps only the
later proposal, and the earlier one is discarded rather than verified.

**The drafter must not need a fed hidden state.** An ordinary decode returns no
`VerifyOutput`, so it produces no hidden handle, and `propose_draft_tokens`
receives `None` after one. A model requiring `hidden_feed` and declaring
`spec_hidden_handoff: ["roundtrip"]` is therefore kept off this path entirely:
`resolve_speculative_plan` logs the reason and returns the plan without
`supports_narrow_decode`, so every step is a verify. A drafter that keeps its
state on device, or needs none, is unaffected.

**The ordinary decode must continue a row that was speculating.** Rule 2 can
make the step right after a verify an ordinary decode for a row that still
holds drafts or an unresolved commit. The model's ordinary decode then has to
continue that row from its last committed token. A model that selects
per-candidate state reads `accepted_counts` on that call. A model whose drafter
retained a proposal must expect it to be dropped rather than verified: the
runner never sends those drafts again, and the next `propose_draft_tokens` call
continues from the token the ordinary decode committed. A model whose ordinary
decode cannot read the state a verify leaves behind, for example recurrent
state that only the verify path updates, must not declare
`supports_narrow_decode`. A model that keeps recurrent state in `MambaSpec`
blocks reads it from `mamba_state.start_blocks` on both calls, and the runner
points `start_blocks` at the block the verify left for the committed count
(see [speculative verification](MODEL_EXECUTION.md#speculative-verification)).

**An ordinary decode may return host token ids.** On a launch that samples on
device, a model may answer an ordinary decode step for some or all rows from
its own drafter path and return the step's token ids as a host tensor in the
flat form the device sampler's readback produces, instead of a device output.
`_is_host_decode_output` in `vllm_tt_plugin.async_decode` recognises a host
tensor, and the runner then skips `process_decode_output_host` for that step;
a model that implements `read_decode_output` passes the host tensor through it
with no read event, there being nothing to read. Rows the model did not compute
carry whatever id the model puts there; the runner reads only the live rows.
This is how a drafter that starts a request from its prefill state serves the
first step, which under narrow decode is an ordinary decode.

Such a step leaves the device-resident decode inputs the way a verify does.
The decode trace ran for none of the rows the drafter answered, so it fed no
token back, and the resident token and position still hold what the last
trace-answered decode wrote. The runner sees this. `submit_decode` records an
ordinary decode whose answer was host ids with nothing to read
(`TTDecodeSubmission.host_answered`: on a speculating launch, on a submission
whose device output the runner would otherwise have read itself), and
`TTAsyncDecodeController.plan_decode_reload` then treats the next ordinary
decode as the transition it makes of the one after a verify: `reload_inputs`
with the sampling reset, whatever the layout did (the "drafter-answered
ordinary decode → ordinary decode" row of the
[DECODE_RELOAD_CONTRACT.md](DECODE_RELOAD_CONTRACT.md) transition table).
Under asynchronous scheduling the served step is registered with
`overlap_ok=False`, like a verify, so the next build drains it first; that
drain waits on nothing, there being no read event, and the reload then carries
the host's tokens with the served step's answer applied. That is what the
next build may do over the served step. Whether the served step's own
submission was safe was decided before the forward, on the steady terms it
was built with (`steady=True`), so a steady decode the drafter answered over
an outstanding ordinary decode is the overlap the launch exists for, not an
unsafe one. The model does not
reload for itself. `tokens` and `start_pos` are stale under
`reload_inputs=False` after a drafter-served step as after any other, and a
model that refilled its resident inputs from them there would break the host
input authority rule. A submission with `read_from_device=True` is outside
this: the model reads its own output, every answer to it arrives as host
tensors, and the runner cannot tell a drafter-served step from a trace-answered
one on that path.

## 4e. Batch changes while a proposal is outstanding

A proposal and the verify that consumes it are separated by a scheduler
decision, so the set of live requests can change in between. The plugin does
not read that change as cancelling the proposal. A model that admits more than
one concurrent request has to be written for the transitions below.

**A proposal belongs to a request, not to a row or to a batch size.**
`TTModelRunner._propose_model_drafts` records each row's offered ids under the
owning request id in `TTModelRunner._proposed_draft_token_ids`.
`TTModelRunner._req_accepted_counts` is keyed by request id for the same
reason: a running request that one step does not schedule leaves the
persistent batch and comes back, and only an explicit preemption releases the
candidate state its count selects. `TTModelRunner._drafts_to_verify` and
`TTModelRunner._spec_row_state` look both up by request id for whatever rows
the new step has.

So when request A holds five outstanding drafts and the scheduler adds a greedy
request B before the next decode, `TTModelRunner._spec_row_state` places A's five
drafts on A's row and zero on B's row,
`vllm_tt_plugin.model_runner._step_verifies` sees a nonzero `num_valid_drafts`
and selects a verify, and the adapter receives a `[B, 1+K]` block in which A's row carries
real drafts while B's row carries its own committed token in column 0 and
`PLACEHOLDER_TOKEN_ID` with position -1 in columns 1..K. B joining does not
turn A's existing drafts into an ordinary decode. The adapter must serve that
mixed block and must respect per-row `num_valid_drafts`. If B has a non-zero
temperature or a penalty (a temperature only on a host-sampled step or on a
model not declaring `spec_ids_are_sampled`, and a penalty only on a
host-sampled step or on a model not declaring
`supports_spec_device_penalties`), rule 2 of section 4d applies instead: the step is an ordinary decode, A's five drafts are dropped, and an
unresolved commit of A's reaches that call as `accepted_counts`.

**Declining the next proposal is always available.** In that same step the
adapter can return `DraftOutput.num_valid=[0, 0]`, offering nothing for either
row. The following step is then an ordinary decode, unless A's commit was
multi-token, in which case `vllm_tt_plugin.model_runner._step_verifies` sends
one more verify to resolve A's `accepted_counts` and the ordinary decode follows it.
The plugin resolves a multi-token acceptance with a verify before it selects an
ordinary decode, except on a step that a request that is not speculable
shares. That ordinary decode carries `accepted_counts` instead.

**The runner truncates a proposal; it never rewrites it.** Between
`propose_draft_tokens` and the verify that consumes its drafts, a stored draft
list changes only by losing a suffix. `Scheduler.update_draft_token_ids`
replaces it with the longest prefix the request's grammar accepts
(`validate_tokens` returns an accepted prefix and stops at the first
rejection), the scheduler budgets a prefix into
`scheduled_spec_decode_tokens`, under asynchronous scheduling
`TTModelRunner._drafts_to_verify` trims the retained proposal to the reserved
placeholder count, and `TTModelRunner._spec_row_state` copies the first
`SpecPlan.draft_cap` scheduled ids into the block unchanged. The verify block's
draft columns are therefore always a prefix of what the model proposed, which
is what makes a result computed at proposal time (section 4a) valid for the
block as sent.

**A batch that grows can shorten an outstanding proposal.** A proposal is made
after a step with R live rows, and `SpecPlan.draft_cap` is applied to the next
step's live rows. When four requests each hold seven drafts under
`k_by_rows=((4, 7), (8, 3))` and a fifth request joins,
`TTModelRunner._spec_row_state` keeps the first three drafts of each of the
four proposals. The drafter is still asked for `effective_k` drafts on every
step, because the next step's row count is not known when it proposes. vLLM's
`Scheduler.update_from_output` counts each dropped draft as a rejected draft:
it subtracts the drafts that did not commit from `num_computed_tokens`, so the
KV accounting stays correct, and vLLM's speculative decoding metrics count the
dropped drafts as proposed and rejected.

**Returning to drafting is a model obligation.** The plugin keeps asking:
`TTModelRunner.propose_after_plain_step` calls `propose_draft_tokens` after an
ordinary step too, so the adapter is offered the chance on every step for the
life of the server. Whether `DraftOutput.num_valid` can become positive again
for a request that survived a batched stretch depends on whether the adapter
still holds, or can rebuild, that request's drafter state. Nothing in the
plugin restores it, and nothing in the plugin notices that an adapter has
silently stopped drafting. An adapter that releases its speculative session
when it declines a batched proposal does not resume for the surviving request.
A fresh request prefilled after the batch shrinks is a different request and
exercises none of this.

**Rows move, and device state follows the request.**
`TTModelRunner._decode_state_slot_remap` builds the gather permutation
`TTModelInput.slot_remap` from `TTModelRunner._req_state_slot`, where
`slot_remap[i] = j` means decode row `i` reads the state currently in slot
`j`. The adapter applies `slot_remap` exactly once per submission, as
[DECODE_RELOAD_CONTRACT.md](DECODE_RELOAD_CONTRACT.md) specifies, and that
duty covers drafter state as much as sampler or recurrent state. After the
adapter accepts the decode, `TTModelRunner.note_decode_state_slots_settled`
commits `TTModelRunner._req_state_slot` and calls `_notify_model_slot_moves`
when slots moved. `_notify_model_slot_moves` calls the optional model callback
`note_state_slots_moved(old_to_new)` with the old-slot to new-slot mapping.
The adapter uses `note_state_slots_moved` to update session ownership metadata;
the callback does not replace the device gather performed for `slot_remap`.
A refused submission produces no ownership update or movement notification.

**The plugin notifies the adapter before releasing a request's slot.**
`TTModelRunner._update_states` calls `TTModelRunner._release_model_request`
for every id in `SchedulerOutput.finished_req_ids` and
`SchedulerOutput.preempted_req_ids`. If the request has a current slot and
the adapter implements `release_request`,
`TTModelRunner._release_model_request` calls `release_request(current_slot)`.
The adapter releases the model-owned state associated with that current slot.
`TTModelRunner._release_dead_state_slots` then removes those requests from
`TTModelRunner._req_state_slot`. In lane mode the row is the slot and
`TTLaneInputBatch.apply_step_plan` calls `release_request(row)` for every
request whose row the step frees, before the row is reused. A preempted
request re-prefills its history when the scheduler resumes it.
`TTModelRunner._prepare_model_inputs` drops a request's
`TTModelRunner._req_accepted_counts` entry once the request is gone from
`TTModelRunner.requests`, and drops it for every request of a prefill step, so
a resumed request restarts at the post-prefill count of 1 with no candidate
state selected. `TTModelRunner._apply_committed_spec_tokens_to_state` records
no accepted count for a request whose slot a preemption already released.

## 4f. KV reservation and the drafter's write extent

`TTScheduler.__init__` raises `self.num_lookahead_tokens` to at least
`spec_lookahead_tokens(get_tt_spec_plan(vllm_config), self.num_spec_tokens,
resolve_speculative_method(speculative_config))`, where
`resolve_speculative_method` reads `speculative_config.custom_method` (set by
vLLM for registered custom speculative methods, with
`speculative_config.method` set to `None`) and falls back to
`speculative_config.method`. `spec_lookahead_tokens` returns
`num_spec_tokens + 1` when a `SpecPlan` was admitted, `num_spec_tokens` is
positive, and the resolved speculative method is `custom_class`. An
`ngram` launch also carries an admitted plan, but its drafts come from the
plugin and its target verifies them inside the step's own allocation, so
`spec_lookahead_tokens` returns zero for `ngram`. `TTScheduler.__init__` uses
`max` to preserve any upstream reservation while adding the model-owned
drafter's requirement. Lookahead slots reserve KV block space past the tokens
the step itself computes. Each lane of `TTLaneCoordinator` is a `TTScheduler`
over its own KV cache manager, so the reservation is per lane and per request
and the lane fold does not change it.

The reason is where a model-owned drafter writes. Such a drafter proposes for
the next step from inside the current one: after the accept walk commits, the
adapter's fused body runs over the committed anchor plus each of the `K`
drafts and writes K/V for those `K + 1` positions, none of which the current
step's own allocation covers. Upstream vLLM's `SpeculatorConfig` for
`custom_class` inherits `num_lookahead_tokens = 0`, so without this
reservation the rows that cross into the next block land in the null block and
the first token that reads them diverges from an ordinary decode.

`K + 1` is the demonstrated bound for the drafter implementation this was
measured against. It is not a proof about every adapter. An adapter whose
`propose_draft_tokens` writes K/V past the anchor plus `K` drafted positions,
for instance one running extra target layers or a deeper candidate tree, will
write outside the reservation. The plugin offers no way to declare that: there
is no capability key for a proposal write extent and `SpecPlan` has no field
for one. An adapter in that position raises it with the plugin owner before it
is admitted, because nothing detects the overrun at run time.

**A `fused_sample` call that commits past its drafts.** On a `custom_class`
launch the reservation is `effective_k + 1` positions past the step's own
`1 + d` tokens, where `d` is the drafts the scheduler scheduled for the row
(its `num_valid_drafts`). With column 0 at position `p`, the allocation ends at
position `p + d + effective_k + 1`. A call that chains device steps writes K/V
for every chained verify block and for the drafts its last step proposes, and
every one of those writes must land at or below that position; nothing checks
it at run time. Committing at most the block's `1 + effective_k` tokens and
then proposing at most `d` drafts is enough. The GLM-5.3-Flash stack adapter
with `GLM53_SPEC_STEPS_PER_CALL=M` fits that way: its drafter offers its `K`
device drafts, so `d = K`, while its `effective_k` is `M (K + 1) - 1`, and its
chain of at most `M` steps writes through `p + effective_k + K`, one position
short of the end. It also shortens the chain where the row's page table stops.
An `ngram` launch reserves nothing past the step's own `1 + d` tokens, so there
a `fused_sample` verify may commit at most `1 + d` tokens.

**Synchronous scheduling only.** Asynchronous scheduling schedules a
request's next step before the previous step's output arrives, from the
positions that step scheduled. After a commit past the drafts, that queued
step would start behind the request, and the runner would read the gap as
prompt and prefill it. `TTPlatform` therefore refuses a plan that offers
`fused_sample` on an asynchronous launch (section 4c), and
`TTScheduler._count_commit_past_scheduled_drafts` raises if such a commit
ever arrives while a later step of the request is scheduled.

**What vLLM's counters show for such a commit.** At schedule time vLLM
advances `num_computed_tokens`, and through `AsyncScheduler`
`num_output_placeholders`, by the step's `1 + d` tokens. In
`update_from_output` it subtracts `num_rejected = d - (c - 1)` from both for a
row that committed `c` tokens. When `c > d + 1` that is negative, so both
advance by the whole commit and `num_computed_tokens` ends at
`num_tokens - 1`, as after any decode. vLLM does this only for a row it
scheduled drafts for. A row with `d = 0` that commits `c > 1` gets the same
adjustment from `TTScheduler._count_commit_past_scheduled_drafts`; without it
the request would hold `c` new tokens against counts advanced by one, and the
next step would schedule `c - 1` of them again as new input. vLLM's
speculative-decoding metrics are not corrected: they record `c - 1` accepted
tokens against `d` drafted ones, so the acceptance rate can read above 100 %
and per-position acceptance counts land on positions that were never drafted.
A row with `d = 0` records nothing. `c - 1` never exceeds `effective_k`, the
bound vLLM asserts. Judge such a model by its committed tokens per step, not by
vLLM's acceptance rate.

## 4g. Lifecycle hooks the runner calls on any model that defines them

Three model methods sit outside the per-step contract above but bear on any
model-owned drafter that holds per-request state. `TTModelRunner` calls each
only when the model defines it (`getattr(model, name, None)`). `TTPlatform`
requires `release_request` and `release_persistent_capture` for a block-output
model (`output_tokens_per_step > 1`). `TTPlatform` additionally requires
`note_state_slots_moved` for an adaptive block-output model launched with
`max_num_seqs > 1`. These hooks come from the block-output serving work (#32) and the
adaptive block-output gather (#118), and a contract implementer must know them.

**`release_request(slot)`.** `TTModelRunner._update_states` calls
`TTModelRunner._release_model_request(req_id)` for every id in
`SchedulerOutput.finished_req_ids` and `SchedulerOutput.preempted_req_ids`,
before it drops the id from `TTModelRunner._req_state_slot`; the model receives
the request's current state slot. In lane mode `TTLaneInputBatch.apply_step_plan`
makes the same call with the request's row, which is its slot, before the row
is freed. A model-owned drafter that keeps per-request
state (a committed prefix, an outstanding proposal, a session) must implement
it. The runner asks for a proposal after every step (section 4b), and the
scheduler decides a request's finish after `execute_model` returns, so a
finished request leaves its last proposal outstanding; nothing else tells the
model the request is gone.

**`note_state_slots_moved(moves)`.** After the model accepts a decode whose
`slot_remap` is not the identity, `TTAsyncDecodeController.submit_decode`
calls `TTModelRunner.note_decode_state_slots_settled`, which commits the new
ownership map and calls the hook with `{old_slot: new_slot}` for every moved
slot, the same permutation `slot_remap` carried. A model that applies
`slot_remap` as section 4e requires needs nothing from this hook; a model that
keys state on the slot it was handed at prefill uses it to follow the move.

**`release_persistent_capture()`.** `TTModelRunner.shutdown`, reached from
`TTWorker.shutdown` before the mesh closes, calls it once. The model releases
model-lifetime traces and buffers here; a destructor may run after the mesh
closed and must not touch the device.

## 4h. The `logits` accept mode

**When the runner asks for it.** `TTModelRunner._spec_mode_for_step` chooses
per verify step from `SpecPlan.accept_modes` and the step's live rows. A model
offering only `logits` is always asked for `logits`. A model offering `logits`
and an id mode (`argmax_ids`, or `fused_sample`, which certifies the same rows
and is asked for in its place when offered) is asked for the id mode while
every live row is certifiable by id equality, and for `logits` as soon as one
live row is not:
`TTModelRunner._request_is_argmax_certifiable` is false for a non-zero
temperature, a penalty, logprobs (including `logprobs=0`), structured output,
`allowed_token_ids`, `bad_words`, and a `min_tokens` the output has not
reached yet. The mode is per step, and that row would otherwise commit the
target argmax even with no draft of its own. Padding rows do not decide the
mode. On a model declaring `spec_ids_are_sampled`, a non-zero temperature
no longer rules a row out on a device-sampled step (section 4d, rule 2; a
penalty still does, unless the model declares `supports_spec_device_penalties`:
section 4l): the `argmax_ids` answer carries the device sampler's draws for it.
On a model declaring `supports_spec_device_mask`, structured output,
`allowed_token_ids`, `bad_words` and a pending `min_tokens` no longer rule a
row out on a device-sampled step either: the verify carries a token mask, and
the step asks for `argmax_ids` also where the plan offers `fused_sample`
(section 4j).

**What the model returns.** `VerifyOutput(spec_mode="logits", logits=...)`,
with `logits` a floating point `[B, 1+K, V]` tensor: every submitted row,
padding rows included, every candidate column, and the whole vocabulary of
`model_config.get_vocab_size()`. Column `j` is the distribution of the token
after input column `j`, which draft `j` must match; column `num_valid_drafts`
is the bonus (section 6). `TTModelRunner` checks the
shape against the submitted block before it samples and raises naming it,
because a readback folded or truncated to fewer vocabulary columns would
otherwise be sampled as if it were the vocabulary. An answer in another mode
than the one asked for is refused by name. The step runs with
`perform_device_sampling=False`, so the model is not handed device sampling
parameters for it, and `process_decode_output_host` is told the output is not
tokens, with no `spec_mode`: an adapter whose readback reaches the runner as a
device tensor must recognize the `[B, 1+K, V]` verify layout there, or return
host tensors from `read_decode_output` for a verify. The readback is
`B * (1+K) * V * element_size` bytes per verify step before any host
temporaries.

**What the host computes.** `vllm_tt_plugin.spec_accept.accept_sampled_drafts`
builds the distribution the ordinary host sampler would use, in its order: the
grammar bitmask, which the runner applies to the logits before that sampler
on an ordinary step; then `allowed_token_ids`, `bad_words` and `min_tokens`;
then presence, frequency and repetition penalties; then temperature, then
top-k and top-p. Each control reads column `j`'s own state, which is the row's
committed output plus its first `min(j, num_valid_drafts)` drafts, so the
bonus column reads every valid draft and a padding column reads none. A
random row without a seed whose top-k is at most 1024 has its top-k with top-p
cut from the k largest logits rather than from a sort of the vocabulary,
whatever the other rows of the verify carry; that cut equals the ordinary
sampler's except where two logits tie at it or a cumulative probability lands
within rounding of `1 - p`. A seeded row uses the ordinary sampler's sort, so
it stays reproducible against an ordinary step:

- the grammar bitmask of column `j` is the scheduler's bitmask row for that
  state (see **Structured output** below);
- `allowed_token_ids` is the same at every column;
- a `bad_words` sequence bans its last token at a column whose history ends
  with the sequence's other tokens, through vLLM's own `apply_bad_words`;
- `min_tokens` masks the request's `all_stop_token_ids`, which holds the
  end-of-sequence id even under `ignore_eos`, at column `j` while the
  committed output length plus `j` is below `min_tokens`. Upstream's
  rejection sampler masks the bonus position whenever the committed output is
  below `min_tokens`, even where the drafts before it reach it; this walk
  masks where the ordinary sampler would;
- the penalties read the same history as `bad_words`.

Greedy rows, including greedy rows with any of these, accept by comparing each
draft with the argmax of the filtered and penalized logits. Random rows accept draft `j` with
probability `min(1, p/q)` and on a rejection commit a token drawn from the
positive part of `p - q`; a row that accepts every draft commits a bonus drawn
from the target at its own `num_valid_drafts` column. A draft the filters gave
probability 0 is always rejected, also on a uniform draw of exactly 0, because
a draft the grammar forbids can reach the walk.

**Proposals are point masses.** `draft_probs` is `None` on this path, so `q`
is 1 at the drafted token and 0 elsewhere: the walk accepts draft `d` with
probability `p(d)` and on rejection draws from `p` with `d` removed. The
committed token is then distributed as `p` for every value of `d`, because `d`
commits with probability `p(d)` and any other token `x` with
`(1 - p(d)) * p(x) / (1 - p(d)) = p(x)`. So the walk is lossless for any
drafter, deterministic or sampling, as long as its choice does not read the
walk's own random draws, and both the n-gram proposer and a model drafter
qualify. A drafter's real distribution `q` would raise the acceptance
probability to `min(1, p(d) / q(d))`; it would not change what is committed.
`DraftOutput.draft_scores` is `[B, K, q]` top scores, not that `[B, K, V]`
distribution, and no walk reads it.

**Randomness.** A seeded request draws from its own generator. The bonus is
drawn first, then the accept uniforms for the row's own valid drafts, then the
correction only for a row that has drafts. A row with no drafts therefore
advances its generator exactly as one ordinary sampled step does and commits
the same token that step would. A seeded request's output is reproducible for
a fixed sequence of per-step draft counts; a drafter whose offers depend on
the batch, such as the dummy's `solo` policy, changes those counts and with
them the stream. So does asynchronous scheduling: a request that a
prefill-only step hides gets no model proposal from its last verify, so it
verifies its next step with no drafts, and arrival timing decides how often.

**Logprobs.** When any live row asked for logprobs, the walk returns, for
every committed token, its logprob, its rank, and the top
`max_num_logprobs` of its own column, computed by vLLM's
`Sampler.compute_logprobs` and `Sampler.gather_logprobs`. They are the raw
logprobs: after the grammar bitmask and before every other control, which is
what the plugin's ordinary host sampler reports, because it runs vLLM's
`Sampler` in its default `raw_logprobs` mode on logits the grammar has already
masked. `ModelRunnerOutput.logprobs` carries one row per published token, row
0's tokens first, and `LogprobsLists.cu_num_generated_tokens` gives where
each request's rows start; the scheduler slices a request's rows by the number
of tokens it was published. A prefix the length cap shortened publishes fewer
rows (`TTModelRunner.spec_committed_logprobs`).

**Structured output.** On a speculating launch vLLM's
`StructuredOutputManager.grammar_bitmask` gives each structured request a
fixed block of `num_speculative_tokens + 1` consecutive bitmask rows
(`vllm_tt_plugin.structured_output.grammar_mask_stride`), so request `i`
starts at row `i * (num_speculative_tokens + 1)`. vLLM fills the first
`1 + len(scheduled_spec_decode_tokens[req])` rows of the block: row `j` is the
grammar after the request's first `j` scheduled drafts, the last filled row is
the bonus, and the grammar is rolled back afterwards. vLLM does not write the
rest of the block on that step, and the plugin never reads it.
`vllm_tt_plugin.structured_output.unpack_spec_grammar_bitmask` unpacks
the bitmask into `[B, 1+K, W]`, column `j` from row `j` of the request's
block, and sets every column past the filled rows to all ones. It reads the
filled row counts that `TTModelRunner._prepare_model_inputs` recorded in
`TTModelInput.grammar_rows_per_request` from the step's scheduler output. It
raises if the bitmask is not `num_speculative_tokens + 1` rows per structured
request, because then the scheduler and the step disagree about the layout,
and, on a step that requires every mask, if a submitted structured request has
no block. A
launch that reads one token per row, such as prefill or a lane-DP step, reads
row 0 of each block (`reorder_grammar_bitmask` with
`mask_stride`). vLLM 0.32.0 and earlier packed the rows instead, with no
unfilled rows between requests. Every step of a speculating
launch reads its bitmask this way, prefill and ordinary decode included,
because an asynchronous scheduler reserves `[-1] * K` for every scheduled
request; a step that commits one token per row reads each request's row 0.

Synchronously the drafts a verify carries are the scheduler's, and
`Scheduler.update_draft_token_ids` has already cut them to the longest prefix
the grammar accepts, so every row is the grammar at that column. Asynchronously
the scheduler holds placeholders and the runner verifies its own proposals.
For a step with a structured request, `EngineCore.step_with_batch_queue`
defers sampling until the previous output has advanced the grammar, takes
drafts back through `take_draft_token_ids`, validates them
(`Scheduler.update_draft_token_ids_in_output`, which pads the rejected tail
with `-1`) and fills the bitmask from them. Under asynchronous scheduling
`TTModelRunner.take_draft_token_ids` returns exactly the drafts the latest
verify submitted for its structured rows, and leaves the runner's retained
proposals alone. The row at the first rejected draft is the grammar there, so
that draft has probability 0 and the walk rejects it. A structured row whose
drafts were not handed over, because the step was not deferred, has a
bitmask filled from placeholders and only row 0 is the grammar:
`TTModelRunner._grammar_validated_drafts` sets its `num_valid_drafts` to 0 for
the walk, which then commits one token drawn from column 0.

**Live rows only.** The walk samples the live rows. A padding row commits its
column 0 argmax with a count of 1, as the greedy walk gives it, because the
drafter is called with every row; no request reads it.

**Capture.** The walk reads only the step's own `TTModelInput`, which
`TTModelRunner._prepare_model_inputs` built with copies of the rows: the
sampling tensors, each row's prompt and committed output for the penalties and
`bad_words`, the allowlist rows, each row's remaining `min_tokens` and stop
ids (`TTModelInput.spec_min_tokens`), the batch's `max_num_logprobs`, and the
map from verify row to the request's generator. The grammar bitmask is the
one thing attached later: the scheduler computes it while the verify runs, and
`sample_tokens` attaches it to the step's input before any walk reads it. The asynchronous path
walks acceptance on whichever thread resolves the readback, after the
persistent batch may have moved on, and reads nothing else. The walk draws
from the requests' own generators, so it must run once per step;
`DeferredDecodeOutput` resolves a step exactly once, so a request's generator
advances once however many callers race to resolve it.

## 4i. Sampled ids: `spec_ids_are_sampled`

This section gathers every rule the capability touches; the sections above
state each one where it applies.

**The exception.** On a model declaring `spec_ids_are_sampled`, an
`argmax_ids` verify of a step that samples on the device returns, for a
drafted row with a non-zero temperature, the device sampler's draw at every
candidate column under that row's own temperature, top-k, top-p and seed
(for an undrafted row, the plain decode's own draw; for a greedy row, the
target argmax as before). The id walk then compares each draft with a draw
from the target distribution at that column, which is exact rejection
sampling against the drafts, so such a request is speculable and
`TTModelRunner._publish_draft` offers it drafts. Nothing else about the walk,
the commit or the bonus token changes (section 6).

**Actual device sampling is required.** The draws exist only on a step the
runner samples on the device: `TTModelRunner._decode_device_sampled` is true
for the decode step (a `sample_on_device_mode` is configured, the model
declares `supports_sample_on_device`, and no row of the step forces host
sampling). The decision is made once before the candidate block is built and
reused by the submission (`TTModelInput.perform_device_sampling`), so the
drafts, the verify and the sampler agree on the step. The platform validates
the capability at configuration time: a boolean, and `True` only together
with `supports_sample_on_device`.

**Boundaries.** Only the temperature rule is lifted. A request with a
presence, frequency or repetition penalty stays plain (the draws carry no
penalty history, and `TTModelRunner._request_is_argmax_certifiable` keeps the
penalty sets out), unless the model also declares
`supports_spec_device_penalties` (section 4l). The token controls of section 4d are unchanged: on a plan
without the `logits` accept mode, logprobs, structured output (on a launch
without narrow decode), `allowed_token_ids`, `bad_words` and a nonzero
`min_tokens` are still refused per request, and `logit_bias` on every
speculative launch. `min_p`, `top_p` and `top_k` never
ruled a request out and still do not; a `top_k` the device sampler cannot
serve makes the step host-sampled, which is the next rule.

**Host fallback.** A host-sampled step certifies nothing it did not before:
a sampled request is withheld from the drafts, the step runs as the ordinary
decode on a model with narrow decode (section 4d, rule 2 as written), and a
proposal retained for such a request is dropped rather than verified against
the argmax (section 4e). The asynchronous preflight
(`TTAsyncDecodeController._next_step_verifies`) reads speculability as a
device-sampled step would, so a pending step is drained before a verify of a
sampled request is built over it.

**Precedence over `logits`.** On a model serving both accept modes, a
device-sampled step verifies in `argmax_ids` where section 4h chose `logits`
for a sampled row before; the host `logits` walk remains the mode for the
controls the device draws do not carry (penalties on a model without
`supports_spec_device_penalties` (section 4l), logprobs the verify does not
return under section 4k, grammars, token filters) and for host-sampled
steps.

**Chained verifies.** On a model that also declares
`supports_chained_spec_verify`, a sampled row chains like a greedy row when
the unread verify and the step being built both sample on the device
(`spec_chain.plan_chain`; otherwise the sampled row drains with reason
`sampling`).
The model counts the predecessor's acceptance over its draws, draws the
chained row's columns with the row's own sampling settings, and derives a
seeded row's seeds from the positions it computes on the device, so the
runner's walk of the chained verify certifies the same rejection sampling as
an unchained one
([chained verification](MODEL_INTERFACE.md#chained-speculative-verification)).

**Admission is unchanged.** On a launch whose plan keeps no
`supports_narrow_decode` and serves no `logits`, every decode step is a verify
and `TTPlatform.validate_request` refuses a request with a non-zero
temperature or a penalty per request, exactly as without the capability: on
a host-sampled step that verify would commit the target argmax, and the
runner cannot promise every step samples on the device. The capability lifts
the temperature rule for draft publication and the per-step mode, not for
admission.

## 4j. Token-masked verifies: `supports_spec_device_mask`

**What it lifts.** Section 4h sends a row with structured output,
`allowed_token_ids`, `bad_words` or a pending `min_tokens` to a `logits`
verify: an `argmax_ids` answer cannot carry a control that rules tokens out,
and the step reads back `[B, 1+K, V]` logits for every row. A model declaring
`supports_spec_device_mask` (and `spec_ids_are_sampled`, which the platform
requires) applies those controls on the device instead: it draws each column
of a constrained row from the target masked by one packed token mask, a greedy
row the masked argmax. A masked draw never equals a draft the mask forbids, so
the unchanged id walk stays exact rejection sampling of the masked target, and
the step reads back `[B, 1+K]` ids.

**When the runner sends one.** `TTModelRunner._decode_mask_sampled` decides
before the block is built: the model declares the capability, the launch
offers `argmax_ids` (with or without `fused_sample`), the step is front-packed (a
lane-DP step keeps these controls on the host), a live row has one of the four
controls, and `check_perform_device_sampling(..., token_masks=True)` keeps the
step on the device once those controls leave the host (`min_p`, `logit_bias`,
custom logits processors and an unservable `top_k` still keep it there). The
block is then built as a device-sampled step, and `_spec_mode_for_step` asks
for `argmax_ids` where every live row is certifiable under the mask, also on a
plan that offers `fused_sample`: a `fused_sample` verify accepts inside the
forward, before `sample_tokens` brings the mask. A row stays uncertifiable,
and the step verifies in `logits` mode (on a plan without `logits`, runs as
the ordinary decode: section 4d, rule 2), when it
asks for logprobs (section 4k), carries a penalty on a model without
`supports_spec_device_penalties` (section 4l), or its mask can allow no token at some
column (`spec_token_mask.mask_may_allow_nothing`, at the worst case: every bad
word fires; a structured row with any other control; an allowlist that the
bad words and a pending `min_tokens` empty). An ordinary decode never carries
a mask, so a step that does not verify keeps these rows on the host.

**Admission.** A plan with `logits` admits every control (section 4h). On a
plan without it, `TTPlatform._reject_unsupported_speculative_request` admits
structured output, `allowed_token_ids`, `bad_words` and `min_tokens` where the
launch's verifies can carry the mask: the model declares the capability, the
plan offers `argmax_ids` and keeps `supports_narrow_decode`, a
`sample_on_device_mode` is set, and the launch runs no TT lanes. A step that
cannot carry the mask (a host-sampled step, a row the mask cannot certify)
then runs as the ordinary decode, which applies the controls on the host.
Without narrow decode that step would be a verify that answers without them,
so such a launch refuses them. Logprobs stay refused.

**The call.** `execute_model` submits `decode_forward(..., spec_mode=
"argmax_ids", num_valid_drafts=..., accepted_counts=...,
defer_device_sampling=True, read_from_device=False)` with no
`sampling_params`. The model enqueues the verify forward and returns an
opaque payload; it holds at most one, and another verify or a prefill before
the payload is sampled must raise. At `sample_tokens` the runner calls
`sample_deferred_decode(payload, sampling_params=..., grammar_bitmask=...,
num_valid_drafts=...)`:

| Argument | Meaning |
|---|---|
| `sampling_params` | The step's device sampling parameters, as on any device-sampled verify. |
| `grammar_bitmask` | The token mask, `int32 [rows, 1+K, ceil(V/32)]` over every row of the block, xgrammar's packing (bit `v % 32` of word `v // 32` allows token `v`), a row of -1 words constraining nothing; `None` when no row is constrained. Column `j` of a row is the mask after the row's committed output and its first `j` drafts. |
| `num_valid_drafts` | `[rows]`, at most the submitted counts: a structured row whose drafts the scheduler did not validate walks with none (`_grammar_validated_drafts`), as in section 4h. |

The model validates before it changes state (a stale payload, another shape,
a column a row can commit that allows no token, more drafts than submitted),
draws every column of a constrained row from the masked target, and returns
the verify's unread `VerifyOutput`, as `decode_forward(...,
read_from_device=False)` returns it. Any exception after the forward, the
runner's own grammar reorder and mask composition included, is terminal: the
runner poisons itself as for device grammar
(`TTAsyncDecodeController.complete_deferred_spec_sampling`, and
`TTModelRunner._finish_async_decode` or `_finish_front_packed_sync` around the
composition). On a chained token-masked verify (below) the predecessor's read,
commit and proposal and the fill of the static mask
(`TTAsyncDecodeController.complete_chain`) also run after the forward, and
`TTModelRunner.execute_model` poisons the runner when they raise.

**The mask.** `spec_token_mask.step_static_token_mask` builds every control
but the grammar at build time, because the controls read the committed output
(`TTModelInput.spec_token_mask`): `allowed_token_ids` and one-token bad words
from a per-request cache, a longer bad word at a column whose history
(committed output plus the first `j` drafts) ends with its prefix, and the
stop ids at a column `j` below the remaining `min_tokens`. `sample_tokens`
ANDs the scheduler's grammar bitmask into it (`compose_token_mask`), first
fitted to `ceil(V/32)` words: the bitmask covers the structured-output
backend's vocabulary, which can be narrower or wider than the model's, and an
id the grammar cannot name is disallowed in a row it constrains. The
rules are the `logits` walk's (`spec_accept.apply_speculative_token_filters`
and `_apply_grammar_bitmask`), so the mask rules out exactly what the host
walk rules out.

**Paths.** Under asynchronous scheduling the verify is registered as a
pending step at `execute_model` and sampled, with its read started, at
`sample_tokens` (`AsyncTTSpecDecodeOutput.sample_deferred`), before anything
resolves it. Synchronously the step is sampled and read at
`sample_tokens` (`TTModelRunner._sample_token_masked_verify`). The runner
counts verifies by accept mode, and the token-masked ones, on the
`TT submissions` cadence (`TT verifies by accept mode`).

**Chaining.** A model that also declares `supports_chained_spec_verify`
chains these rows (`spec_token_mask.chains_token_masks`): a chained verify may
then defer its sampling. `execute_model` submits it with `spec_predecessor`,
`defer_device_sampling=True` and the step's `sampling_params` (its chain
program derives each drawing row's seeds on the device), and the model queues
the chain program and the verify forward only. `complete_chain` reads, commits
and proposes the predecessor, which fills the chained rows; the runner then
builds the static part of the mask from them
(`spec_token_mask.fill_token_masked_successor`) and hands the structured rows'
drafts to the scheduler through `take_draft_token_ids`. vLLM computes the
step's bitmask only after it applied the predecessor (the order
`tests/spec/test_spec_grammar_step_order.py` pins), and `sample_tokens` hands
the model the mask; the model then queues the masked draws and the device work
that depends on them: the acceptance the next chained verify reads, and the
drafter. The model must keep every row it draws at submission drawing at
sample time, and the valid drafts the chain program counted. `plan_chain`
stops draining `"grammar"` for such rows, and `"sampling"` for the other three
controls; a row whose mask can allow no token still drains. vLLM keeps a
request's grammar when a streaming-input continuation replaces its sampling
params with ones that set no `structured_outputs`, and so does the runner:
`TTCachedRequestState.use_structured_output` stays set until the request
leaves, and `structured_output.uses_structured_output` makes such a request a
structured row for every rule above, its drafts handed to the scheduler
included. A step where vLLM marks a structured token pending and no scheduled
request is structured for the runner (`has_unseen_grammar`) drains: the runner
would hand vLLM no drafts for that grammar, so vLLM would cut the row's drafts
at sample time below the count the chain program fixed. `execute_model` waits for no
pending step before such a submission. Without either capability `plan_chain`
drains such a step as before.

The two declarations together promise the combined call: `decode_forward`
with both `spec_predecessor` and `defer_device_sampling=True`, then
`sample_deferred_decode` on its payload. A model that declares both but
refuses that call fails the first chained token-masked verify, so a model
release that adds `supports_spec_device_mask` to a model that already chains
must also implement chained deferred sampling, or this plugin version must
not run with it.

**On a plan offering `fused_sample`.** A masked step is an unchained
`argmax_ids` verify like any other: the host walks its ids and commits at most
`1 + num_valid_drafts` tokens per row, the drafter proposes from it, and the
next step's `accepted_counts` come from that walk. `fused_sample` serves the
steps without a mask. Such a plan is served with synchronous scheduling only
(section 4c), so its masked verifies take the synchronous path.

## 4k. Logprobs from an `argmax_ids` verify: `supports_spec_device_logprobs`

Approved by the submitter on 2026-11-26. Default `False`; a model without the
declaration is served exactly as the sections above state.

**What the model returns.** A model declaring the capability is sent
`spec_num_logprobs` on every `argmax_ids` verify, chained or not, whose live
rows ask for logprobs: int32 `[B]`, each live row's request `logprobs` (0 for
the committed token alone), and `-2` for a live row that asks for none and
for every padding row. It returns with the verify's ids a `SpecLogprobs`
payload (`vllm_tt_plugin.spec_decode`), for every row and column `t` of the
block:

| Field | Shape | Meaning |
| --- | --- | --- |
| `sampled_logprobs` | `[B, 1+K]` float32 | Raw natural-log probability of `argmax_ids[row, t]` over the whole vocabulary: the verify's own logits, before temperature, top-k, top-p and penalties (vLLM `logprobs_mode` `raw_logprobs`). |
| `selected_token_ranks` | `[B, 1+K]` int32 | Number of vocabulary tokens whose logit is at or above that token's own, ties included. |
| `top_logprobs` | `[B, 1+K, N]` float32 | The `N >= MAX_SPEC_DEVICE_LOGPROBS` (20) largest raw logprobs of the column, descending. |
| `top_token_ids` | `[B, 1+K, N]` int32 | Their token ids. |

Only a row sent `0` or more needs meaningful entries. The entries of a row
sent `-2` are unspecified: the runner checks the payload's shapes only and
passes those entries on, and vLLM keeps logprobs only for the requests that
ask. The model must not fail the verify over such a row, for example over a
token that its logprob candidates lack.

A verify returned unread (`read_from_device=False`) returns the pair
`(ids, payload)` from `process_decode_output_host` (or its read); one that
returns host ids sets `VerifyOutput.logprobs`. On a device-sampled step
`argmax_ids[row, t]` is a sampled row's draw (section 4i), so the payload
describes the draw. A token-masked verify (section 4j) is sent
`spec_num_logprobs` at `decode_forward` and computes the payload at
`sample_deferred_decode`, after the mask, from the logits its draws came
from; its read returns `(ids, payload)` as above.

**Which requests it serves.** `TTModelRunner._spec_payload_serves`: a request
with `logprobs` in `[0, 20]`, no `logprob_token_ids`, on a launch whose
`logprobs_mode` is `raw_logprobs` and whose plan offers no `fused_sample`
(`_spec_serves_logprobs`), and with none of the controls a token mask applies
(structured output, `allowed_token_ids`, `bad_words`, a pending `min_tokens`).
vLLM's raw logprobs follow the grammar bitmask alone, before every other
control, while the payload of a constrained row would describe its masked
logits, so such a row keeps the `logits` verify. Such a request is certifiable by the id walk
(`_request_is_argmax_certifiable`): a greedy one on any step, a sampled one
on a device-sampled step of a model declaring `spec_ids_are_sampled`. So
`_spec_mode_for_step` keeps `argmax_ids` for a step that carries it, the
proposer offers it drafts, and `spec_chain.plan_chain` chains it instead of
draining with reason `sampling`. Any other logprobs request keeps the
`logits` verify of section 4h.

**Device sampling.** `check_perform_device_sampling` keeps a step on the host
when a row asks for logprobs the device sampler cannot return (a device count
other than 8 or 32, or top-K logprobs on a model without them). Those rules
describe the device sampler's own logprobs. For a step that may be an
`argmax_ids` verify, whose logprobs come from the payload, they do not apply
when the payload serves every logprobs row of the step
(`spec_verify=True`); a step that is then built as an ordinary decode
(section 4d), front-packed or on TT lanes, decides again with them.

**The walk.** The id walk commits `argmax_ids[row, t]` at every committed
column `t`, so the payload covers every committed token for any accepted
count. `TTModelRunner._spec_payload_logprobs` checks the payload's shapes
(`check_spec_logprobs`) and publishes, for each live row's committed columns
in row order, the token, its logprob and rank, and the first `n` top ids and
logprobs, `n` the largest `logprobs` of the step's live rows, through
`build_device_logprobs`; `spec_committed_logprobs` then cuts them to the
published prefixes as for a `logits` verify. A verify sent
`spec_num_logprobs` that returns no payload raises.

## 4l. Penalties on the verify: `supports_spec_device_penalties`

**The promise.** A model declaring `supports_spec_device_penalties` (which
requires `spec_ids_are_sampled`; the platform rejects it otherwise, and a value
that is not a boolean) applies presence, frequency and repetition penalties
whenever it answers a device-sampled decode step. For row `u` and column `t`
it scores the token after column `t` as vLLM's `apply_penalties` does, over the
history the host walk of section 4h uses: the request's committed output plus
the row's first `t` drafts, with the prompt for the repetition penalty. A
drawn row draws from the penalized distribution; a greedy row (or one with
`top_k` 1) answers the argmax of its penalized logits. An undrafted row and an
ordinary decode answer column 0 the same way.

**What the runner does with it.** `TTModelRunner._decode_device_sampled` keeps
a decode step with a penalty on the device on a speculating launch, although
the model may declare `supports_device_penalties` False, which keeps governing
the prefill's first token (and an ordinary decode with a penalised row that
asks for logprobs, below). `TTModelRunner._request_is_argmax_certifiable` then
certifies a penalised request on such a step, so it is speculable, its verify
asks for `argmax_ids` instead of `logits`, and `spec_chain.plan_chain` chains it
instead of draining with reason `sampling`.

**What the model receives.** The step's `sampling_params` carry each row's
penalties, and `prompt_tokens` and `output_tokens` carry each row's prompt and
committed output (`-1` padded), as on any device-sampled step with a penalty.
On a chained verify `output_tokens` lacks the predecessor's commit, which the
runner has not read yet; the model counts that commit itself, from the count it
continues the row from. The model keeps a request's penalty history across
the request's commits, its chained verifies and `slot_remap` row moves. The
history belongs to the request, not to the slot: `release_request(slot)` ends
the released request's history, and a prefill into a slot starts the
prefilled request's history from its own prompt and output, so the first
penalised draw of a request that reuses a slot never counts the tokens of the
request that held the slot before. An adapter without `release_request` must
still drop the old history at the new prefill.

**With a token mask.** On a model that also declares
`supports_spec_device_mask`, a penalised row with structured output or a token
filter is certifiable on a token-masked verify (section 4j). The model applies
the penalties after the mask, as vLLM applies them after the grammar bitmask
and the token filters: a masked token stays ruled out, a drawn row draws from
the masked penalized distribution, and a greedy row (or one with `top_k` 1)
does not draw under the mask but answers the argmax of its masked penalized
logits. On an unchained token-masked verify `prompt_tokens` and
`output_tokens` come with `decode_forward` and the penalties with
`sampling_params` at `sample_deferred_decode`; on a chained one all of them
come with `decode_forward`, and the model counts the predecessor's commit
before its chain program builds the rows.

**Boundaries.** A penalised row that asks for logprobs keeps the `logits`
verify: the payload of section 4k would describe the penalized logits, while
vLLM's raw logprobs precede the penalties, and a penalised draw need not be
among the raw logits' candidates (`_spec_payload_serves`). For the same reason
an ordinary decode (section 4d) with such a row, for example the draftless
first decode after a prefill on a plan with `supports_narrow_decode`, does not
keep its penalties on the device: `_decode_device_sampled` decides it without
the capability, so the step samples on the host unless the model declares
`supports_device_penalties`. The capability thus never sends a model a
device-sampled step whose row carries both a penalty and logprobs. Admission is
unchanged: on a launch whose plan keeps no `supports_narrow_decode` and serves
no `logits`, a penalised request is still refused per request.

## 4m. Top-p with top-k off on the device: `supports_spec_device_top_p`

Approved by the submitter on 2026-11-26. Default `False`; valid only with
`spec_ids_are_sampled`. A model without the declaration is served exactly as
the sections above state.

**Which rows.** A sampled request whose `top_k` is off (below 1, or at least
the vocabulary, which `InputBatch` stores as the vocabulary size) and whose
`top_p` is below 1. Without the capability `check_perform_device_sampling`
sends a step with such a row to the host, because its top-k exceeds
`max_device_top_k`; with it, on a step that may be an `argmax_ids` verify
(`spec_verify=True`) of a launch whose plan offers no `fused_sample`, the row
does not count against `max_device_top_k`. A plan offering `fused_sample` asks
for it in place of `argmax_ids` (section 4c), and a `fused_sample` verify
carries no top-p certificate, so such a launch keeps the host route, as
`_spec_serves_logprobs` does for section 4k. The step stays device-sampled,
the row is certifiable by the id walk as any device-sampled row (section 4i),
and its verify carries it in `sampling_params` with its own `top_k` and
`top_p`. A step built as an ordinary decode (section 4d), front-packed or on
TT lanes, decides without the exception and samples such a row on the host. A finite `top_k` above `max_device_top_k`, and `top_p == 1` with
top-k off, keep the host route.

**What the model does.** For every column of such a row the verify's id is a
draw from vLLM's full-vocabulary nucleus at the row's temperature: the
largest tokens while the mass before them is below `top_p`. The model draws on
the device when it can prove the nucleus lies inside the candidates its device
sampler draws from, and otherwise draws the column again from the step's full
logits when the verify is read, before its ids are returned. A column whose
nucleus cut lies within the model's floating-point error of `top_p` is not
proven: the model draws it again, computing the nucleus in at least float64.
vLLM's own host cut adds float32 probabilities in ascending order, so for a
cut within float32 rounding of `1 - top_p` the two can keep different tokens;
outside that band the ids the model returns are draws from the same nucleus.
Equal logits at the cut are one more exception: the nucleus keeps only part of
such a group, the model keeps it in its own order (a Qwen3.8 model keeps the
lowest ids), and vLLM's host cut sorts equal values in an unspecified order.
Both keep the same logits with the same probabilities; which ids of the group
they keep can differ.

**What the runner does.** A read may draw columns again from device logits, so
the runner keeps every device operation that could overwrite those logits
behind the read: `spec_chain.plan_chain` returns no chain on an unread verify
holding such a row (drain reason `top_p`), and
`spec_chain.prefill_over_pending` runs no prefill behind it
(`model_input.spec_verify_holds_top_p_rows`).

**With other controls.** Such a row may also carry a token mask (section 4j)
or a penalty (section 4l). vLLM applies top-p after the grammar bitmask, the
token filters and the penalties, and the model proves its certificate, draws
and, for a column it draws again, reads the step's logits after the row's
mask and penalties. A token-masked step holding such a row stays
device-sampled (`_decode_mask_sampled` decides with `spec_verify=True`) and
chains nothing behind it either. Its logprobs, when it asks for some and has
no mask or penalty, come from the payload of section 4k, a column drawn again
taking its entries from the step's full logits.

## 5. One request, from prefill to release

The sequence below follows a single request A on a launch that declares
`supports_spec_decode`, declares `device_propose` in `spec_requirements`,
returns a `SpecPlan` with `effective_k` 5 and `supports_narrow_decode=True`,
uses the `custom_class` method, and runs with asynchronous scheduling. The
plan offers `accept_modes=("argmax_ids",)` and A is greedy; on a model serving
`logits` with a sampled A, steps 5 and 6 differ as section 4h describes. Each
step names who acts.

1. **The scheduler** admits A and schedules a prefill.
   **`TTModelRunner._alloc_prefill_state_slots`** assigns A a device state slot
   and records it in `TTModelRunner._req_state_slot`.
   **`TTModelRunner._prepare_model_inputs`** removes A's
   `TTModelRunner._req_accepted_counts` entry, so A's first decode step reads
   the post-prefill default of 1. **The adapter** runs the prefill and commits
   one token for A.
2. First decode step. **`TTModelRunner._drafts_to_verify`** finds no draft for
   A, and **`TTModelRunner._spec_row_state`** produces `num_valid_drafts` 0 and
   `accepted_counts` 1 on A's row. **`vllm_tt_plugin.model_runner._step_verifies`** returns
   false, because `supports_narrow_decode` holds and no other rule of section
   4d makes the step a verify, so **`TTModelRunner._prepare_model_inputs`**
   sends the ordinary `[B, 1]` decode call. A model that had not declared
   `supports_narrow_decode` would receive the `[B, 1+K]` verify here instead,
   with `num_valid_drafts` 0 on every row.
3. Bootstrap. **The adapter** must initialize whatever drafter state it needs
   from whichever of those two calls it received, or from A's last prefill
   chunk. **`TTModelRunner`** tells a model with `MambaSpec` groups which
   prefill rows end their prefill through
   `mamba_state.intermediate_prefill_mask`. An adapter that initializes
   its drafter only inside the verify call never drafts on a launch whose first
   decode step is the ordinary one, and the plugin reports nothing, because
   declining to draft is a legal answer.
4. Proposal. **`TTAsyncDecodeController`** drains the ordinary step and calls
   **`TTModelRunner.propose_after_plain_step`**, which calls
   **`TTModelRunner._propose_model_drafts`**, which pads the one-column
   committed block to `1+K` and calls **the adapter's**
   `propose_draft_tokens` with `hidden=None`. **The adapter** returns a
   `DraftOutput` whose `num_valid` entry for A's row is 5.
   **`TTModelRunner._propose_model_drafts`** validates dtype, shape and range
   and stores A's five ids in `TTModelRunner._proposed_draft_token_ids`.
5. Verification. On the next decode step **`TTModelRunner._drafts_to_verify`**
   hands those five ids back inside the scheduler's lookahead reservation,
   **`vllm_tt_plugin.model_runner._step_verifies`** returns true, and
   **`TTModelRunner._spec_candidate_block`** widens A's row to `[1 + 5]`
   columns. **`TTAsyncDecodeController.submit_async_decode`** sees
   `TTModelInput.spec_mode` and registers the step with `overlap_ok=False`.
   **The adapter** returns a `VerifyOutput` carrying `argmax_ids` of shape
   `[B, 6]` and, if its drafter needs one, a hidden handle.
6. Acceptance. **`TTModelRunner.walk_spec_acceptance`** calls
   **`accept_greedy_drafts`**, which compares the adapter's choice at each
   candidate position against the draft at that position and stops at the
   first mismatch, producing A's committed block and its count. In `logits`
   mode it calls `accept_sampled_drafts` instead (section 4h).
7. Commit. **`TTModelRunner.commit_spec_acceptance`**, on the engine thread,
   calls **`TTModelRunner._apply_committed_spec_tokens_to_state`**, which
   appends A's accepted prefix to A's output tokens and writes
   `TTModelRunner._req_accepted_counts[A]` to the length of that prefix.
8. Next proposal. The same **`TTModelRunner.commit_spec_acceptance`** call
   then runs **`TTModelRunner._propose_model_drafts`** again, this time with
   the `[B, 1+K]` committed block, the real `accepted_counts`, and the hidden
   handle **the adapter** returned in step 5. **The adapter** either offers
   drafts again, returning to step 5, or returns
   `DraftOutput.num_valid` 0 for A's row. After a zero, the next step is a
   verify if A's count from step 7 exceeds 1, and an ordinary decode
   afterwards.
9. Release. When `SchedulerOutput.finished_req_ids` contains A,
   **`TTModelRunner._update_states`** calls
   **`TTModelRunner._release_model_request`**, which calls **the adapter's**
   optional `release_request(current_slot)` while A's current slot is known,
   if the adapter defines that hook (section 4g). **The adapter** releases
   A's model-owned drafter state inside `release_request`; an adapter without
   that hook is never told that A is gone.
   **`TTModelRunner._release_dead_state_slots`** then drops A from
   `TTModelRunner._req_state_slot`, and
   **`TTModelRunner._prepare_model_inputs`** drops A from
   `TTModelRunner._req_accepted_counts` once A has left
   `TTModelRunner.requests`. **`TTModelRunner._update_states`** also sends
   the release notification when `SchedulerOutput.preempted_req_ids`
   contains A.

## 6. What a verify returns, column by column

The input block's column `j` carries the token at candidate position `j`:
column 0 the row's last committed token, columns 1..K its drafts. A verify's
return is indexed by **drafted position**, not by input column:

| Return column | What it is |
| --- | --- |
| `j` for `j < K` | The model's choice at candidate position `j`, which is the token draft `j` has to match |
| `K` | The bonus, the choice that follows a fully accepted row |

So for `argmax_ids` the committed block is the return truncated at the accepted
count, with no column spent echoing an input the runner already holds, and for
`logits` column `j` is the distribution the accept test for draft `j` reads.
A row with `num_valid_drafts` of `n` finds its bonus at column `n`.

This is upstream's layout: its greedy kernel compares `target_argmax[pos]`
against `draft_token_ids[pos]` and writes the committed token at `pos`, so a
kernel or a test ported from upstream needs no index adjustment. It is spelled
out because it is invisible from the shape: `[B, 1+K]` in and `[B, 1+K]` out
admits an off-by-one that only shows up as wrong output text.

## 7. What the plugin does with a refusal

`resolve_speculative_plan` rejects unsupported launch settings during
configuration. `TTPlatform.validate_request` rejects unsupported sampling
controls during request admission. `submit_decode` validates `VerifyOutput`
at execution time and raises the corresponding type or mode error. These
checks report the offending values. On a model that does not serve `logits`, a
non-zero temperature or a penalty is admitted without draft publication on a
launch with narrow decode, and refused per request on a launch without it
(section 4d; a model declaring `spec_ids_are_sampled` publishes drafts for a
sampled request on a device-sampled step, section 4d rule 2, and one also
declaring `supports_spec_device_penalties` for a penalised request, section
4l). Structured
output follows the same narrow-decode rule. Logprobs, `bad_words`,
`allowed_token_ids` and `min_tokens` are refused, except the last three where
the verifies can carry a device token mask, which also speculates structured
output (section 4j); a model that serves `logits`
speculates for all of them (section 4h). The ordinary async capability check
separately permits
synchronous fallback with a warning, as specified in section 4c.
