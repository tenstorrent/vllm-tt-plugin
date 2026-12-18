# Device grammar sampling

Structured outputs (JSON schema, regex, choice, grammar) restrict which tokens a
request may generate. vLLM builds an allowed-token mask for each structured
request at every step. Without device grammar, the plugin reads the full logits
back to the host and vLLM samples there. With device grammar, the logits stay
on the device, the plugin uploads the small packed mask, and the model's device
sampler picks the token.

This page is for model authors. It covers:

1. [Quick guide](#quick-guide): the steps to enable device grammar on a model.
2. [When device grammar runs](#when-device-grammar-runs): every check that
   selects device grammar, host grammar, or an error.
3. [Adapter contract](#adapter-contract): what the model must implement.
4. [Validate and benchmark](#validate-and-benchmark): how to prove the device
   path runs and compare it with host grammar.

Operator settings are in
[Structured Output Sampling](CONFIGURATION.md#structured-output-sampling).
Capability keys are in the [capability reference](MODEL_CAPABILITIES.md).
Decode input commands are in the
[decode reload contract](DECODE_RELOAD_CONTRACT.md).

**Performance.** Device grammar removes the per-step full-logits readback and
host sampling. Expect the largest decode gain with many concurrent requests,
random sampling and smaller models. Expect little gain with greedy decoding,
batch size 1, or large models, where the forward dominates the step. Time to
first token can be slightly higher. Measure each model; see
[Compare host and device grammar](#compare-host-and-device-grammar).

**Reference implementation.** Open work: tenstorrent/tt-metal#60370. To
find the models that support it today, search tt-metal `models/` for
`supports_device_grammar`.

## Quick guide

Prerequisite: the model already supports device sampling
(`supports_sample_on_device`) and serves correct output through the plugin.

| Step | Action | Details |
| --- | --- | --- |
| 0 | Add a vLLM Model Tests entry to the unmodified model and run it. This is the host-grammar baseline. If it fails, fix host grammar or the entry first. | [Device tests and benchmark](#device-tests-and-benchmark), [compare](#compare-host-and-device-grammar). |
| 1 | Pick the implementation path. | A ttt_compat `Generator` with the shared sampler: [reuse it](#reusing-the-ttt_compat-implementation). Your own generator: implement [the methods](#methods-the-plugin-calls). |
| 2 | Implement or reuse the deferred decode, the deferred sample and the mask. | [Methods](#methods-the-plugin-calls), [grammar mask](#grammar-mask). |
| 3 | Warm up and capture the grammar-on sampling traces. | [Traces and warmup](#traces-and-warmup). |
| 4 | Add host tests and run them locally. | [Host tests](#host-tests). |
| 5 | Declare the capability. | [Capability declaration](#capability-declaration). |
| 6 | Run the entry on the feature branch and compare with step 0. | [Compare host and device grammar](#compare-host-and-device-grammar). |

Tracing the main checks for one decode step helps when the device path does
not run:

```text
startup:  supports_device_grammar absent or False      host grammar (no log)
startup:  supports_device_grammar invalid              raise
startup:  sample_on_device_mode set                    else host grammar (INFO)
startup:  warmup enabled, or trace_mode=none           else host grammar (WARNING)
load:     enable_device_grammar(), then
          device_grammar_enabled and
          sample_deferred_decode present               else host grammar (WARNING)
step:     decode step, every row device-eligible       else host grammar (no log)
step:     deferred decode + deferred sample            on failure: runner stops
```

## When device grammar runs

### Startup checks

`TTPlatform.check_and_update_config` raises at startup for these. An absent
`supports_device_grammar` is `False`: the model serves host grammar.

| Condition | Result |
| --- | --- |
| `supports_device_grammar` is not a `bool` | Raise. |
| `supports_device_grammar=True` without `supports_sample_on_device=True` | Raise. |
| `supports_device_grammar=True` on a block-output model (`output_tokens_per_step > 1`) | Raise. |
| `sample_on_device_mode` set on a model without device sampling | Raise. |
| Structured request to a block-output model | Request rejected at admission. |

`TTModelRunner` then keeps host grammar, without an error, when:

| Condition | Log |
| --- | --- |
| `sample_on_device_mode` is unset (the default) | INFO: `TT device grammar runtime activation is disabled` |
| `trace_mode` is not `none` and `enable_model_warmup` is `false` | WARNING: `TT device grammar sampling requires model warmup` |

### Load-time checks

After loading the model, `TTModelRunner.load_model`:

1. calls `enable_device_grammar()` if the model defines it;
2. reads `device_grammar_enabled`;
3. checks that `sample_deferred_decode` is callable.

If step 2 is `False` or step 3 fails, the runner logs a WARNING
(`TT model declares device grammar support but this runtime layout has no
compatible sampler`) and keeps host grammar. A mesh layout the sampler cannot
serve therefore falls back instead of failing.

### Per-step routing

Device grammar runs only on **decode** steps. Each step makes one decision for
the whole batch: one ineligible row moves the whole step to host sampling. The
decision is made before the forward is submitted.

Both `sample_on_device_mode` values, `all` and `decode_only`, allow device
grammar on decode. Greedy and random sampling (temperature, `top_p`, `top_k`)
are both eligible. These conditions send the step to host sampling:

| Condition | Note |
| --- | --- |
| Prefill step, including chunked prefill | Structured prefill always samples on host. |
| Loaded model reports `supports_sample_on_device=False` | The instance can narrow the class declaration. |
| A row with temperature above 0 and `top_k` unset or above `max_device_top_k` | Only when `max_device_top_k` is declared. Otherwise the sampler clamps `top_k`. See [default top-k](CONFIGURATION.md#default-top-k-for-device-sampling). |
| Penalties, with `supports_device_penalties=False` | The default is `True`. A request that omits a penalty gets the server default, which the model's generation config can set. |
| A seeded row, with `seeded_sampling_policy: host` | |
| Positive `min_p` with a bounded sampler or an older TT-Metal payload | With the updated payload, the unbounded sampler can combine per-row thresholds with a decode grammar mask. |
| `logit_bias`, `bad_words`, `allowed_token_ids`, `min_tokens`, custom logits processors | Host-only sampling options. |
| Any row requests logprobs while the step has grammar, including `logprobs=0` | |
| A speculative verify in `logits` accept mode | The host applies the grammar. |

The plugin does not log which condition moved a step to host.

Only structured requests that the step schedules count. A step that schedules
none samples on device without a mask, even when other structured requests
hold batch rows; it is not deferred.

### Sync and async scheduling

Device grammar works with and without async scheduling. Async scheduling
itself requires `supports_async_decode`; see the
[decode reload contract](DECODE_RELOAD_CONTRACT.md#additional-requirements-for-supports_async_decode).
Under async scheduling:

- vLLM still calls `sample_tokens()` for step N before `execute_model()` for
  step N+1, so the two calls stay in order.
- The plugin reads the sampled tokens with
  `read_decode_output(tokens, async_read=True)` and may submit the next decode
  before that read completes.
- That next decode reads its input tokens from the device when the batch is
  steady (`reload_inputs=False`). They must be the tokens
  `sample_deferred_decode` drew.

[Scheduling](SCHEDULING.md#when-steady-async-decode-is-allowed) describes when
steps overlap.

### Speculative decoding and other modes

| Mode | Behavior |
| --- | --- |
| Speculative `logits` verify | Host grammar. |
| Speculative `argmax_ids` verify | Uses `supports_spec_device_mask`, not this contract ([SPEC_DECODE_CONTRACT.md, section 4j](SPEC_DECODE_CONTRACT.md#4j-token-masked-verifies-supports_spec_device_mask)). |
| Speculative launch without a `logits` accept mode | Rejects structured requests at admission, unless the plan keeps `supports_narrow_decode`. Then a step without a masked verify is an ordinary decode and follows this page. |
| Lane mode (`folds_dp_into_lanes`) | Decode supports device grammar; prefill samples on host. |
| Multi-process data parallelism | Each rank decides on its own. |
| Row-sharded sampling (`sampling_dp > 1`) | Not supported. The ttt_compat adapter reports `device_grammar_enabled=False`. |
| Block-output models | Rejected at startup or admission. |

The plugin's tests do not cover narrow decode together with
`supports_device_grammar`.

## Adapter contract

### Why sampling is deferred

vLLM computes the grammar mask at sample time, after `execute_model()` has
submitted the forward. The decode step is therefore split into two calls:

```mermaid
sequenceDiagram
    participant vLLM
    participant Plugin as TT model runner
    participant Model as Model adapter
    vLLM->>Plugin: execute_model()
    Plugin->>Model: decode_forward(..., defer_device_sampling=True)
    Model-->>Plugin: payload (logits stay on device)
    vLLM->>vLLM: fill packed mask from each grammar's state
    vLLM->>Plugin: sample_tokens(grammar_output)
    Plugin->>Plugin: reorder mask rows into TT row order
    Plugin->>Model: sample_deferred_decode(payload, sampling_params=..., grammar_bitmask=...)
    Model-->>Plugin: sampled tokens (device)
    Plugin->>Model: read_decode_output(...) or process_decode_output_host(...)
```

Between the two calls the adapter holds exactly one pending payload. The
plugin never submits another decode before consuming it.

### Capability declaration

```python
class MyModelForCausalLM(Generator):
    decode_input_update_contract = 1
    model_capabilities = {
        "supports_sample_on_device": True,
        "supports_device_grammar": True,
        "max_device_top_k": 32,  # exact stochastic top-k bound of the device sampler
        ...
    }
```

| Key | Rule |
| --- | --- |
| `supports_device_grammar` | Must be a `bool`. |
| `supports_sample_on_device` | Must be `True` when `supports_device_grammar` is `True`. |
| `max_device_top_k` | Strongly recommended. Without it, a larger `top_k` stays on device and the sampler clamps it. |
| `supports_device_penalties` | Defaults to `True`. Declare `False` if the device sampler cannot apply penalties. |
| `supports_async_decode` | Required for async scheduling; see [sync and async](#sync-and-async-scheduling). |

Declare `model_capabilities` on the class and the instance: platform admission
reads the class, and runtime sampling reads the instance (see
[ownership and resolution](MODEL_CAPABILITIES.md#ownership-and-resolution)).

The declaration is a static promise. `device_grammar_enabled` reports runtime
support, so a mesh layout the sampler cannot serve falls back to host grammar.

### Methods the plugin calls

| Member | Requirement |
| --- | --- |
| `enable_device_grammar()` | Optional. Called once after load, before warmup. Allocate the persistent mask buffers on every replica before any trace capture. If the loaded layout is unsupported, leave the feature disabled instead of raising. |
| `device_grammar_enabled` | `True` only when every replica can apply a mask. `False` keeps host grammar. |
| `warmup_model_decode(..., can_sample_device_grammar=True)` | Compile, and capture when tracing, the grammar-on sampling variant of every warmed sampling configuration except logprobs. |
| `decode_forward(..., defer_device_sampling=True)` | See [deferred decode](#deferred-decode). |
| `sample_deferred_decode(payload, sampling_params=..., grammar_bitmask=...)` | Required. See [deferred sample](#deferred-sample). |
| `read_decode_output(tokens, async_read=True)` | Async scheduling: start token readback and return host output handles plus read events, as for ordinary async decode. Without this hook, sampling must already return host tensors. |
| `process_decode_output_host(tokens, is_tokens=True)` | Sync scheduling: accept the device output of `sample_deferred_decode`, as for ordinary device sampling. |

#### Deferred decode

`decode_forward(..., defer_device_sampling=True)` receives the usual decode
arguments with these differences:

- `defer_device_sampling=True`;
- no `sampling_params`;
- `read_from_device=False`;
- the reload commands from the
  [decode reload contract](DECODE_RELOAD_CONTRACT.md).

The adapter must:

1. **Run the forward with the device-sampling layout.** Use
   `on_device_logits=True` and the device-sampling trace variant.
2. **Not sample, and not change sampler state.** Leave seeds, penalty history
   and the slot remap untouched.
3. **Return one opaque payload.** It owns the device logits and everything
   sampling needs later: positions, `prompt_tokens`, `output_tokens`,
   `slot_remap`, the trace flags and the reload commands.
4. **Allow only one pending payload.** Another `decode_forward` before the
   payload is consumed must raise.

The plugin treats the payload as opaque and only hands it back.

#### Deferred sample

`sample_deferred_decode(payload, sampling_params, *, grammar_bitmask)` must:

1. **Consume the payload exactly once.** A stale or already-consumed payload
   raises and leaves the pending one intact.
2. **Validate before changing any state.** Check the mask
   ([grammar mask](#grammar-mask)) and reject logprobs and row-sharded
   sampling before the slot remap, seeds or penalty history change.
3. **Apply the captured commands, not new ones.** Use the payload's reload
   commands, positions and `slot_remap` exactly as an immediate device-sampled
   `decode_forward` would. `sampling_params` and `grammar_bitmask` are the only
   new inputs.
4. **Return the immediate path's output.** That is what
   `decode_forward(..., sampling_params=..., read_from_device=False)` returns:
   device tokens per replica.
5. **Feed the sampled tokens back.** Write them to the persistent token buffer
   the next decode reads, as an immediate device-sampled decode does
   ([persistent token feedback](DECODE_RELOAD_CONTRACT.md#additional-requirements-for-supports_async_decode)).
6. **Fail permanently on error.** Any exception means the decode was submitted
   but sampler state may be partly advanced. Mark the adapter failed and make
   every later `decode_forward` and sampling call raise. The plugin also stops
   the runner, and nothing retries on host.

`sample_decode_on_device(...)` must reject a deferred payload, so the two
entry points cannot be mixed.

### Grammar mask

| Property | Requirement |
| --- | --- |
| Type | `torch.int32` on host, rank 2. |
| Shape | `[rows, ceil(vocab_size / 32)]`, where `vocab_size` is vLLM's `model_config.get_vocab_size()`. It must equal the sampler's vocabulary size. |
| Bits | Word `w`, bit `j` (LSB first) allows token `32 * w + j`. This is vLLM's and xgrammar's packing. Bits at or above `vocab_size` are ignored. |
| Rows | Row `r` is decode row `r`, in the same order as `sampling_params` and the post-remap device rows. Rows without a structured request are `-1` (all allowed). |
| Row count | One sampler: at most `max_batch_size` rows; the adapter pads the rest as all-allowed. Several replicas in one adapter (`data_parallel > 1`): the sum of the replicas' `max_batch_size`, split in replica order. |
| Empty rows | A row that allows no token is invalid and must raise during validation. |
| Lifetime | Each call replaces the whole mask. Nothing carries over between steps. |
| Absent mask | Under async scheduling, `grammar_bitmask` is `None` when every structured request in the step finished while it was in flight. Sample as without grammar. |

Apply the mask after penalties and before temperature, top-k, top-p and
argmax. Disallowed logits become `-inf`. Padded vocabulary entries beyond
`vocab_size` must stay excluded.

### Traces and warmup

- **Separate trace variant.** Grammar-on sampling is its own trace variant.
  The reference implementation keys sampling traces by grammar on/off, beside
  penalties, logprobs and force-argmax.
- **Allocate first.** Mask buffers must exist before any trace is captured. A
  buffer allocated while a trace is live can be overwritten when that trace
  replays. The reference `enable_device_grammar()` raises if any model trace
  was captured first.
- **Warm up when tracing.** A trace records only programs that are already
  compiled; an uncompiled one fails capture with
  `TT_FATAL: !is_capturing_trace`. Warmup compiles every grammar variant
  first and captures second. With `trace_mode: none`, warmup is not required.
- **Trace memory.** Grammar variants enlarge the sampling trace footprint.
  Check `trace_region_size` for large models.
- **Wrapped samplers.** An adapter that wraps or patches `sampling.sample` must
  forward the `grammar_bitmask` keyword, as the reference PR does for Gemma4.

### Reusing the ttt_compat implementation

An adapter built on `models/ttt_compat/tt/generator.py` `Generator` and the
shared `models/common/sampling` sampler already implements the
[adapter contract](#adapter-contract). To opt in, check that:

1. every replica exposes `model.sampling` as a `SamplingGenerator`;
2. `sampling_dp == 1`;
3. the padded vocabulary splits into vocab shards of whole 32-token words;
4. the adapter declares the capability, as in
   [capability declaration](#capability-declaration).

| Piece | Location (tt-metal#55892) |
| --- | --- |
| Payload, `enable_device_grammar`, `decode_forward` deferred branch, `sample_deferred_decode`, failure latch | `models/ttt_compat/tt/generator.py` |
| Grammar trace key, mask validation, `grammar_bitmask` on `sample`/`capture_trace`/`precompile` | `models/common/sampling/generator.py` |
| `format_grammar_bitmask`, persistent buffers, on-device unpack and `-inf` mask | `models/common/sampling/tt_sampling.py` |
| Grammar-on warmup sweep | `models/common/warmup/warmup_utils.py` |
| Capability description | `models/common/model_capabilities.py` |

An adapter with its own generator implements the
[methods](#methods-the-plugin-calls) directly. It can still reuse
`TTSampling.enable_device_grammar`, `update_grammar_bitmask` and
`format_grammar_bitmask` for the mask itself.

## Validate and benchmark

Host tests run locally. Device tests and the benchmark run in tt-metal's
vLLM Model Tests workflow (`.github/workflows/vllm-model-tests.yaml`), so no
local Tenstorrent hardware is needed.

### Host tests

Add host tests for the model-side pieces and run them locally in the model's
Python environment. The reference is tt-metal
`models/demos/gemma4/tests/unit/test_device_grammar_host.py`. Cover:

- a deferred decode is sampled exactly once, with its mask, and writes its
  tokens to the feedback buffer;
- an immediate decode passes its mask to the sampler;
- a stale payload raises, and a failed sample stops all later decoding;
- the class declares `supports_device_grammar`, and the instance drops it when
  the loaded mesh has no device sampler.

If you change shared tt-metal code, also run
`models/common/tests/test_sampling.py`, `test_tt_sampling.py` and
`test_decode_update_contract.py`.

### Device tests and benchmark

Add one entry for the model to tt-metal
`tests/pipeline_reorg/vllm_model_tests.yaml`. If the model is missing from the
`model` choices in `vllm-model-tests.yaml`, add it there too.

| Key | Value |
| --- | --- |
| `model`, `skus` | The model and its hardware. |
| `tt-config` | The model's serving config, with `sample_on_device_mode` set. |
| `additional-server-args` | The model's serving arguments. Set `--max_num_seqs`, with underscores, to the model's maximum batch size: `examples/server_example_tt.py` reads only that spelling and otherwise sets 32. Check the resolved `max_num_seqs` in the server log. |
| `extra-env` | The model's environment variables and `VLLM_LOGGING_LEVEL=DEBUG`. |
| `structured-output` | `true` |
| `sampling-tests` | `true` |
| `sampling-test-filter` | `structured_output` |
| `server-default-top-k` | Only when the model's default `top_k` is unset or above `max_device_top_k`; see [default top-k](CONFIGURATION.md#default-top-k-for-device-sampling). |

Each job of this entry runs these steps:

| Step | Checks | Measures |
| --- | --- | --- |
| `vllm bench serve`: random data, 100 input and 100 output tokens, 32 prompts | Plain decode works. | TTFT, TPOT, throughput |
| vLLM's `benchmark_serving_structured_output.py`: `json-unique`, 32 prompts, 1024 output tokens | `correct_rate(%)` is 100. | TTFT, TPOT, throughput |
| `tests/tt/test_structured_output_dp1.py` | Structured and plain requests in one batch, and reused slots, return valid output. Assumes 32 slots: the workflow does not pass `--tt-max-num-seqs`. At another capacity it still checks every answer, but does not fill each slot exactly once. | — |

The benchmark sends all 32 prompts at once and the server decodes
`--max_num_seqs` of them at a time. As requests finish, the batch shrinks, so
one job also exercises the model's smaller decode batch sizes. No sweep over
concurrency or scheduling mode is needed.

### Compare host and device grammar

Host grammar is validated and measured first, before any grammar code: device
grammar also relies on it, because structured prefill and every ineligible step
sample on the host. Run the same entry twice:

| Run | tt-metal branch |
| --- | --- |
| Host grammar | The model without the device-grammar change ([quick guide](#quick-guide) step 0). |
| Device grammar | The feature branch. |

There is no switch that turns off device grammar alone: unsetting
`sample_on_device_mode` moves *all* sampling to the host. If the plain
`vllm bench serve` results differ between the two runs, the change also
affected plain decode. Then rerun the host side on a temporary copy of the
feature branch with `supports_device_grammar: False`, so only the declaration
differs.

```bash
gh workflow run vllm-model-tests.yaml --repo tenstorrent/tt-metal \
  --ref BRANCH -f model=MODEL -f sku="SKU" -f vllm-tt-plugin-ref=PLUGIN_SHA
```

Pass the same plugin SHA to both runs, so only the model changes.

Before comparing, read the model's `generation_config.json`. The
structured-output benchmark sends `temperature=0.0` and `repetition_penalty=1.0`.
vLLM resets `min_p` to zero for greedy sampling. Check the effective server
defaults for `presence_penalty` and `frequency_penalty`. If either is nonzero and
the model sets `supports_device_penalties=False`, the plugin samples on the host
in both runs.

Compare the two jobs:

| Metric | Source | Expected |
| --- | --- | --- |
| `correct_rate(%)` | Structured-output result | 100 in both runs. |
| Mean TPOT, output throughput, mean TTFT | Structured-output result | Device grammar is equal or better. |
| Device-grammar steps in the timed benchmark | Count one step per `TT device grammar sampling active` line in the server log during the timed benchmark. Exclude the warm-up prompt and the sampling tests. | 0 for host grammar, more than 0 for device grammar. |
| Plain `vllm bench serve` results | Plain benchmark result | About the same in both runs. |

- No workflow step counts the log lines. Count them in the server log
  artifact. The sampling tests also log them, so lines from the whole log do
  not show that the timed benchmark used device grammar.
- A `correct_rate` below 100 is not always a grammar bug. An output can run into
  the 1024-token limit while it is still valid so far. Read the failing outputs
  before you blame the grammar.
- Reference result: the Gemma4 device-grammar PR in tt-metal
  (tenstorrent/tt-metal#68349).

## Not covered

The plugin keeps host sampling for these; an adapter need not handle them on
device:

- structured prefill;
- logprobs, including `logprobs=0`;
- row-sharded sampling (`sampling_dp > 1`);
- speculative `logits` verifies;
- block-output models;
- host-only options (`logit_bias`, `bad_words`, `allowed_token_ids`,
  `min_tokens`, custom logits processors).
