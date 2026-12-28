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

**Performance.** Concurrent random sampling can benefit most. Greedy decoding,
single requests and large models may see little gain.
[Measure each model](#compare-host-and-device-grammar).

**Reference implementations.** See [tt-metal#60370](https://github.com/tenstorrent/tt-metal/issues/60370). To
find the models that support it today, search tt-metal `models/` for
`supports_device_grammar`.

## Quick guide

Prerequisite: the model already supports device sampling
(`supports_sample_on_device`) and serves correct output through the plugin.

| Step | Action | Details |
| --- | --- | --- |
| 0 | Run the [baseline](#device-tests-and-benchmark) on the unmodified model. | Fix host-grammar failures first, if any. |
| 1 | Follow ordinary decode through selection and feedback. | Locate [where sampling can wait](#deferred-decode) for the mask. |
| 2 | Write a [host test](#host-tests) for one missing behavior. | Run it locally. Confirm it fails for the expected reason. |
| 3 | Make the smallest change that passes it. | Refactor and rerun. Reuse tests for inherited behavior. |
| 4 | Repeat steps 2–3 for each remaining behavior. | Cover [adapter methods](#methods-the-plugin-calls), [masks](#grammar-mask), [warmup and replay](#traces-and-warmup). |
| 5 | Test and [declare support](#capability-declaration) on the selected adapter. | Rerun the model's sampling tests. |
| 6 | Repeat the baseline job with identical settings. | [Verify both correctness and device use](#compare-host-and-device-grammar). |

Tracing the main checks for one decode step helps when the device path does
not run:

```text
startup:  supports_device_grammar absent or False      host grammar (no log)
startup:  supports_device_grammar invalid              raise
startup:  warmup enabled, or trace_mode=none           else host grammar (WARNING)
startup:  sample_on_device_mode set                    else host grammar (INFO)
load:     enable_device_grammar() if callable, then
          device_grammar_enabled and
          sample_deferred_decode callable              else host grammar (WARNING)
step:     decode step, every row device-eligible       else host grammar (no log)
step:     deferred decode + deferred sample            on failure: runner stops
```

## When device grammar runs

### Startup checks

| [Platform check](../src/vllm_tt_plugin/platform.py) | Result |
| --- | --- |
| `supports_device_grammar` | Must be a boolean. Absent or `False` keeps host grammar. |
| Device sampling | Startup requires `supports_sample_on_device=True` if `supports_device_grammar=True` or `sample_on_device_mode` is set. |
| Block output (`output_tokens_per_step > 1`) | Startup rejects `supports_device_grammar=True`. Admission rejects structured requests. |

| Runner fallback to host grammar | Log |
| --- | --- |
| `trace_mode` is not `none` and `enable_model_warmup` is `false` | WARNING: `TT device grammar sampling requires model warmup` |
| `sample_on_device_mode` is unset (the default) | INFO: `TT device grammar runtime activation is disabled` |

### Load-time checks

When startup permits device grammar, [`TTModelRunner.load_model`](../src/vllm_tt_plugin/model_runner.py)
checks the [adapter](#methods-the-plugin-calls) before KV allocation and warmup.

1. Call `enable_device_grammar()` once if callable. Ignore its return value.
2. Immediately read `device_grammar_enabled` (defaults to `False`).
3. Check that `sample_deferred_decode` is callable.

If step 2 is false or step 3 fails, the runner keeps host grammar and
warns that `this runtime layout has no compatible sampler`.

### Per-step routing

Both `all` and `decode_only` allow greedy and random device grammar
sampling on **decode**. The runner decides before submitting the forward.
One ineligible row moves the whole batch to host sampling.

| Host sampling condition | Note |
| --- | --- |
| Structured prefill, including chunked prefill | The host applies the grammar to the first generated token. |
| Loaded model reports `supports_sample_on_device=False` | The instance can narrow the class declaration. |
| A row with temperature above 0 and `top_k` unset or above `max_device_top_k` | Applies only with a declared bound. A model with `supports_device_full_vocab_sampling` can keep [qualifying batches](CONFIGURATION.md#default-top-k-for-device-sampling) on device. |
| Active penalties with `supports_device_penalties=False` | Check server defaults when the request omits a penalty. |
| A seeded row with `seeded_sampling_policy: host` | The host owns the request's random stream. |
| Active `min_p`, `logit_bias`, `bad_words`, `allowed_token_ids`, `min_tokens`, `logprob_token_ids` or custom logits processors | Host-only sampling options. |
| Any row requests logprobs while the step has grammar, including `logprobs=0` | Includes plain rows in a mixed batch. |
| vLLM reports pending structured tokens but the runner sees no scheduled structured request | A [streaming continuation](../src/vllm_tt_plugin/structured_output.py) can retain a grammar only vLLM tracks. |

The plugin does not log which condition moved a step to host.

Only scheduled structured requests trigger ordinary decode deferral.
[Speculative verification](#speculative-decoding-and-other-modes) has separate rules.

### Sync and async scheduling

- Both modes sample each step before submitting the next.
- Async scheduling requires [`supports_async_decode`](DECODE_RELOAD_CONTRACT.md#additional-requirements-for-supports_async_decode).
- Token readback can overlap the [next steady decode](SCHEDULING.md#when-steady-async-decode-is-allowed).
- Order reads before buffer reuse. Preserve handles through completion.

### Speculative decoding and other modes

| Mode | Behavior |
| --- | --- |
| Speculative `logits` verify | Host grammar. |
| Masked speculative `argmax_ids` verify | Uses [`supports_spec_device_mask`](SPEC_DECODE_CONTRACT.md#4j-token-masked-verifies-supports_spec_device_mask). |
| Speculative launch without a `logits` accept mode | Rejects structured requests at admission, unless the plan keeps `supports_narrow_decode`. Then a step without a masked verify is an ordinary decode and follows this page. |
| Lane mode (`folds_dp_into_lanes`) | All lanes share one [sampling decision](#per-step-routing). |
| Multi-process data parallelism | Each rank decides on its own. |
| Row-sharded `TTSampling` (`sampling_dp > 1`) | The shared sampler cannot apply grammar masks in this layout. The `ttt_compat` adapter reports `device_grammar_enabled=False`. |

The plugin's tests do not cover narrow decode together with
`supports_device_grammar`.

## Adapter contract

### Why sampling is deferred

vLLM supplies the grammar mask at sample time, after `execute_model()` has
called the adapter. Token selection must wait for the second call.

```mermaid
sequenceDiagram
    participant vLLM
    participant Plugin as TT model runner
    participant Model as Model adapter
    vLLM->>Plugin: execute_model()
    Plugin->>Model: decode_forward(..., defer_device_sampling=True)
    Model-->>Plugin: pending payload (device logits or held inputs)
    vLLM->>vLLM: fill packed mask from each grammar's state
    vLLM->>Plugin: sample_tokens(grammar_output)
    Plugin->>Plugin: reorder mask rows into TT row order
    Plugin->>Model: sample_deferred_decode(payload, sampling_params=..., grammar_bitmask=...)
    Model-->>Plugin: sampled tokens
    Plugin->>Plugin: use ordinary decode readback
```

### Capability declaration

- Inherit `ModelCapabilitiesMixin` directly or through an existing tt-metal generator.
- The mixin supplies no defaults. Missing keys use [plugin defaults](MODEL_CAPABILITIES.md#sampling-and-async-capabilities).
- Subclasses inherit the parent's entire `model_capabilities` dictionary.
- Assigning a new dictionary replaces it. Copy before overriding.

```python
class MyModelForCausalLM(ModelCapabilitiesMixin, ...):
    model_capabilities = {
        "supports_sample_on_device": True,
        "supports_device_grammar": True,
        "max_device_top_k": 32,  # exact stochastic top-k bound of the device sampler
    }
```

### Methods the plugin calls

| Plugin call or attribute | Adapter behavior |
| --- | --- |
| `enable_device_grammar()` | Optional. If KV allocation constructs the sampler, record activation [at load](#load-time-checks) and enable the sampler when constructed. |
| `device_grammar_enabled` | Report `True` only when every replica can apply a mask. Leave incompatible layouts disabled. |
| `warmup_model_decode(..., can_sample_device_grammar=True)` | When warmup runs, prepare [masked sampling](#traces-and-warmup) for each supported configuration except logprobs. |
| `decode_forward(..., defer_device_sampling=True)` | Required. Return a [pending step](#deferred-decode) without sampling. |
| `sample_deferred_decode(payload, sampling_params=..., grammar_bitmask=...)` | Required. [Sample the pending step](#deferred-sample) once. |
| `read_decode_output(output, async_read=True)` | For async readback, return host output handles and read events. Without this hook, sampling must already return host tensors. |
| `process_decode_output_host(output, is_tokens=True)` | Convert device output or completed read handles to host token IDs. [Ordinary readback](MODEL_EXECUTION.md#decode-readback-and-output-conversion) skips conversion for host tensors. |

#### Deferred decode

`decode_forward` receives the [usual arguments](MODEL_EXECUTION.md#decode)
with `defer_device_sampling=True`, `read_from_device=False` and no
`sampling_params`. Check the deferral flag before treating absent parameters
as a request for host sampling. Honor the [version 1 reload commands](DECODE_RELOAD_CONTRACT.md#commands)
or legacy `reset_batch`.

| Sampling design | `decode_forward` | `sample_deferred_decode` |
| --- | --- | --- |
| Separate sampler, as in [Qwen3.8](https://github.com/tenstorrent/tt-metal/blob/main/models/demos/qwen38_27b_qb2/tt/generator_vllm.py) | Run the forward in the device-sampling layout and retain device logits. | Sample those logits without repeating the forward. |
| Fused selection, as in [GLM-5.3 Flash](https://github.com/tenstorrent/tt-metal/blob/main/models/demos/glm53_flash/tt/generator_vllm_stack.py) | Hold the inputs and commands if the forward cannot pause before selection. | Run the held step once with the mask inside the sampling head. |

1. **Leave the sampler untouched** until sampling.
   - Preserve seeds, penalty history and pending sampler remaps.
   - Remap model state before the forward reads it.
2. **Return a unique payload** even when reusing device storage.
   - Preserve the batch layout, `slot_remap`, reload commands and trace flags.
   - Snapshot mutable positions, `prompt_tokens` and `output_tokens` as needed.
3. **Allow one pending step.** Reject another decode before sampling.
   - Reject prefill before it can overwrite pending state.
   - Payload identity alone cannot protect reused buffers.

For version 1, `reset_sampling_state` requires `reload_inputs=True`. With
`reload_inputs=False`, [host positions can be stale](DECODE_RELOAD_CONTRACT.md#host-input-authority).
Keep the device counters instead of rebuilding them from `start_pos`.

#### Deferred sample

1. **Only deferred sampling may consume a pending payload.**
   - Reject deferred payloads on every immediate sampling path.
   - Reject missing, stale or consumed payloads without disturbing pending work.
   - Mark the accepted payload consumed before validation.
2. **Validate before changing sampler state.** Require sampling parameters.
   - Check the [mask](#grammar-mask) and layout on every replica.
   - Reject logprobs even when the mask is absent.
3. **Apply the captured commands.** As in immediate sampling, apply
   `slot_remap` once to preserved sampler state before reading it. Skip
   the gather for state already rebuilt in destination order.
   `sampling_params` and `grammar_bitmask` are the only new inputs.
4. **Sample once per active row** and return the usual
   `decode_forward(..., sampling_params=..., read_from_device=False)` output
   in replica order.
5. **Feed the sampled tokens back.** With `reload_inputs=False`, the next
   decode must consume them from the [persistent token buffer](DECODE_RELOAD_CONTRACT.md#additional-requirements-for-supports_async_decode).
6. **Stop after a failed sample.** After accepting the payload, any failure,
   including mask validation, must block further decoding and sampling until
   restart. The runner stops on any exception from `sample_deferred_decode`,
   including a stale payload error. It never retries on host.

### Grammar mask

| Property | Requirement |
| --- | --- |
| Type | `torch.int32` on host, rank 2. |
| Shape | `[rows, ceil(vocab_size / 32)]`, where `vocab_size` is vLLM's `model_config.get_vocab_size()`. It must equal the sampler's vocabulary size. |
| Bits | Word `w`, bit `j` (LSB first) allows token `32 * w + j`. This is vLLM's and xgrammar's packing. Bits at or above `vocab_size` are ignored. |
| Rows | The [plugin](../src/vllm_tt_plugin/structured_output.py) already puts masks in the order of `sampling_params` and post-remap device rows. Never remap them again. Unrestricted rows contain `-1` in every word. |
| Row count | One sampler: at most `max_batch_size` rows; the adapter pads the rest as all-allowed. Several replicas in one adapter (`data_parallel > 1`): the sum of the replicas' `max_batch_size`, split in replica order. |
| Empty rows | Reject any row allowing no real token, including a row with only padding bits set. |
| Lifetime | Each call replaces the whole mask. Nothing carries over between steps. |
| Absent mask | An async request finishing in flight gets an unrestricted row and vLLM drops its token. If all structured requests finish, `grammar_bitmask=None` selects plain sampling. A missing required mask stops the runner. |

Apply the mask after penalties and before temperature, top-k, top-p and
argmax, including candidate selection on each shard. Disallowed logits
become `-inf`. Padded vocabulary entries beyond
`vocab_size` must stay excluded.

### Traces and warmup

- Allocate persistent mask buffers before **any** capture, including prefill.
  - Replay can overwrite late allocations.
- [Warm up](MODEL_LIFECYCLE.md#warmup-and-trace-capture) every traced variant before capture.
  - Missing compilation can cause `TT_FATAL: !is_capturing_trace`.
  - With `trace_mode=none`, warmup is optional.
- Check `trace_region_size` with all batch buckets captured.
- Release and recapture masked traces alongside ordinary traces.

| Sampling path | What to prepare |
| --- | --- |
| Separate sampling traces | Reuse the forward trace. Distinguish masked and plain sampling for each reachable bucket. The shared sampler keys traces by grammar, penalties, logprobs and forced argmax. |
| Fused sampling | Refresh constraints on each replay, including unrestricted rows. |
| Eager or wrapped sampling | Pass the current mask through to token selection, even with a traced forward. See [Gemma4](https://github.com/tenstorrent/tt-metal/blob/main/models/demos/gemma4/tt/generator.py). |

### Reusing the ttt_compat implementation

- Check inherited methods and overrides, as in [Qwen3.6](https://github.com/tenstorrent/tt-metal/blob/main/models/demos/blackhole/qwen36/tt/qwen36_vllm.py).
- Verify each replica exposes `model.sampling` as a `SamplingGenerator`.
- Check the [shared sampler's layout requirements](#using-ttsampling-directly).
- Test the selected adapter before [declaring support](#capability-declaration).

| Piece | Location in tt-metal |
| --- | --- |
| Activation, pending payload, deferred sampling and failure handling | `models/ttt_compat/tt/generator.py` |
| Mask validation and trace selection during warmup and sampling | `models/common/sampling/generator.py` |
| Mask padding, persistent buffers and on-device unpacking | `models/common/sampling/tt_sampling.py` |
| Grammar-on warmup sweep | `models/common/warmup/warmup_utils.py` |
| Capability description | `models/common/model_capabilities.py` |

### Using TTSampling directly

- The adapter owns the payload. `TTSampling` owns the mask.
- Check [row sharding](#speculative-decoding-and-other-modes) before activation.
- Each padded vocabulary shard must contain whole 32-token words.
- [Granite 4.2 PR #71094](https://github.com/tenstorrent/tt-metal/pull/71094/files) demonstrates activation before sampler construction.

| Phase | Adapter action |
| --- | --- |
| Activation | Verify that every replica supports the layout, then allocate its persistent mask buffers before capture. |
| Warmup | Compile masked sampling before capturing each masked variant. |
| Mask present | Validate and upload the current mask before changing seeds or penalty history. Run masked sampling or replay its trace. |
| Mask absent | Use plain sampling or replay its trace. Ignore any mask left in the buffer. |

## Validate and benchmark

Host tests run locally. Device tests and the benchmark run in tt-metal's
vLLM Model Tests workflow (`.github/workflows/vllm-model-tests.yaml`), so no
local Tenstorrent hardware is needed.

### Host tests

- Exercise the adapter in the model's Python environment.
- Fake device work and inspect sampler inputs and feedback.

**First test** — Reuse one bucket for three deferred steps.

- Use two greedy rows and a 35-token vocabulary.
- Give token 5 the highest logit in both rows.
- Token 33 occupies bit 1 of [word 1](#grammar-mask).

| Step | Packed mask in decode row order | Expected token IDs |
| --- | --- | --- |
| Allow only token 33 in row 0 | `[[0, 2], [-1, -1]]` | `[33, 5]` |
| Move the constraint to row 1 | `[[-1, -1], [0, 2]]` | `[5, 33]` |
| Sample without a mask | `None` | `[5, 5]` |

- Assert zero draws before the deferred sample.
- Check one draw per active row and matching feedback.

**Remaining cases** — Write each test first.

| Exercise | Expected result |
| --- | --- |
| Enable grammar on one subclass. Inspect its parent and siblings. | The subclass retains device sampling and its top-k bound. Other declarations stay unchanged. |
| Check declaration and runtime flag separately, including late construction. | Incompatible layouts keep host grammar. |
| Change caller inputs. Try another decode or a conflicting prefill. | Pending inputs survive. Conflicting calls raise before overwriting state. |
| Consume A, defer B on the same storage, retry A. | Reject A. B remains usable once. |
| Swap slots, reset state and continue with stale host positions where supported. | Seeds and histories follow requests once. Inactive counters stay unchanged. |
| Try invalid masks, logprobs and sampling failures separately. | Validate every replica before mutation. Failures after acceptance block later decoding and sampling. |
| Alternate masked and plain sampling, including immediate calls where supported. | Wrappers forward current masks. Plain steps ignore stale masks. Readback never resamples. |

- Examples — [Gemma4 feedback](https://github.com/tenstorrent/tt-metal/blob/main/models/demos/gemma4/tests/unit/test_device_grammar_host.py), [Qwen3.8 replay](https://github.com/tenstorrent/tt-metal/blob/main/models/demos/qwen38_27b_qb2/tests/unit/test_device_grammar.py), [GLM slot moves](https://github.com/tenstorrent/tt-metal/blob/main/models/demos/glm53_flash/tests/test_stack_adapter_host.py).

The plugin supplies per-row `enable_log_probs` flags for device sampling.
If the adapter also accepts tt-metal's `SamplingParams`, test scalar `False`
and `True` too. Only `True` requests logprobs.

If you change shared tt-metal code, also run
`models/common/tests/test_sampling.py`, `test_tt_sampling.py` and
`test_decode_update_contract.py`.

### Device tests and benchmark

Reuse or add an entry for the model in tt-metal
`tests/pipeline_reorg/vllm_model_tests.yaml`. If the model is missing from the
`model` choices in `vllm-model-tests.yaml`, add it there too.

| Key | Value |
| --- | --- |
| `model`, `skus` | The model and its hardware. |
| `tt-config` | Keep `sample_on_device_mode` enabled in both runs so plain requests can sample on device. |
| `additional-server-args` | Set `--max_num_seqs` to the model's capacity. Use underscores because [the launcher](../examples/server_example_tt.py) otherwise supplies 32. Verify the server log. |
| `extra-env` | The model's environment variables and `VLLM_LOGGING_LEVEL=DEBUG`. |
| `structured-output` | `true` |
| `sampling-tests` | `true` |
| `sampling-test-filter` | `structured_output` |
| `server-default-top-k` | Follow the [default top-k guidance](CONFIGURATION.md#default-top-k-for-device-sampling). Leave qualifying exact full-vocabulary sampling unchanged. |

| Workflow step | Default workload |
| --- | --- |
| `vllm bench serve` | 32 random prompts, 100 input and 100 output tokens each. |
| `benchmark_serving_structured_output.py` | 32 `json-unique` prompts, up to 1024 output tokens each. |
| [Mixed requests and slot reuse](../tests/tt/test_structured_output_dp1.py) | The workflow omits `--tt-max-num-seqs`, so tests assume 32 slots. Check coverage against the server's resolved capacity. |

- [Compare the results](#compare-host-and-device-grammar) for both configurations.
- For sampler changes, verify real token IDs on hardware.
  - Include high IDs across vocabulary shards and stochastic sampling.
  - Every draw must be allowed. See [Qwen3.8's device test](https://github.com/tenstorrent/tt-metal/blob/main/models/demos/qwen38_27b_qb2/tests/test_grammar_sampling.py).

### Compare host and device grammar

- Measure host grammar first.
- Run at least twice per configuration when comparing performance.

| Configuration | Code checked out by the CI job |
| --- | --- |
| Host grammar | The model without the device-grammar change ([quick guide](#quick-guide) step 0). |
| Device grammar | The same job with the implementation and `supports_device_grammar=True`. |

- A temporary CI branch can carry validation-only settings.
- Verify each job's checked-out commits against the same tt-metal base.

```bash
gh workflow run vllm-model-tests.yaml --repo tenstorrent/tt-metal \
  --ref BRANCH -f model=MODEL -f sku="SKU" -f vllm-tt-plugin-ref=PLUGIN_SHA
```

- Pin the plugin SHA, model revision and serving settings.
- Check `generation_config.json` and effective server defaults.
  - The structured benchmark sends `temperature=0.0` and `repetition_penalty=1.0`.
  - Greedy sampling clears `min_p`.
  - Check `presence_penalty` and `frequency_penalty` against [per-step routing](#per-step-routing).
- Report individual runs, averages and actual output token counts.

| Metric | Source | Expected |
| --- | --- | --- |
| Mixed requests and slot reuse | Sampling test results | Both tests pass in every run. |
| `correct_rate(%)` | Structured-output result | 100 in every run. |
| Median inter-token latency (ITL), mean TPOT, output throughput | Structured-output result | Compare typical token spacing with overall performance. Long pauses can limit throughput even when median ITL falls. |
| Mean TTFT | Structured-output result | Report separately. Faster decode may leave first-token latency unchanged or increase it. |
| Timed device-grammar steps | Count `TT device grammar sampling active` lines in the server log during the structured benchmark. Use completion timestamps to exclude warmup and sampling tests. The final `count=` is cumulative. | 0 for host grammar, more than 0 for device grammar. |
| Mean TTFT, mean TPOT and throughput | Plain benchmark result | All requests complete. Performance stays within run-to-run variation. |

- If plain performance regresses, repeat on the feature code.
  - Change only `supports_device_grammar=False` for the host runs.
- Inspect incorrect outputs for truncation at the output limit.
- Example reports — [Granite](https://github.com/tenstorrent/tt-metal/pull/71094) and [Gemma4](https://github.com/tenstorrent/tt-metal/pull/68349).
