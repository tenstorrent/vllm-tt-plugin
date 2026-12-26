# Model capabilities

The TT plugin selects scheduling, sampling, device setup, and speculative
decoding behavior from the model class that tt-metal provides. Model authors
declare supported behavior in the class-level `model_capabilities` dictionary.
`TTPlatform.check_and_update_config` validates launch requests against
`model_capabilities`, and runtime consumers select the supported execution
path. This reference describes every `model_capabilities` key the plugin reads
and the separate `SpecPlan` that a speculative model returns.

Capability declarations describe an interface promise. A declaration does not
establish numerical correctness, device execution, or performance for every
model, mesh, prompt length, and batch size. Use the selected tt-metal model
class and the corresponding model guide to determine model-specific support.
See [README.md](../README.md) for launch instructions and
[SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md) for speculative execution,
request restrictions, and lifecycle requirements.
Start with the [model-plugin interface](MODEL_INTERFACE.md) for construction,
KV allocation, forward calls, and model lifecycle.

## Ownership and resolution

`model_capabilities` belongs to the model class, not to
`--additional-config`. Operators request behavior through vLLM arguments and
`--additional-config '{"tt": ...}'`; operators cannot enable unsupported model
behavior by supplying internal `_tt_*` values.

1. `TTPlatform.check_and_update_config` obtains the selected model class and
   reads `model_capabilities` before model construction.
2. `TTPlatform.check_and_update_config` updates scheduler and cache settings,
   validates incompatible combinations, and stores resolved TT values on
   `VllmConfig.additional_config` through `store_tt_*` and
   `validate_and_store_tt_*` helpers.
3. `TTWorker.init_device` repeats `TTPlatform.check_and_update_config` in each
   worker process and reads `model_capabilities["fabric_config"]` before
   `open_mesh_device` opens the device mesh.
4. `TTModelRunner` and `TTAsyncDecodeController` also read runtime declarations for
   sampling, hidden-state handoff, and resident decode. Model authors must
   keep class and instance declarations consistent.

The plugin uses defaults when a declaration is absent. Most Boolean
declarations use truth-value checks, not a common strict schema. Model authors
must supply actual Boolean values and correctly typed numeric values. Unknown
dictionary keys have no effect unless a plugin consumer reads them.

Sources: [platform.py](../src/vllm_tt_plugin/platform.py),
[config.py](../src/vllm_tt_plugin/config.py),
[worker.py](../src/vllm_tt_plugin/worker.py),
[model_runner.py](../src/vllm_tt_plugin/model_runner.py), and
[async_decode.py](../src/vllm_tt_plugin/async_decode.py).

## Scheduling and output capabilities

| `model_capabilities` key | Default when absent | Meaning and current validation |
|---|---|---|
| `supports_chunked_prefill` | `False` | Permits scheduler-driven chunked prefill when `scheduler_config.enable_chunked_prefill` is also true. The platform disables chunked prefill for `output_tokens_per_step > 1` regardless of this declaration. When chunked prefill remains enabled, the platform sets `disable_chunked_mm_input=True`. |
| `supports_prefix_caching` | `False` | Permits vLLM automatic prefix caching. The platform disables requested prefix caching when this declaration is false. The platform rejects `supports_prefix_caching=True` together with `output_tokens_per_step > 1`. |
| `prefix_cache_recurrent_state_in_model` | `False` | Declares that a hybrid model snapshots and restores its own recurrent state on a prefix-cache hit and exposes only attention KV to vLLM. With prefix caching enabled, the platform sets `mamba_cache_mode` to `none` (plain attention prefix caching instead of core's `align` mode) and wraps `KVCacheManager.get_computed_blocks` so a hit is clipped to `vllm_tt_plugin.prefix_hit_clip(token_ids, n)` when the model registers that function. The platform rejects a non-boolean value. Absent or false, or with prefix caching off, nothing changes. |
| `output_tokens_per_step` | `1` | Declares the committed output width. The platform requires an integer at least 1 and rejects Boolean values. A value above 1 selects block-output execution. Contract-based speculation instead uses `output_tokens_per_step=1` and an admitted `SpecPlan`. |
| `tt_adaptive_block_output` | `False` | Allows an eligible solo decode to commit a block and requires batched decode to use the ordinary one-token path. The platform rejects this declaration unless `output_tokens_per_step > 1`. Adaptive block output relaxes the plain block-output concurrency, data-parallel, executor, async-scheduling, and device-sampling restrictions described below. |
| `tt_adaptive_block_max_prompt_tokens` | `0` | Limits prompts eligible for an adaptive block session. `0` means no declared limit. Requests with longer prompts use one-token decoding throughout their lifetime. The platform converts the value with `int`, rejects negative values, and rejects a nonzero value without `tt_adaptive_block_output`. The model must apply the same prompt-length limit as the scheduler. |
| `tt_block_kv_extent_tokens` | `0` | Declares the total KV positions one block-output decode may touch, including verification and carried tokens beyond the committed output. `0` means undeclared. The platform converts the value with `int`, rejects negative values, and requires a nonzero value to cover at least `output_tokens_per_step`. `TTScheduler` reserves the maximum of existing lookahead, twice `output_tokens_per_step`, and `tt_block_kv_extent_tokens`. This declaration does not describe generic speculative proposal writes. |
| `folds_dp_into_lanes` | `False` | Declares that `--data_parallel_size N` runs as `N` in-process TT lanes on one device mesh instead of multi-process DP (the Galaxy generators and GPT-OSS fold without declaring it). A Boolean, or a zero-argument callable that `TTPlatform.check_and_update_config` evaluates for env-gated rails; a callable that raises fails the launch rather than falling back to standard DP. |
| `preserve_prefill_state_slots` | `False` | Keeps a continuing chunked prefill in the device-state slot it already owns, reserving every live owner before new requests are placed (see [request state](MODEL_LIFECYCLE.md#request-state)). The platform and runner reject a non-boolean value. Absent or false keeps the existing slot choice. |

Plain block-output execution requires `max_num_seqs=1`, data-parallel size 1,
`distributed_executor_backend` unset or `uni`, synchronous scheduling, and
`sample_on_device_mode="all"`. Adaptive block-output execution permits multiple
requests, data parallelism, the `mp` executor, async scheduling when the model
declares `supports_async_decode`, and `sample_on_device_mode="decode_only"`.

Both block-output variants reject `speculative_config`, prefix caching,
`max_device_top_k`, explicit `diffusion_config`, custom `logits_processors`,
and the Rust frontend. Both variants require callable `release_request` and
`release_persistent_capture` hooks. Adaptive block-output execution additionally
requires `note_state_slots_moved` when `max_num_seqs > 1`.

Sources: [platform.py](../src/vllm_tt_plugin/platform.py),
[scheduler.py](../src/vllm_tt_plugin/scheduler.py), and
[SCHEDULING.md](SCHEDULING.md).

## Sampling and async capabilities

| `model_capabilities` key | Default when absent | Meaning and current validation |
|---|---|---|
| `supports_sample_on_device` | `False` | Permits the requested `sample_on_device_mode`. The platform rejects any non-`None` sampling mode when this declaration is false. Runtime sampling requirements can still select host sampling. |
| `supports_prefill_sampling_mask` | `False` | Declares that `prefill_forward` accepts the row-aligned `prefill_sampling_mask` boolean list described in [model execution](MODEL_EXECUTION.md#prefill). `True` rows may emit a token; `False` rows update state only, without changing device token/RNG state or reading logits. The plugin forwards the mask on device and host routes and no longer forces an otherwise eligible batch to host sampling just because it contains intermediate rows. Host-only request features retain their existing routing. Non-boolean declarations are rejected at platform setup and runtime. Absent or false preserves the existing calls and routing. |
| `supports_original_prompt_lens` | `False` | Opts into `prefill_forward(original_prompt_lens=...)`: a CPU list of original prompt token counts, captured in submitted row order for every prefill, including chunked and resumed prefill. The platform and runner reject non-boolean declarations. An intermediate chunk may end before its original prompt length. Models use this boundary to distinguish prompt from replayed generated tokens. Absent or false keeps the existing prefill call. See [prefill](MODEL_EXECUTION.md#prefill). |
| `max_device_top_k` | `None` | Bounds stochastic device sampling. `TTModelRunner.check_perform_device_sampling` selects host sampling when any selected sampling row has nonzero temperature and `top_k < 1` or `top_k > max_device_top_k`. Greedy rows do not trigger this restriction. The platform rejects any non-`None` value on a block-output model. The plugin does not otherwise validate the numeric type or range of `max_device_top_k`; model authors must supply the actual supported bound. |
| `device_sampler_full_vocab` | `False` | Opt-in. Declares that the device sampler draws exactly from the full-vocabulary distribution (temperature, greedy, supported penalties) and implements no top-k/top-p truncation. `TTModelRunner.check_perform_device_sampling` then keeps rows with unset top_k (`< 1` or `>= vocab_size`) and `top_p == 1` on the device and selects host sampling for any stochastic row with a bounding top_k or `top_p < 1`. A row with active min_p samples on the host unless `device_decode_min_p` is also declared (decode). Leave `max_device_top_k` undeclared with this capability. |
| `device_decode_min_p` | `False` | Opt-in, only with `device_sampler_full_vocab`. A decode with active min_p alone stays on device (including the async overlap path); the adapter must implement the per-row thresholds in `sampling_params.min_p`. Without it a decode with active min_p samples on the host, as at the pin. |
| `supports_logprob_token_ids` | `False` | Supports explicit output-token scores on the front-packed, single-rank host path. Requires raw-logprob sampling, a full vocabulary of logits, one token per request and no speculation. An explicit list forces host score gathering even when top-k scores are available on device. |
| `device_seeded_companions` | `False` | Accepts an optional `seeded_plan` on host-routed prefill and decode. For the listed stochastic rows, use the supplied device policy and absolute positions. Return the usual full raw logits for the entire batch and fill the plan's CPU int64 token vector by completion of host readback. The ordinary host sampler applies processors and gathers raw scores in original row order, using the supplied IDs for those rows. Requires masked full-vocabulary prefill and decode, DP1, one token per request, automatic seeding and no device penalties. |
| `host_resume_sampling_history` | `False` | Keeps generated token history separate from the original prompt for host sampling on resumed prefill. Frequency and presence penalties and bad-word filters see committed outputs. Repetition penalties use both prompt and output. Applies to single-process, non-DP host sampling. |
| `supports_device_penalties` | `True` | Permits device sampling with active penalties. When this declaration is false and `InputBatch.no_penalties` is false, `TTModelRunner.check_perform_device_sampling` selects host sampling. The default preserves the existing behavior of model implementations that predate this declaration. |
| `supports_device_grammar` | `False` | Declares that decode sampling accepts vLLM's packed grammar bitmask after forward. The platform rejects a non-boolean value, a `True` value without `supports_sample_on_device`, and a `True` value on a block-output model. `TTModelRunner` keeps host grammar sampling without a `sample_on_device_mode`, when tracing without model warmup, or when the loaded model has no compatible sampler. Structured prefill remains host-sampled. The [device grammar contract](DEVICE_GRAMMAR_CONTRACT.md) lists what the model must implement. |
| `supports_async_decode` | `False` | Declares split decode submission/readback and the resident-input behavior specified by `DECODE_RELOAD_CONTRACT.md`. The platform warns and disables requested async scheduling when this declaration is false. `TTAsyncDecodeController.plan_decode_reload` also reads this declaration when deciding whether ordinary device-sampled traced decode may reuse resident inputs. |
| `spec_ids_are_sampled` | `False` | Declares that an `argmax_ids` verify of a device-sampled step returns the device sampler's draws (one per candidate column for a drafted row, the plain decode's draw for an undrafted one), so `TTModelRunner._request_is_argmax_certifiable` certifies sampled requests on such steps and the proposer offers them drafts (a penalised request stays uncertifiable: the draws carry no penalty history). On a model that also serves `logits`, the device draws take precedence over the host `logits` walk on a device-sampled step. Validated at config time as a boolean; `True` requires `supports_sample_on_device`. See [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md) sections 1 and 4d. |
| `spec_serves_logit_bias_min_p` | `False` | Admits requests carrying `logit_bias` or a nonzero `min_p` on a speculating launch, which vLLM and the plugin otherwise refuse. Such a request is offered no drafts, and every step it is part of runs as the ordinary decode with vLLM's logits processors, so the adapter's ordinary decode must be able to follow a verify (as `supports_narrow_decode` already promises) and return full logits. Takes effect only where the resolved `SpecPlan` keeps `supports_narrow_decode`; otherwise the requests stay refused. No effect without `speculative_config`. The platform rejects a non-boolean value. See [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md) section 4d. |
| `spec_last_positions` | `False` | Passes `propose_draft_tokens` the keyword `last_positions`, the position of the last token each row's request may generate ([SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md)). |
| `supports_async_spec_decode` | `False` | Declares that `read_decode_output` can read a wide speculative verify and preserve the verify hidden handle until proposal. If async scheduling remains enabled with `speculative_config`, the platform rejects a model without this declaration. `supports_async_decode=True` alone does not satisfy this requirement. |
| `supports_compact_host_logits` | `False` | Permits `process_decode_output_host(..., sample_rows=...)` to return only selected lane-DP host-sampling rows in the supplied order. Active or custom logits processors can require full-slot output instead. |
| `supports_selective_host_readback` | `False` | Permits `read_decode_output(..., async_read=True, sample_rows=...)` to read only selected lane-DP host-sampling rows. The adapter must also declare `supports_compact_host_logits` and retain an output handle for host processing. |

The [selective-read contract](DECODE_RELOAD_CONTRACT.md#host-sampling-output-and-selective-reads)
defines buffer ownership, row ordering, and output shapes for both host-output
capabilities. Neither host-output capability changes decode input reloads.

The async capability combination has a specific order: the platform first
disables async scheduling for a model without `supports_async_decode`; the
platform then checks `supports_async_spec_decode` only if speculative decoding
and async scheduling are both enabled. Neither declaration forces async
scheduling to remain enabled when an upstream executor or launch restriction
requires synchronous execution.

Device sampling also falls back to the host for supported host-only sampling
controls, structured output without an eligible `supports_device_grammar`
decode, and unsupported logprob requests. These runtime
restrictions remain in force when `supports_sample_on_device=True`. Generic
speculative request restrictions remain separate from ordinary sampling: a
model whose `spec_plan` offers only `argmax_ids` speculates for greedy
requests only and refuses logprobs, structured output and token filters on a
speculating launch, while a model that also offers `logits` speculates for
sampled requests and applies all of those on the host. See
[SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md).

`spec_ids_are_sampled` is the one exception to the greedy-only rule, and it
holds only while the step actually samples on the device: a request whose
only non-greedy control is its temperature is then drafted and its
`argmax_ids` verify is answered with the device sampler's draws (exact
rejection sampling). A penalty keeps a request plain, the token controls
above stay refused, a host-sampled step withholds the drafts and drops a
retained proposal, and on a model that also serves `logits` the device draws
take precedence on such a step. Per-request admission on a launch without
narrow decode is unchanged by the capability. The rules are gathered in
[SPEC_DECODE_CONTRACT.md, section 4i](SPEC_DECODE_CONTRACT.md#4i-sampled-ids-spec_ids_are_sampled).

Sources: [platform.py](../src/vllm_tt_plugin/platform.py),
[model_runner.py](../src/vllm_tt_plugin/model_runner.py),
[async_decode.py](../src/vllm_tt_plugin/async_decode.py), and
[DECODE_RELOAD_CONTRACT.md](DECODE_RELOAD_CONTRACT.md).

## Device setup capability

| `model_capabilities` key | Default when absent | Meaning and current validation |
|---|---|---|
| `fabric_config` | `None` | Supplies a dictionary of keyword arguments to `ttnn.set_fabric_config`, using TTNN enum and configuration objects. `set_fabric` merges hardware defaults, then model defaults, then explicit `tt.fabric_config` and `tt.fabric_reliability_mode` launch overrides. `set_fabric` does nothing for a single-device mesh. The plugin forwards the merged dictionary to TTNN; the model declaration is not the string accepted by the operator's `tt.fabric_config` setting. |

Sources: [worker.py](../src/vllm_tt_plugin/worker.py) and the
[README fabric configuration example](../README.md#model-fabric-configuration).

## Pipeline-stage capability

| `model_capabilities` key | Default when absent | Meaning and current validation |
|---|---|---|
| `supports_stage_inputs` | `False` | Declares that `prefill_forward` accepts `stage_inputs`: one entry per prefill row, holding that request's stage payload or `None`. The payload is vLLM-Omni's `additional_information` as it stood when the request arrived, decoded to a plain dict, engine bookkeeping entries included. vLLM-Omni's other channels, `model_intermediate_buffer` and mid-request `additional_information` updates on cached requests, are not delivered. The platform rejects a non-boolean value, and rejects `True` in lane mode, whose prefill does not carry the payload. Without the declaration the payload is not kept: vLLM-Omni puts one on every request. See [stage inputs](MODEL_LIFECYCLE.md#stage-inputs) for what the model must own. |
| `supports_stage_outputs` | `False` | Declares `pop_stage_outputs()`, which the runner calls right after every `decode_forward`. See [stage outputs](MODEL_EXECUTION.md#stage-outputs). The platform rejects a non-boolean value, and rejects `True` with lane mode, `output_tokens_per_step > 1`, speculative decoding, or `supports_async_decode` (an overlapped decode builds from host positions one step behind, which would mistag stage frames). A stage model's request cannot be preempted and resumed, so the scheduler refuses to start unless the KV pool holds `max_num_seqs` requests at their peak (`max_model_len` in a full-attention group, the window plus in-flight tokens in a sliding-window group), and the runner raises if a preemption happens anyway. Forced prefix-cache resets are refused, or abort the request first, as for block-output models. |

Sources: [config.py](../src/vllm_tt_plugin/config.py),
[input_batch.py](../src/vllm_tt_plugin/input_batch.py),
[stage_outputs.py](../src/vllm_tt_plugin/stage_outputs.py),
[async_decode.py](../src/vllm_tt_plugin/async_decode.py), and
[model_runner.py](../src/vllm_tt_plugin/model_runner.py).

## Speculative capabilities and admission

| `model_capabilities` key | Default when absent | Meaning and current validation |
|---|---|---|
| `supports_spec_decode` | `False` | Allows speculative admission to continue. With `speculative_config`, the platform requires this declaration and a callable model-class `spec_plan`. The declaration does not enable speculation by itself. |
| `spec_requirements` | Empty tuple | Lists supported contract features: `device_propose`, `hidden_feed`, `drafter_scores`, and `paged_drafter_cache`. The plugin translates a vLLM method into required features and rejects missing features. `normalize_declared_values` rejects a single string, unknown values, and duplicate values. |
| `spec_hidden_handoff` | Empty tuple | Lists `on_device`, `roundtrip`, or both. `resolve_speculative_plan` validates a nonempty declaration whenever the requested method requires `hidden_feed` or the model declares `hidden_feed`. `normalize_declared_values` applies the same name and duplicate checks. Without a hidden feed, speculative admission does not validate this declaration. |

`resolve_speculative_plan` returns `None` without reading speculative
declarations when the launch has no `speculative_config`.

| Requested vLLM method | Required `spec_requirements` values | Current plugin execution support |
|---|---|---|
| `ngram` | None | Host n-gram proposal and greedy verification, subject to the model's `spec_plan`. |
| `custom_class` | `device_propose` | Model-owned `propose_draft_tokens`. The `model` setting must be exactly `vllm_tt_plugin.model_owned_drafter`; this value is a dispatch marker, not a class the plugin imports. A model that consumes target hidden state must also declare `hidden_feed` and `spec_hidden_handoff`. |
| `suffix` | None | Recognized, but rejected because the runner has no suffix proposer. |
| `draft_model` | `device_propose`, `paged_drafter_cache` | Rejected because the plugin does not allocate a scheduler-owned drafter cache. |
| `medusa`, `mlp_speculator`, and vLLM `EagleModelTypes` values | `device_propose`, `hidden_feed` | Recognized, but rejected because the runner has no proposer for these method names. A model-owned implementation uses `custom_class` instead. |

`TTPlatform.check_and_update_config` rejects generic speculative decoding with
block-output execution. Single-process lane-DP is admitted, and its plan is
resolved against the folded `max_num_seqs`, the total across lanes, because
one device launch verifies every lane's rows together. Standard multi-process
DP resolves the plan in each engine, against that engine's own concurrency.
Admission is not device validation for a particular DP deployment.

`resolve_speculative_plan` reads `spec_requirements` and
`spec_hidden_handoff` at configuration time. If a model-owned drafter declares
`hidden_feed` and includes `roundtrip`, the resolved plan comes back without
`supports_narrow_decode`, so every decode supplies a verify hidden handle. This
applies even if the model also declares `on_device`. Every decode step of
that launch is a verify, so unless the model also serves `logits`,
per-request admission refuses a request with a non-zero temperature or a
penalty, whether or not the model declares `spec_ids_are_sampled` (that
capability lifts the temperature rule for draft publication on a
device-sampled step, not for admission).

Sources: [spec_admission.py](../src/vllm_tt_plugin/spec_admission.py),
[spec_decode.py](../src/vllm_tt_plugin/spec_decode.py), and
[model_runner.py](../src/vllm_tt_plugin/model_runner.py).

## `SpecPlan` fields and limits

The model class implements
`spec_plan(vllm_config, max_num_seqs, requested_k)` and returns a `SpecPlan` or
`SpecReject`. The platform passes the resolved engine-local concurrency as
`max_num_seqs`, which in lane mode is the folded total across lanes. `spec_plan` must not rely on resolved `get_tt_*` state because
speculative admission does not guarantee that state exists yet.

| `SpecPlan` field | Default | Meaning and current validation |
|---|---|---|
| `effective_k` | Required | Draft length, at least 1. Admission rejects `effective_k > requested_k`. The platform writes a reduced `effective_k` back to `speculative_config.num_speculative_tokens` so vLLM uses the admitted lookahead width. |
| `lanes_per_request` | Required | Model decode rows consumed by one speculative request, at least 1. This value does not mean lane-DP lanes. The plugin validates the lower bound but does not enforce a row budget. |
| `extra_bytes_per_seq` | Required | Nonnegative fixed device bytes per speculative request. The plugin does not reserve or enforce this byte budget. |
| `extra_bytes_per_token` | Required | Nonnegative device bytes per KV token beyond target KV storage. The plugin does not reserve or enforce this byte budget. |
| `accept_modes` | Required | Nonempty sequence using `logits`, `argmax_ids`, or `fused_sample`. `SpecPlan` normalizes the sequence to a tuple and rejects strings, unknown names, and duplicates. Admission requires `argmax_ids` or `logits` among the offered modes; `fused_sample` has no runner path. With both offered, the runner asks for `logits` on a step with at least one live row that `TTModelRunner._request_is_argmax_certifiable` rejects: a non-zero temperature, a penalty, logprobs (including `logprobs=0`), structured output, `allowed_token_ids`, `bad_words`, or a `min_tokens` the output has not reached yet. Otherwise it asks for `argmax_ids`. Without `logits`, `TTPlatform.validate_request` refuses logprobs, structured output, `allowed_token_ids`, `bad_words`, and `min_tokens` on a speculative launch. See section 4h of [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md). |
| `drafter_state` | Required | One of `internal`, `paged`, or `shared_with_target`. Admission rejects `paged` because the plugin has no scheduler-owned drafter-cache allocation. |
| `drafter_target_cache_requires` | `()` | Sequence using `named_layer_caches` and `absolute_positions`. `SpecPlan` rejects strings, unknown names, duplicates, and a nonempty sequence unless `drafter_state="shared_with_target"`. The plugin does not verify that the target cache satisfies these requirements. |
| `supports_narrow_decode` | `False` | Declares ordinary `[B, 1]` decode support alongside wide `[B, 1+K]` verification. The runner uses this permission for draftless steps when the drafter's hidden-state requirements allow narrow decode. This value is a `SpecPlan` field, not a `model_capabilities` key. |
| `k_by_rows` | `()` | Per-step draft cap by live rows, as `(max_rows, k)` pairs in strictly ascending `max_rows` order. A step with R live rows (in lane mode, the live rows of the whole lane batch) carries at most the `k` of the first pair whose `max_rows` is at least R; empty means `effective_k` at every batch size. `SpecPlan` rejects a malformed pair, a `k` outside `[1, effective_k]`, and a mapping whose largest `k` is not `effective_k`. Admission rejects a mapping whose last `max_rows` is below `max_num_seqs`. The verify block stays `1 + effective_k` wide; only `num_valid_drafts` shrinks. |

`SpecPlan.block_width` is `1 + effective_k` for wide verification.
`SpecPlan.accepted_counts_range` is the inclusive range
`(1, 1 + effective_k)`. Neither property describes the tensor shape of an
ordinary narrow decode.

For `drafter_state="shared_with_target"`, model authors describe constraints
on target caches through `drafter_target_cache_requires`. The contract expects
zero additional drafter-cache byte costs; `SpecPlan.__post_init__` does not
enforce zero byte values. A `named_layer_caches` requirement means the model
must keep the named target-layer caches addressable for the request lifetime.
An `absolute_positions` requirement means the model must preserve the
drafter's addressing semantics, including matching bounded-ring wrap and
window behavior where applicable.

`SpecReject.reason` must be nonempty. `SpecReject.supported_k` defaults to an
empty tuple; when present, `supported_k` must contain distinct draft lengths
of at least 1 for the same `max_num_seqs`. Admission reports the refusal and
supported alternatives to the operator.

`store_tt_spec_plan` stores a plain dictionary on
`VllmConfig.additional_config` for serialization and hashing.
`get_tt_spec_plan` reconstructs `SpecPlan`, which repeats `SpecPlan` validation.
Model authors must still reject infeasible resource combinations in
`spec_plan`; a structurally valid `SpecPlan` is not proof that device memory,
row capacity, or shared target-cache constraints are satisfied.

Sources: [spec_decode.py](../src/vllm_tt_plugin/spec_decode.py),
[spec_admission.py](../src/vllm_tt_plugin/spec_admission.py), and
[config.py](../src/vllm_tt_plugin/config.py).

## Hooks that are not capability keys

`get_kv_cache_spec` opts a model into hybrid KV-cache layouts.
`release_request`, `release_persistent_capture`, and
`note_state_slots_moved` define model state ownership and cleanup.
`spec_plan` declares speculative feasibility, and `propose_draft_tokens`
implements model-owned proposal. `pop_stage_outputs` is consumed only with
`supports_stage_outputs`. Adding a similarly named dictionary key
does not implement any of these hooks.
See [model setup](MODEL_SETUP.md), [execution](MODEL_EXECUTION.md), and
[lifecycle](MODEL_LIFECYCLE.md) for the complete common hook interface.

Model authors should add new feature gates through explicit capability
declarations and matching plugin consumers, with linked changes when tt-metal
and the plugin must land together. Existing identity checks for Galaxy/GPT-OSS
lane conversion and GPT-OSS top-K logprobs are not a pattern for new feature
gates.
