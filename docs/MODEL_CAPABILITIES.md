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
| `confirms_prefix_cache_hits` | `False` | Declares `confirm_prefix_cache_hit(token_ids, mm_items, num_computed_tokens) -> int`: the number of cached tokens the model will serve from its own prefix records for vLLM's longest block-hash hit of `num_computed_tokens` tokens (0 = none, at most the proposal); the scheduler floors the answer to its block size and trims the hit to it before committing the request. `token_ids` is the request's `all_token_ids`, a read-only sequence view, not a list and not a copy, of the tokens the hit was hashed over: the prompt, followed by the output of a request resumed from preemption, whose hit can run past the prompt. The view is valid only during the call. `mm_items` is one `(identifier, offset, length, modality)` per multimodal item. The scheduler calls the hook on every attempt to admit a waiting request with a non-empty hit, before the request waits for the prefill alignment grid and before its KV blocks are allocated. One request can therefore be asked many times, a request that was asked may never be scheduled, and the hook receives no request identity and no abort notice. It must be pure and idempotent: nothing it holds for an answer can be released through the plugin. `TTWorker.load_model` publishes the loaded model's method for the scheduler of its process and `TTWorker.shutdown` withdraws it; the scheduler holds it weakly, so the model does not outlive its mesh. The platform rejects a non-boolean value, and rejects the declaration without `supports_prefix_caching=True`, without the method, with an executor other than uniproc, on single-process lane-DP, whose lanes would share one confirmer, and with a KV connector (`--kv-transfer-config`), whose external tokens would extend the hit past the confirmed one. |
| `prefill_next_token_ids` | `False` | Declares that `prefill_forward` takes `next_token_ids`: an int64 tensor with one entry per row, the row's token at position `prompt_lens[i]` when its chunk is intermediate (the first token of the request's next chunk) and -1 when the chunk ends the scheduled sequence. `tokens` stops at the step's largest chunk end, so a lone intermediate row's next token is otherwise not passed. A model whose drafter fills its cache during prefill needs it for each chunk's last position: an MTP or EAGLE position `p` takes the token at `p + 1`, as vLLM's own drafters take a partial prefill's next prompt token. The platform rejects a non-boolean value. Without the declaration the keyword is never passed. |
| `decode_output_budgets` | `False` | Declares that `decode_forward` takes `output_budgets`: an int32 tensor with one entry per row, the output tokens the row's request may still produce (its `max_tokens` minus its output so far, read from the host state the step's tokens and positions are built from), and -1 on a row that carries no request or whose request has no limit. An ordinary decode and a verify carry it alike; a prefill does not. A model that deals rows or draft depth among its requests, or that must not write past a request's end, reads it; the plugin's own accounting does not change. Under async decode overlap the host state, and so the value, can be one step behind the device. The platform rejects a non-boolean value. Without the declaration the keyword is never passed. |
| `schedules_device_steps` | `False` | Declares `serve_step(arrivals, departures)`: the model keeps its own request queues, KV store, prefix reuse and row layout and decides each device pass itself, and the plugin calls `serve_step` once per engine step instead of `prefill_forward` and `decode_forward` ([model-scheduled serving](MODEL_EXECUTION.md#model-scheduled-serving)). The platform pairs a declaring model with `TTModelScheduledWorker`, `TTModelScheduledScheduler` and `TTModelScheduledRunner`: vLLM plans no KV block for it, admits every request at once up to `max_num_seqs`, and neither chunks, caches nor preempts. The platform rejects a non-boolean value, a declaring class without `serve_step`, `--speculative-config` (the model owns its drafts), data parallelism, a KV connector, an executor other than uniproc, asynchronous scheduling, and a `--worker-cls` that does not derive from `TTModelScheduledWorker`. The path answers with the model's greedy tokens: no logits reach the host and the plugin applies none of a request's sampling settings (each request's `SamplingParams` are still handed to the model). Requests with `logprobs`, `logprob_token_ids`, structured output, `logit_bias`, `bad_words`, `allowed_token_ids`, a non-zero `min_tokens`, a penalty or `n` other than 1 are refused with a 400 that names the parameter; `temperature`, `top_p`, `top_k`, `min_p` and `seed` are accepted, not applied, and named once in the server's log ([requests of a model without logits](#requests-of-a-model-without-logits)). Without the declaration nothing of this path is reached. |
| `device_step_engine` | `False` | Declares that the model is a device ENGINE: it defines the device steps of [HY4_SERVING_INTERFACE.md](HY4_SERVING_INTERFACE.md) (`copy_in`, `prefill_pass`, `copy_out`, `copy_pool`, `write_tables`, `decode_pass`, `close`, and optionally verify blocks, the walk and its own switches) and chooses between none of them. The plugin's own serving loop (`vllm_tt_plugin.hy4`) schedules them: the runner wraps the built engine in `hy4.vllm_loop.ServingLoop`, whose `serve_step` is then served exactly as a `schedules_device_steps` model's (the same worker, scheduler and runner, the same refusals). The platform rejects a non-boolean value, a class that lacks one of the required steps, and a class that declares both this and `schedules_device_steps`. This is how tencent/Hy4-preview is served. |
| `output_tokens_per_step` | `1` | Declares the committed output width. The platform requires an integer at least 1 and rejects Boolean values. A value above 1 selects block-output execution. Contract-based speculation instead uses `output_tokens_per_step=1` and an admitted `SpecPlan`. |
| `tt_adaptive_block_output` | `False` | Allows an eligible solo decode to commit a block and requires batched decode to use the ordinary one-token path. The platform rejects this declaration unless `output_tokens_per_step > 1`. Adaptive block output relaxes the plain block-output concurrency, data-parallel, executor, async-scheduling, and device-sampling restrictions described below. |
| `tt_adaptive_block_max_prompt_tokens` | `0` | Limits prompts eligible for an adaptive block session. `0` means no declared limit. Requests with longer prompts use one-token decoding throughout their lifetime. The platform converts the value with `int`, rejects negative values, and rejects a nonzero value without `tt_adaptive_block_output`. The model must apply the same prompt-length limit as the scheduler. |
| `tt_block_kv_extent_tokens` | `0` | Declares the total KV positions one block-output decode may touch, including verification and carried tokens beyond the committed output. `0` means undeclared. The platform converts the value with `int`, rejects negative values, and requires a nonzero value to cover at least `output_tokens_per_step`. `TTScheduler` reserves the maximum of existing lookahead, twice `output_tokens_per_step`, and `tt_block_kv_extent_tokens`. This declaration does not describe generic speculative proposal writes. |
| `folds_dp_into_lanes` | `False` | Declares that `--data_parallel_size N` runs as `N` in-process TT lanes on one device mesh instead of multi-process DP (the Galaxy generators and GPT-OSS fold without declaring it). A Boolean, or a zero-argument callable that `TTPlatform.check_and_update_config` evaluates for env-gated rails; a callable that raises fails the launch rather than falling back to standard DP. |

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
| `max_device_top_k` | `None` | Bounds stochastic device sampling. `TTModelRunner.check_perform_device_sampling` selects host sampling when any selected sampling row has nonzero temperature and `top_k < 1` or `top_k > max_device_top_k`. Greedy rows do not trigger this restriction. The platform rejects any non-`None` value on a block-output model. The plugin does not otherwise validate the numeric type or range of `max_device_top_k`; model authors must supply the actual supported bound. |
| `supports_device_penalties` | `True` | Permits device sampling with active penalties. When this declaration is false and `InputBatch.no_penalties` is false, `TTModelRunner.check_perform_device_sampling` selects host sampling. The default preserves the existing behavior of model implementations that predate this declaration. |
| `greedy_tokens_only` | `False` | Declares that the model has its own greedy token of a step and no logits. On a step the plugin samples on the host it returns one-hot logits of that token, so nothing on the host can report the model's distribution or change its choice. `TTPlatform.validate_request` refuses, with a 400 that names them, the request parameters that would need it: `logprobs` (including `logprobs=0` and a chat request's `top_logprobs`), `logprob_token_ids`, structured output, `logit_bias`, `bad_words`, `allowed_token_ids`, a non-zero `min_tokens`, `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `n` other than 1. `temperature`, `top_p`, `top_k`, `min_p` and `seed` are accepted and not applied: the request is answered with the model's greedy tokens, and the server's log names each such parameter once. The platform rejects a non-boolean value, and rejects a declaring model with `--logits-processors` or with the Rust frontend, which bypasses request validation. See [requests of a model without logits](#requests-of-a-model-without-logits). |
| `supports_device_grammar` | `False` | Declares that decode sampling accepts vLLM's packed grammar bitmask after forward. The platform rejects a non-boolean value, a `True` value without `supports_sample_on_device`, and a `True` value on a block-output model. `TTModelRunner` keeps host grammar sampling without a `sample_on_device_mode`, when tracing without model warmup, or when the loaded model has no compatible sampler. Structured prefill remains host-sampled. The [device grammar contract](DEVICE_GRAMMAR_CONTRACT.md) lists what the model must implement. |
| `supports_async_decode` | `False` | Declares split decode submission/readback and the resident-input behavior specified by `DECODE_RELOAD_CONTRACT.md`. The platform warns and disables requested async scheduling when this declaration is false. `TTAsyncDecodeController.plan_decode_reload` also reads this declaration when deciding whether ordinary device-sampled traced decode may reuse resident inputs. |
| `spec_ids_are_sampled` | `False` | Declares that an `argmax_ids` verify of a device-sampled step returns the device sampler's draws (one per candidate column for a drafted row, the plain decode's draw for an undrafted one), so `TTModelRunner._request_is_argmax_certifiable` certifies sampled requests on such steps and the proposer offers them drafts (a penalised request stays uncertifiable: the draws carry no penalty history). On a model that also serves `logits`, the device draws take precedence over the host `logits` walk on a device-sampled step. Validated at config time as a boolean; `True` requires `supports_sample_on_device`. See [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md) sections 1 and 4d. |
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

### Requests of a model without logits

A model that declares `greedy_tokens_only` computes its choice on the device
and has nothing else to hand the host. The plugin still samples some steps on
the host: a prefill step that carries an intermediate chunk, and any step with
a request `TTModelRunner.check_perform_device_sampling` keeps off the device
sampler, which for a model that also declares `max_device_top_k=1` is every
request with a non-zero temperature and a `top_k` other than 1. On those steps
the model returns logits that are a one-hot of its greedy token. What the host
would do with them, in the order of vLLM's sampler
(`vllm/v1/sample/sampler.py`), which the plugin's host sampler runs:

| Request parameter | On one-hot logits | At admission |
|---|---|---|
| `logprobs`, `top_logprobs`, `logprob_token_ids` | Reports 0 for the token and one floor value for every other token: numbers that read as log probabilities and are not the model's. | Refused |
| structured output, `allowed_token_ids`, `bad_words`, `min_tokens`, `logit_bias` | Applied to the logits before the greedy choice. A mask that excludes the model's token leaves a tie between all the others, and a bias cannot move the choice. | Refused |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | Applied before the greedy choice too: a penalty changes the token of a greedy request, and cannot change a one-hot. | Refused |
| `n` other than 1 | Every copy is the same greedy answer. | Refused |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | Shape the random draw. The greedy token is never excluded and holds all the probability, so the draw returns it. | Accepted; the answer is the model's greedy tokens, and the log says so |

The refusal is a `VLLMValidationError` (HTTP 400) for that request alone; it
names every refused parameter the request carries, and the server keeps
serving. The defaults a launch gives its requests count as the request's own:
a `generation_config.json` that sets a penalty has to be overridden with
`--override-generation-config`.

A temperature is not refused because ordinary requests carry one: clients
commonly send it, and a request that sends none takes the launch's default,
which is the checkpoint's own sampling temperature unless the launch overrides
it. The greedy token is a draw every such setting allows. The response does not say
that the request was answered greedily, so the model's guide has to, and the
server's log does: the first time a sampled request carries `temperature`,
`top_p`, `top_k`, `min_p` or `seed`, one warning names that parameter, once a
process and parameter and not once a request. A request at temperature 0 says
nothing: its filters are reset by vLLM and a seed changes nothing about a
greedy answer.

A model-scheduled launch
([model-scheduled serving](MODEL_EXECUTION.md#model-scheduled-serving))
hands the host token ids and no logits at all, and is admitted by the same
rule: the same parameters refused, the same ones accepted and named in the
log, each under the path's own wording ("by a model that schedules its own
device steps"). `prompt_logprobs` is refused for every model on TT, before
either rule.

A speculating launch of a model that serves no `logits` accept mode already
refuses `logprobs`, structured output, `allowed_token_ids`, `bad_words`,
`min_tokens` and `logit_bias`; `greedy_tokens_only` gives the same answer on a
launch without speculation and adds the penalties and `n`.

Sources: `_admit_greedy_answer`, `_parameters_needing_host_logits` and
`_sampling_controls_not_applied` in
[platform.py](../src/vllm_tt_plugin/platform.py),
`build_merged_sampling_metadata` in
[input_batch.py](../src/vllm_tt_plugin/input_batch.py), and
[host_sampler.py](../src/vllm_tt_plugin/host_sampler.py).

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
| vLLM `EagleModelTypes` values | `device_propose`, `hidden_feed` | Recognized, but rejected because the runner has no proposer for these method names. A model-owned implementation uses `custom_class` instead. |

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
| `accept_modes` | Required | Nonempty sequence using `logits`, `argmax_ids`, or `fused_sample`. `SpecPlan` normalizes the sequence to a tuple and rejects strings, unknown names, and duplicates. The runner drives all three, so admission accepts any of them, except that `TTPlatform` refuses a plan offering `fused_sample` when async scheduling is enabled (section 4c of [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md)). `fused_sample` certifies the same rows as `argmax_ids` and is asked for in its place when offered. With `logits` and `argmax_ids` or `fused_sample` offered, the runner asks for `logits` on a step with at least one live row that `TTModelRunner._request_is_argmax_certifiable` rejects: a non-zero temperature, a penalty, logprobs (including `logprobs=0`), structured output, `allowed_token_ids`, `bad_words`, or a `min_tokens` the output has not reached yet. Otherwise it asks for `fused_sample` when offered, else `argmax_ids`. Without `logits`, `TTPlatform.validate_request` refuses logprobs, structured output, `allowed_token_ids`, `bad_words`, and `min_tokens` on a speculative launch. See section 4h of [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md). |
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
`serve_step` and the optional `set_pending_input_probe` and `set_step_request`
belong to a model that declares `schedules_device_steps`; a model that declares
`device_step_engine` defines the engine's steps instead and the plugin's
`hy4.vllm_loop.ServingLoop` implements `serve_step` around it.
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
