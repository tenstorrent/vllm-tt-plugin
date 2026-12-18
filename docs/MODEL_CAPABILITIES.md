# Model capabilities

The TT plugin selects scheduling, sampling, device setup, and speculative
decoding behavior from the model class that tt-metal or tt-transformers
provides. Model authors declare supported behavior in the class-level
`model_capabilities` dictionary.
`TTPlatform.check_and_update_config` validates launch requests against
`model_capabilities`, and runtime consumers select the supported execution
path. This reference describes every `model_capabilities` key the plugin reads
and the separate `SpecPlan` that a speculative model returns.

Capability declarations describe an interface promise. A declaration does not
establish numerical correctness, device execution, or performance for every
model, mesh, prompt length, and batch size. Use the selected model class and
the corresponding model guide to determine model-specific support.
See [Serving](SERVING.md) for launch instructions and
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
| `supports_chunked_prefill` | `False` | Permits scheduler-driven chunked prefill when `scheduler_config.enable_chunked_prefill` is also true. The platform disables chunked prefill for `output_tokens_per_step > 1` regardless of this declaration. When chunked prefill remains enabled, the platform sets `disable_chunked_mm_input=True`, unless the model declares `supports_chunked_multimodal_input` True (the incoming value then stays). Independently, `mamba_cache_mode` `align` clears it (see `supports_multimodal_prefill_resume`). |
| `supports_chunked_multimodal_input` | `False` | Declares that the model prefills a chunk that starts or ends inside a multimodal item: it takes the item's rows inside the scheduled range, since the runner forwards every item of the request with its placeholder range on every chunk. With chunked prefill enabled, the platform then keeps the incoming `disable_chunked_mm_input` instead of setting it: vLLM's default `False` lets vLLM cut an item across chunks and schedule an item longer than one step (a long video), which vLLM otherwise rejects at startup; an operator's `--disable-chunked-mm-input` still keeps every item whole. The platform rejects a non-boolean value and the declaration together with `supports_multimodal_prefill_resume=False`. The GLM-5.3-Flash stack adapter declares `True`. |
| `supports_prefill_resume_inside_kv_block` | `True` | Declares that the model continues a prefill from a position inside an attention KV block, so prefill chunks keep the default 128-token alignment grid (`additional_config['tt']['prefill_chunk_alignment']`) unless the model class defines `get_prefill_chunk_alignment(vllm_config)` (see [model prefill grid hook](MODEL_INTERFACE.md#model-prefill-grid-hook)). With `False`, a prefill chunk must start on an attention KV block boundary: `get_tt_prefill_chunk_alignment` defaults the alignment to the attention block size (`mamba_attention_block_size` with `MambaSpec` groups, `cache_config.block_size` otherwise) and rejects an operator value that is not a positive multiple of it, so every chunk that does not finish its prompt ends on a block boundary. The platform rejects a non-boolean value and stores the value for `TTScheduler` (`get_tt_supports_prefill_resume_inside_kv_block`). Independently of this declaration, `TTScheduler` refuses a `prefix_match_unit` below the block size for a model with `MambaSpec` groups in `mamba_cache_mode` `align`, because TT copies no KV cache blocks. The Qwen3.8 adapter declares `False`. See [recurrent state](MODEL_SETUP.md#recurrent-state-mambaspec). |
| `supports_prefix_caching` | `False` | Permits vLLM automatic prefix caching. The platform disables requested prefix caching when this declaration is false. The platform rejects `supports_prefix_caching=True` together with `output_tokens_per_step > 1`. `--kv-transfer-config` requires it: a request that loads KV from a connector resumes its prefill after that KV, as after a prefix-cache hit. |
| `supports_multimodal_prefill_resume` | `True` | Declares that the model continues a multimodal prompt from any position vLLM starts a prefill step at: a prefix-cache hit, or the end of an earlier chunk, which can lie inside a multimodal item in `mamba_cache_mode` `align` (the platform clears `disable_chunked_mm_input` there) or for a model that declares `supports_chunked_multimodal_input` True. With `False`, a multimodal request never reads the prefix cache, and its first prefill step starts at position 0 and holds every multimodal item: `TTScheduler` sets `prefix_cache_hit_limit = 0`, gives the first chunk the whole prompt past `long_prefill_token_threshold` or makes the request wait, and makes encoder scheduling all or nothing, and `TTPlatform.validate_request` rejects a multimodal prompt longer than one scheduler step. Text requests keep prefix caching and chunked prefill. The platform rejects a non-boolean value and stores the value for the scheduler and the frontend (`get_tt_supports_multimodal_prefill_resume`). The Qwen3.8 adapter declares `False`. See [multimodal requests without prefill resume](SCHEDULING.md#multimodal-requests-without-prefill-resume). |
| `confirms_prefix_cache_hits` | `False` | Declares `confirm_prefix_cache_hit(token_ids, mm_items, num_computed_tokens) -> int`: the number of cached tokens the model will serve from its own prefix records for vLLM's longest block-hash hit of `num_computed_tokens` tokens (0 = none, at most the proposal); the scheduler floors the answer to its block size and trims the hit to it before committing the request. `token_ids` is the request's `all_token_ids`, a read-only sequence view, not a list and not a copy, of the tokens the hit was hashed over: the prompt, followed by the output of a request resumed from preemption, whose hit can run past the prompt. The view is valid only during the call. `mm_items` is one `(identifier, offset, length, modality)` per multimodal item. The scheduler calls the hook on every attempt to admit a waiting request with a non-empty hit, before the request waits for the prefill alignment grid and before its KV blocks are allocated. One request can therefore be asked many times, a request that was asked may never be scheduled, and the hook receives no request identity and no abort notice. It must be pure and idempotent: nothing it holds for an answer can be released through the plugin. `TTWorker.load_model` publishes the loaded model's method for the scheduler of its process and `TTWorker.shutdown` withdraws it; the scheduler holds it weakly, so the model does not outlive its mesh. The platform rejects a non-boolean value, and rejects the declaration without `supports_prefix_caching=True`, without the method, with an executor other than uniproc, on single-process lane-DP, whose lanes would share one confirmer, and with a KV connector (`--kv-transfer-config`), whose external tokens would extend the hit past the confirmed one. |
| `prefill_next_token_ids` | `False` | Declares that `prefill_forward` takes `next_token_ids`: an int64 tensor with one entry per row, the row's token at position `prompt_lens[i]` when its chunk is intermediate (the first token of the request's next chunk) and -1 when the chunk ends the scheduled sequence. `tokens` stops at the step's largest chunk end, so a lone intermediate row's next token is otherwise not passed. A model whose drafter fills its cache during prefill needs it for each chunk's last position: an MTP or EAGLE position `p` takes the token at `p + 1`, as vLLM's own drafters take a partial prefill's next prompt token. The platform rejects a non-boolean value. Without the declaration the keyword is never passed. |
| `output_tokens_per_step` | `1` | Declares the committed output width. The platform requires an integer at least 1 and rejects Boolean values. A value above 1 selects block-output execution. Contract-based speculation instead uses `output_tokens_per_step=1` and an admitted `SpecPlan`. |
| `tt_adaptive_block_output` | `False` | Allows an eligible solo decode to commit a block and requires batched decode to use the ordinary one-token path. The platform rejects this declaration unless `output_tokens_per_step > 1`. Adaptive block output relaxes the plain block-output concurrency, data-parallel, executor, async-scheduling, and device-sampling restrictions described below. |
| `tt_adaptive_block_max_prompt_tokens` | `0` | Limits prompts eligible for an adaptive block session. `0` means no declared limit. Requests with longer prompts use one-token decoding throughout their lifetime. The platform converts the value with `int`, rejects negative values, and rejects a nonzero value without `tt_adaptive_block_output`. The model must apply the same prompt-length limit as the scheduler. |
| `tt_block_kv_extent_tokens` | `0` | Declares the total KV positions one block-output decode may touch, including verification and carried tokens beyond the committed output. `0` means undeclared. The platform converts the value with `int`, rejects negative values, and requires a nonzero value to cover at least `output_tokens_per_step`. `TTScheduler` reserves the maximum of existing lookahead, twice `output_tokens_per_step`, and `tt_block_kv_extent_tokens`. This declaration does not describe generic speculative proposal writes. |
| `folds_dp_into_lanes` | `False` | Declares that `--data_parallel_size N` runs as `N` in-process TT lanes on one device mesh instead of multi-process DP (GPT-OSS folds without declaring it). A Boolean, or a zero-argument callable that `TTPlatform.check_and_update_config` evaluates for env-gated rails; a callable that raises fails the launch rather than falling back to standard DP. |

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
| `max_device_top_k` | `None` | Bounds stochastic device sampling. `TTModelRunner.check_perform_device_sampling` selects host sampling when any selected sampling row has nonzero temperature and `top_k < 1` or `top_k > max_device_top_k`, unless the model declares `supports_device_full_vocab_sampling` and the batch qualifies for that path. Greedy rows do not trigger this restriction. The platform rejects any non-`None` value on a block-output model. The plugin does not otherwise validate the numeric type or range of `max_device_top_k`; model authors must supply the actual supported bound. On a model declaring `supports_spec_device_top_p` a row with top-k off and `top_p` below 1 is exempt on a step that may be an `argmax_ids` verify of a plan without `fused_sample`. |
| `supports_device_full_vocab_sampling` | `False` | Declares that the model samples rows without a top-k / top-p filter exactly on device (tt-metal `TTSampling` full-vocabulary path, `args.full_vocab_device_sampling`). `TTModelRunner.check_perform_device_sampling` then keeps rows that `max_device_top_k` would send to the host on device when every selected row is greedy (temperature 0, `top_k` 1 or `top_p` 0) or unbounded (`top_k` normalized to the vocabulary size, `top_p` 1, temperature from 2^-64 to 2^64), no selected row carries a request seed and none asks for logprobs (`input_batch.full_vocab_device_batch`). Any other batch follows `max_device_top_k`. The routing reads this declaration only when the model also declares `max_device_top_k`; the platform warns when it is missing, rejects a non-boolean value and rejects a `True` value without `supports_sample_on_device`. Declare it only when the loaded model builds the exact sampler on the current launch: tt-metal `TTSampling` builds it with `args.full_vocab_device_sampling` on Blackhole 1x1, 1x2 and 1x4 meshes with 32-row sampling groups and raises elsewhere. |
| `supports_device_penalties` | `True` | Permits device sampling with active penalties. When this declaration is false and `InputBatch.no_penalties` is false, `TTModelRunner.check_perform_device_sampling` selects host sampling, except for a decode step of a speculating launch whose model declares `supports_spec_device_penalties`. The default preserves the existing behavior of model implementations that predate this declaration. |
| `supports_device_grammar` | `False` | Declares that decode sampling accepts vLLM's packed grammar bitmask after forward. The platform rejects a non-boolean value, a `True` value without `supports_sample_on_device`, and a `True` value on a block-output model. `TTModelRunner` keeps host grammar sampling without a `sample_on_device_mode`, when tracing without model warmup, or when the loaded model has no compatible sampler. Structured prefill remains host-sampled. The [device grammar contract](DEVICE_GRAMMAR_CONTRACT.md) lists what the model must implement. |
| `supports_async_decode` | `False` | Declares split decode submission/readback and the resident-input behavior specified by `DECODE_RELOAD_CONTRACT.md`. The platform warns and disables requested async scheduling when this declaration is false. `TTAsyncDecodeController.plan_decode_reload` also reads this declaration when deciding whether ordinary device-sampled traced decode may reuse resident inputs. |
| `spec_ids_are_sampled` | `False` | Declares that an `argmax_ids` verify of a device-sampled step returns the device sampler's draws (one per candidate column for a drafted row, the plain decode's draw for an undrafted one), so `TTModelRunner._request_is_argmax_certifiable` certifies sampled requests on such steps and the proposer offers them drafts (a penalised request stays uncertifiable unless the model also declares `supports_spec_device_penalties`: the draws carry no penalty history otherwise). On a model that also serves `logits`, the device draws take precedence over the host `logits` walk on a device-sampled step. Validated at config time as a boolean; `True` requires `supports_sample_on_device`. See [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md) sections 1 and 4d. |
| `supports_spec_device_mask` | `False` | Declares that an `argmax_ids` verify of a device-sampled step can defer its sampling and draw under a token mask: `decode_forward(..., spec_mode="argmax_ids", defer_device_sampling=True, read_from_device=False)` enqueues the forward and returns an opaque payload, and `sample_deferred_decode(payload, sampling_params=..., grammar_bitmask=..., num_valid_drafts=...)` takes a packed mask `int32 [rows, 1+K, ceil(V/32)]` and returns the verify's unread `VerifyOutput`. Every row the mask constrains draws each column from the masked target (a greedy row the masked argmax), so `TTModelRunner._request_is_argmax_certifiable` certifies structured output, `allowed_token_ids`, `bad_words` and a pending `min_tokens` on such a step, unless a row's mask can allow no token (`spec_token_mask.mask_may_allow_nothing`). The runner composes the mask from the grammar bitmask and those three controls (`spec_token_mask`). A constrained row that asks for logprobs keeps the `logits` mode (on a plan without `logits`, the ordinary decode), and so does one with a penalty unless the model also declares `supports_spec_device_penalties`; the logprobs of the other rows of a token-masked verify come from its payload on a model declaring `supports_spec_device_logprobs`. Front-packed decode only; an ordinary decode and a lane-DP verify keep these controls on the host. The plan must offer `argmax_ids`; on a plan that also offers `fused_sample`, a masked step asks for `argmax_ids` instead. On a plan without `logits`, the platform admits structured output, `allowed_token_ids`, `bad_words` and `min_tokens` when the plan keeps `supports_narrow_decode`, a `sample_on_device_mode` is set and the launch runs no TT lanes. The platform rejects a non-boolean value and `True` without `spec_ids_are_sampled`. See [SPEC_DECODE_CONTRACT.md, section 4j](SPEC_DECODE_CONTRACT.md#4j-token-masked-verifies-supports_spec_device_mask). |
| `supports_spec_device_penalties` | `False` | Declares that the model applies presence, frequency and repetition penalties on every decode step it samples on the device: column `t` of a verify row is scored, drawn or greedy, after the request's committed output and the row's first `t` drafts (the prompt too for repetition), and the model keeps that history itself across the request's commits, chained verifies and `slot_remap` row moves. The history belongs to the request, not to its slot: `release_request` ends it, and a prefill into a slot starts the new request's history from its own prompt and output, so no request is scored with the counts of the request that held the slot before. On a speculating launch `TTModelRunner._decode_device_sampled` then keeps a decode step with a penalty on the device although `supports_device_penalties` is false, `TTModelRunner._request_is_argmax_certifiable` certifies a penalised request on a device-sampled step, so its verify stays `argmax_ids`, and `spec_chain.plan_chain` chains it. Validated at config time as a boolean; `True` requires `spec_ids_are_sampled`. On a token-masked verify (`supports_spec_device_mask`) the model applies the penalties after the mask, so a row with both is certifiable, and a greedy one takes the argmax of its masked penalized logits. A penalised request that asks for logprobs keeps the `logits` verify: the `supports_spec_device_logprobs` payload would describe its penalized logits, not vLLM's raw ones. For the same reason an ordinary decode with such a row does not keep its penalties on the device (`_decode_device_sampled` without `verify`): it samples on the host unless the model declares `supports_device_penalties`. See [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md) section 4l. |
| `supports_async_spec_decode` | `False` | Declares that `read_decode_output` can read a wide speculative verify and preserve the verify hidden handle until proposal. If async scheduling remains enabled with `speculative_config`, the platform rejects a model without this declaration. `supports_async_decode=True` alone does not satisfy this requirement. |
| `supports_chained_spec_verify` | `False` | Declares that an `argmax_ids` verify accepts `spec_predecessor`, the unread `VerifyOutput` of the verify submitted just before, and builds each live row from that predecessor's device result: its committed token at the count the device accepted, the drafts its drafter made from that commit, the position after that commit, and the GDN start block `MambaGroupState.start_blocks_by_count[row, count - 1]`, writing the states into the row's `MambaGroupState.windows`, which follow vLLM's scheduled count for every count, also next to a block boundary. A model declaring both `supports_chained_spec_verify` and `spec_ids_are_sampled` also chains device-sampled rows on a device-sampled step: its chained verify draws each sampled row's tokens with the row's own sampling settings, derives each seeded row's seed from the position on the device, and counts acceptance over those draws exactly as the host would. A live row of the chained verify continues the predecessor row that `slot_remap` names for it, so a row can move when a predecessor row leaves (its request finished, or the step does not schedule it). `TTModelRunner` then submits such a verify over the unread one under asynchronous scheduling (`vllm_tt_plugin.spec_chain`), for rows that continue rows of the predecessor: greedy rows, and with `spec_ids_are_sampled` sampled rows when both the unread verify and the step being built sample on the device. It drains instead on any other step. A model declaring both `supports_chained_spec_verify` and `supports_spec_device_mask` also chains the rows a token mask certifies (structured output, `allowed_token_ids`, `bad_words`, a pending `min_tokens`): such a chained verify defers its sampling, `decode_forward` queueing the chain program and the verify forward, and `sample_deferred_decode` (at `sample_tokens`, with the step's mask) the masked draws and the device work that depends on them, the acceptance the next chained verify reads and the drafter ([SPEC_DECODE_CONTRACT.md, section 4j](SPEC_DECODE_CONTRACT.md#4j-token-masked-verifies-supports_spec_device_mask)). The platform rejects a non-boolean value and `True` without `supports_async_spec_decode`. The call is specified in [chained verification](MODEL_INTERFACE.md#chained-speculative-verification). |
| `supports_prefill_over_pending_spec` | `False` | Declares that `prefill_forward` may be called while exactly one `argmax_ids` verify that the model returned unread (`read_from_device=False`) has not been read, committed or proposed. Under asynchronous scheduling `TTScheduler` then returns a join's prefill while that verify is held, with no release step before it, and `TTModelRunner` submits the prefill behind the verify instead of reading it first (`vllm_tt_plugin.spec_chain.prefill_over_pending`), for a step of prefill work only, with no resumed or preempted request, no multimodal input and no forced prefix-cache reset; any other step drains as before. The runner reads, commits and calls `propose_draft_tokens` for the verify after the prefill, and builds the next verify from host state (it does not chain on that verify). The model must keep the verify's results valid across the prefill, run the prefill's device work after the verify in queue order, and let a prefill row take the state slot of a row of that verify whose request finished (`release_request` came first): that verify's propose reads none of the new request's per-slot state. The verify's tokens are published after the prefill instead of before it. The platform rejects a non-boolean value and `True` without `supports_async_spec_decode`. The call is specified in [prefill behind an unread verify](MODEL_INTERFACE.md#prefill-behind-an-unread-verify). |
| `supports_spec_device_logprobs` | `False` | Declares that an `argmax_ids` verify answers logprobs: for every `argmax_ids` verify, chained or not, sent `spec_num_logprobs` (int32 `[B]`, each live row's request `logprobs` and `-2` for a row that asks for none and for a padding row), the model returns with its ids a `SpecLogprobs` payload: per row and column `t`, the raw logprob (vLLM `logprobs_mode` `raw_logprobs`) and rank of `argmax_ids[row, t]`, and the top `N >= MAX_SPEC_DEVICE_LOGPROBS` (20) ids and logprobs. A verify returned unread returns `(ids, payload)` from its read; one returned as host ids carries it in `VerifyOutput.logprobs`. `TTModelRunner._request_is_argmax_certifiable` then treats a request with `logprobs` in `[0, 20]` under `raw_logprobs` and without `logprob_token_ids` as certifiable, a greedy one on any step and a sampled one on a device-sampled step (`spec_ids_are_sampled`), so `_spec_mode_for_step` keeps `argmax_ids` and `plan_chain` chains the row. Such a step stays device-sampled for an `argmax_ids` verify although the device sampler's own logprobs rules (the device count, top-K logprobs) would send it to the host; a step built as an ordinary decode decides with those rules. The id walk publishes the payload's committed columns through `build_device_logprobs`. Other `logprobs` values, other `logprobs_mode` values, `logprob_token_ids`, a launch offering `fused_sample`, and a request with structured output, `allowed_token_ids`, `bad_words`, a pending `min_tokens` or a penalty (whose payload would describe its masked or penalized logits, where vLLM's raw logprobs follow the grammar bitmask alone; `_spec_payload_serves`) keep the `logits` verify. The platform rejects a non-boolean value. Approved by the submitter on 2026-11-26. See section 4k of [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md#4k-logprobs-from-an-argmax_ids-verify-supports_spec_device_logprobs). |
| `supports_spec_device_top_p` | `False` | Declares that an `argmax_ids` verify of a device-sampled step serves a sampled row with top-k off (below 1 or at least the vocabulary) and `top_p` below 1: the device draws each column from vLLM's full-vocabulary nucleus when it can prove the nucleus lies inside its candidates, and otherwise draws that column again from the step's logits when the verify is read, in at least float64, before the ids are returned. A column whose nucleus cut lies within the model's floating-point error of `top_p` counts as unproven and is drawn again. At a cut through a group of equal logits the model may keep other ids of the group than vLLM's host cut, with the same probabilities. `TTModelRunner.check_perform_device_sampling(spec_verify=True)` then does not count such a row against `max_device_top_k`, so the step stays device-sampled and the row is certifiable by the id walk (`spec_ids_are_sampled`); a step built as an ordinary decode, front-packed or on TT lanes, decides without the exception. A launch whose plan offers `fused_sample` gets no exception either: such a plan asks for `fused_sample` in place of `argmax_ids`, and a `fused_sample` verify carries no top-p certificate. Because a read may draw rows again from device logits, `spec_chain.plan_chain` does not chain on a verify holding such a row (drain reason `top_p`) and `spec_chain.prefill_over_pending` runs no prefill behind it. A finite `top_k` above `max_device_top_k` and `top_p == 1` with top-k off keep the host route. The platform rejects a non-boolean value and `True` without `spec_ids_are_sampled`. Approved by the submitter on 2026-11-26. Such a row may also carry a token mask (`supports_spec_device_mask`) or a penalty (`supports_spec_device_penalties`): on such a verify the certificate and a redo both read the logits after the row's mask and penalties, as vLLM applies top-p after the bitmask, the token filters and the penalties. See section 4m of [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md#4m-top-p-with-top-k-off-on-the-device-supports_spec_device_top_p). |
| `supports_compact_host_logits` | `False` | Permits `process_decode_output_host(..., sample_rows=...)` to return only selected lane-DP host-sampling rows in the supplied order. Active or custom logits processors can require full-slot output instead. |
| `supports_selective_host_readback` | `False` | Permits `read_decode_output(..., async_read=True, sample_rows=...)` to read only selected lane-DP host-sampling rows. The adapter must also declare `supports_compact_host_logits` and retain an output handle for host processing. |

The [selective-read contract](DECODE_RELOAD_CONTRACT.md#host-sampling-output-and-selective-reads)
defines buffer ownership, row ordering, and output shapes for both host-output
capabilities. Neither host-output capability changes decode input reloads.

`supports_chained_spec_verify` adds nothing to the async checks below: a
launch with synchronous scheduling never chains, and `--no-async-scheduling`
turns chaining off.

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
model whose `spec_plan` has no `logits` accept mode (`argmax_ids` or
`fused_sample` only) speculates for greedy requests only and refuses logprobs
and token filters on a speculating launch, and structured output unless the
plan keeps `supports_narrow_decode` (such a request then decodes without
speculation; structured output and token filters are admitted where its
verifies can carry a device token mask: `supports_spec_device_mask`, a plan that
offers `argmax_ids` and keeps `supports_narrow_decode`, device sampling, no TT
lanes; section 4j of [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md)), while a
model that also offers `logits` speculates for
sampled requests and applies all of those on the host. See
[SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md).

`spec_ids_are_sampled` is the exception to the greedy-only rule, and it
holds only while the step actually samples on the device: a request whose
only non-greedy control is its temperature is then drafted and its
`argmax_ids` verify is answered with the device sampler's draws (exact
rejection sampling). A penalty keeps a request plain unless the model also
declares `supports_spec_device_penalties`, which applies the penalties to the
draws ([section 4l](SPEC_DECODE_CONTRACT.md#4l-penalties-on-the-verify-supports_spec_device_penalties)),
the token controls above stay refused, a host-sampled step withholds the drafts and drops a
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
[fabric configuration example](CONFIGURATION.md#model-fabric-configuration).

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
| `accept_modes` | Required | Nonempty sequence using `logits`, `argmax_ids`, or `fused_sample`. `SpecPlan` normalizes the sequence to a tuple and rejects strings, unknown names, and duplicates. The runner drives all three, so admission accepts any of them, except that `TTPlatform` refuses a plan offering `fused_sample` when async scheduling is enabled (section 4c of [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md)). `fused_sample` certifies the same rows as `argmax_ids` and is asked for in its place when offered, except on a step whose verify carries a token mask (`supports_spec_device_mask`), which asks for `argmax_ids`. With `logits` and `argmax_ids` or `fused_sample` offered, the runner asks for `logits` on a step with at least one live row that `TTModelRunner._request_is_argmax_certifiable` rejects: a non-zero temperature, a penalty (on a model declaring `supports_spec_device_penalties`, only on a step that samples on the host), logprobs (including `logprobs=0`; on a model declaring `supports_spec_device_logprobs` only those the verify payload does not serve), structured output, `allowed_token_ids`, `bad_words`, or a `min_tokens` the output has not reached yet (on a model declaring `supports_spec_device_mask`, the last four do not count on a device-sampled step whose verify carries a token mask). Otherwise it asks for `fused_sample` when offered, else `argmax_ids`. Without `logits`, `TTPlatform.validate_request` refuses logprobs, `allowed_token_ids`, `bad_words`, and `min_tokens` on a speculative launch, and structured output unless the plan keeps `supports_narrow_decode`, which decodes such a request without speculation; structured output, `allowed_token_ids`, `bad_words` and `min_tokens` are admitted where the verifies can carry a token mask (see `supports_spec_device_mask`). See section 4h of [SPEC_DECODE_CONTRACT.md](SPEC_DECODE_CONTRACT.md). |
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

`get_kv_cache_spec` opts a model into hybrid KV-cache layouts, and a
`MambaSpec` in its result also requires `zero_kv_cache_blocks`.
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
and the plugin must land together. Existing identity checks for GPT-OSS lane
conversion and top-K logprobs are not a pattern for new feature gates.
