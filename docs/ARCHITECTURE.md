# Runtime architecture

How the plugin plugs into vLLM: the runtime classes it selects and the execution
model on TT hardware.

`TTPlatform.check_and_update_config()` is the main handoff from vLLM into the TT
runtime. It validates configuration, registers TT model architectures, and
selects the TT-owned runtime classes through vLLM's extension points:

| vLLM config field | TT implementation |
| --- | --- |
| `parallel_config.worker_cls` | `vllm_tt_plugin.worker.TTWorker` |
| `scheduler_config.scheduler_cls` | `vllm_tt_plugin.scheduler.TTScheduler` or `vllm_tt_plugin.lane_scheduler.TTLaneCoordinator` |

A `TTWorker` subclass names the scheduler it runs with in `tt_scheduler_cls`,
and sets `uses_token_kv_cache = False` for a stage with no token KV cache.
A requested `scheduler_cls` is kept when it derives from that class, and replaced
by it when that class derives from the request. Any other pair raises
`ValueError`. Lane mode also raises unless the worker declares `TTScheduler`,
inherited or explicit, and the request is unset, `TTLaneCoordinator`, or a class
`TTScheduler` derives from.

The execution model matches TT hardware characteristics:

- A TT step is either prefill-only or decode-only.
- Token-chunked prefill is available to any model whose serving class declares
  `model_capabilities['supports_chunked_prefill']`: a long prompt is split across
  prefill steps and only the chunk that completes the prompt emits a token.
  Support belongs to the selected serving class, whether built in, a bundle, or
  a `TT_MODEL_CLASS_OVERRIDES` selection. Model-family registration alone does
  not establish chunked-prefill support.
- Async scheduling overlaps decode submission with host-side scheduling when
  the model declares support.
- For models whose resolved serving class declares
  `model_capabilities["folds_dp_into_lanes"]` (see
  [MODEL_CAPABILITIES.md](MODEL_CAPABILITIES.md)), and for GPT-OSS, which
  folds without declaring it, `--data_parallel_size N` runs as `N` in-process
  TT lanes scheduled by `TTLaneCoordinator`: one engine process owns the one
  device mesh and submits one merged batch; see
  [Single-Process Galaxy Serving](SERVING.md#single-process-galaxy-serving). Galaxy
  environment variables do not select lane-DP, so a class override (e.g.
  `TT_MODEL_CLASS_OVERRIDES`) that lacks the declaration, or declares
  `False`, keeps standard multi-process DP.
- For other models, `--data_parallel_size N` uses standard multi-process DP:
  each DP rank runs an independent engine core with its own TT submesh,
  scheduler, and KV cache. Device groups are discovered at startup and assigned
  via `TT_VISIBLE_DEVICES`. A per-rank assignment is accepted only when it
  exactly matches the discovered group; a conflicting GPU-style `--device-ids`
  assignment fails before mesh creation. This is upstream vLLM's standard DP
  mechanism (no gather/scatter; ranks are fully independent). Each rank also
  gets its own tt-metal Inspector RPC address (`TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS`,
  default port plus rank) and log directory (`TT_METAL_LOGS_PATH/dp_rank_<n>`,
  which is where that rank's watcher, dprint, profiler and inspector output
  lands), and the auto-triage command in
  `TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE` is pointed at them, so a
  dispatch-timeout triage reads the rank that hung. The variables are
  tt-metal's own; [`docs/SCHEDULING.md`](SCHEDULING.md#standard-multi-process-dp)
  lists them.

For a deeper walk-through of the scheduling and execution model, read
[`docs/SCHEDULING.md`](SCHEDULING.md). The model-facing rules that make
resident async decode safe are documented in
[`docs/DECODE_RELOAD_CONTRACT.md`](DECODE_RELOAD_CONTRACT.md).
The defaults, validation and consumers of each `model_capabilities` key are
documented in [`docs/MODEL_CAPABILITIES.md`](MODEL_CAPABILITIES.md).
