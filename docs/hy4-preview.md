# Hy4-preview on a Blackhole Galaxy

`tencent/Hy4-preview` (architecture `HYV4ForCausalLM`) is served by the tt-metal adapter
`models.experimental.hy4_preview.fused.serve.generator_vllm_engine:HYV4EngineForCausalLM`
on the 32 chips of one Blackhole Galaxy: a prefill stack that writes up to 4,096
prompt tokens of one request per pass, a pool of KV frames of 8,192 positions, and
a fused decode step of 8 rows that reads and appends pool frames through per-row
frame tables. The adapter runs without prefill-decode disaggregation: both paths
are resident on the one mesh, and a step is either prefill or decode.

vLLM 0.33 carries the checkpoint's `hy_v4` config, its reasoning parser and its
tool-call parser; the plugin registers the adapter under `TTHYV4ForCausalLM`.

## What the adapter takes from vLLM

| vLLM | adapter |
|---|---|
| a KV block | a pool frame: `--block-size 8192`; block id = frame id, the request's page-table row is its frame list |
| prefix caching | full frames are shared read-only between requests; a prefill starts at a multiple of 8,192 |
| chunked prefill | one pass of the prefill stack per step: `--max-num-batched-tokens 4096`, `tt.prefill_chunk_alignment 4096` |
| decode interleave | `tt.decode_interleave_prefill_steps` / `tt.decode_interleave_decode_steps`: decode steps between prefill passes |
| speculative decoding | verify blocks: `custom_class` with the model-owned drafter, the `fused_sample` accept mode |

The adapter declares `supports_chunked_prefill`, `supports_prefix_caching`,
`prefill_next_token_ids`, `supports_sample_on_device` with `max_device_top_k=1`
(the device's choice is argmax), `supports_spec_decode` with `device_propose`,
`decode_output_budgets`, and no `supports_async_decode`: scheduling is
synchronous. Built without `"keep_logits": true` it also declares
`greedy_tokens_only`: the model then has its argmax and no logits.

The block pool is sized before the model exists, so the pool's frame count is a
launch setting: `HY4_VLLM_POOL_FRAMES`. `get_max_tokens_all_users` returns
`(frames - max_num_seqs) * 8192`, which with the plugin's one-block headroom per
sequence makes the block ids exactly the pool's frames.

One conversation holds 1,048,576 positions (128 frames, what a decode row's
frame table addresses): `--max-model-len 1048576`. The model's `max_positions`
defaults to `--max-model-len` rounded up to frames; it sizes the workbench (one
conversation) and, with the pool, the store of index keys. At 78 layers and
1,048,576 positions the serving form of record (the second launch below, whose
engine sizes its own pool) logged `pool allocated: 314 frames`: 2,572,288
positions for all conversations together. The first launch below asks for that
many; its own argument set was last built at 786,432 positions, with 325
frames.

## Launch

Run from the paired tt-metal checkout (the adapter's kernels resolve against the
working directory). tt-metal's `fused/serve/serve_vllm.sh` is this command with
the Galaxy lock and a clean stop around it:

```bash
export VLLM_PLUGINS=tt,tt_model_registry MESH_DEVICE="(8,4)"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=900   # the engine releases the model and closes the mesh
export HY4_ROPE_PAIRING=interleaved HY4_VLLM_POOL_FRAMES=314
export HY4_VLLM_MODEL_ARGS='{"layers": 78, "check_every": 512, "shared_layers": [1, 2, ..., 56]}'
vllm serve /path/to/Hy4-preview --served-model-name tencent/Hy4-preview \
  --max-num-seqs 8 --max-model-len 1048576 --block-size 8192 \
  --enable-chunked-prefill --max-num-batched-tokens 4096 --enable-prefix-caching \
  --reasoning-parser hy_v4 --tool-call-parser hy_v4 --enable-auto-tool-choice \
  --override-generation-config '{"temperature": 0.0, "max_new_tokens": null}' \
  --additional-config '{"tt": {"trace_mode": "decode_only", "trace_region_size": 268435456,
      "l1_small_size": 32768, "dispatch_core_axis": "col", "sample_on_device_mode": "all",
      "prefill_chunk_alignment": 4096,
      "decode_interleave_prefill_steps": 1, "decode_interleave_decode_steps": 4}}'
```

- The checkpoint's `generation_config.json` samples at temperature 0.9. The
  device returns argmax ids. Built with `"keep_logits": true`, the model serves
  a request that is not greedy, or that asks for logprobs, penalties or a token
  filter, from the pass's logits on the host (one logits read per step). Built
  without it (the default), every request is answered with the model's greedy
  tokens: a `temperature`, `top_p`, `top_k`, `min_p` or `seed` is accepted and
  not applied (the server's log names each once), and a request with
  `logprobs` / `top_logprobs`,
  `logprob_token_ids`, structured output, `logit_bias`, `bad_words`,
  `allowed_token_ids`, `min_tokens`, a penalty or `n > 1` gets a 400 that names
  the parameter (`greedy_tokens_only`,
  [MODEL_CAPABILITIES.md](MODEL_CAPABILITIES.md#requests-of-a-model-without-logits)).
  A step that carries a request with a temperature is sampled on the host from
  one-hot logits and verifies no drafts.
- The template's reasoning switch is `chat_template_kwargs: {"reasoning_effort":
  "no_think"}`; vLLM's own `reasoning_effort` field does not accept that value.
- Verify blocks: build the model with `"draft_steps": 0` (blocks of 2) to `2`
  (blocks of up to 4) and add `--speculative-config '{"method": "custom_class",
  "model": "vllm_tt_plugin.model_owned_drafter", "num_speculative_tokens": K}'`.
  A block takes rows of the 8-row pass, so drafts are verified only while fewer
  than 8 requests decode. The adapter deals the free rows itself and does
  not use `SpecPlan.k_by_rows`: it declares `decode_output_budgets` and gives
  the rows to the requests with the smallest output limit
  (`HY4_VLLM_BLOCK_RULE=short`, what `auto`, the default, selects when the
  budgets arrive), to those with the fewest tokens so far (`young`), or
  equally (`equal`). No block is wider than the tokens its request may still
  take.
- `TT_MODEL_CLASS_OVERRIDES="TTHYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm_topup:HYV4EngineTopUp"`
  selects the adapter that also reuses the lower half of a stored
  conversation's last frame (a pool copy instead of a prefill pass); vLLM's
  `cached_tokens` does not count those tokens.
- Stop with one SIGTERM and wait: the engine process releases the model's traces
  and closes the mesh.

## The serving loop as the scheduler

The serving loop of Hy4-preview is the plugin's own:
[`vllm_tt_plugin/hy4/`](../src/vllm_tt_plugin/hy4/) holds the scheduler, the
policy, the books of the KV store, the prompt side, the standalone
OpenAI-compatible server and the trace simulators. tt-metal holds the model: the
device steps, behind the engine interface of
[HY4_SERVING_INTERFACE.md](HY4_SERVING_INTERFACE.md).

Under `vllm serve` the model class is that engine,
`models.experimental.hy4_preview.fused.serve.generator_vllm_board:HYV4BoardEngine`,
which declares `device_step_engine`
([model-scheduled serving](MODEL_EXECUTION.md#model-scheduled-serving)). The
plugin's runner wraps it in `hy4.vllm_loop.ServingLoop`, which holds the loop's
`Scheduler` and turns it one iteration per engine step. The loop owns what the
table above gives to vLLM: its KV store with prefix reuse on the prefill grid
(512 positions) and copies for forked conversations, the choice between a
prefill pass and a decode pass, the order of the prefill queue, the rows of
verify blocks, the requests left without a row while short answers decode, and
the decode pass it queues ahead of the host. There is one copy of each rule,
here: the standalone server
(`python -m vllm_tt_plugin.hy4.server`, the form of record of the measurements),
the simulators and `vllm serve` run the same `Scheduler` and the same `policy`
functions, and tt-metal's old module names re-export them.

Select it with `TT_MODEL_CLASS_OVERRIDES="TTHYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm_board:HYV4BoardEngine"`
(tt-metal's `serve_vllm.sh` with `HY4_VLLM_CLASS=sched`) and launch without
the KV, prefix-cache, chunking, sampling and speculative settings:

```bash
export HY4_VLLM_MODEL_ARGS='{"layers": 78, "check_every": 512, "draft_steps": 2, "shard_tables": true,
    "shared_layers": [1, 2, ..., 45], "spin_wait": true, "prefill_grid": 512}'
export HY4_VLLM_SERVE='{"policy": "guard", "policy_k": 256, "max_wait_s": 7, "queue": "sjf", "prefill_cap": 8,
    "block_max": 4, "block_rule": "short", "park_rows": 5, "park_short": 256, "park_max_s": 2.0}'
export HY4_VLLM_ADMIN_PORT=8001 HY4_VLLM_OUT=/path/to/records
# HY4_VLLM_MODEL_ARGS is the engine's (read in tt-metal); the other three are the loop's (read here).
vllm serve /path/to/Hy4-preview --served-model-name tencent/Hy4-preview \
  --max-num-seqs 64 --max-model-len 1048576 --no-async-scheduling \
  --tokenizer-mode hy4_incremental \
  --override-generation-config '{"temperature": 0.0, "max_new_tokens": null}' \
  --additional-config '{"tt": {"trace_mode": "decode_only", "trace_region_size": 268435456,
      "l1_small_size": 32768, "dispatch_core_axis": "col", "enable_model_warmup": false}}'
```

- `--max-num-seqs` is the number of requests the loop holds at once, not the
  rows of a pass: the loop queues, prefills and binds them itself.
- Every request is answered with the model's own greedy tokens: the loop reads
  a request's tokens, its output limit and its end token, and none of its
  sampling settings. A request with `logprobs` / `top_logprobs`,
  `logprob_token_ids`, `prompt_logprobs`, structured output, `logit_bias`,
  `bad_words`, `allowed_token_ids`, `min_tokens`, a penalty or `n > 1` gets a
  400 that names the parameter. A `temperature`, `top_p`, `top_k`, `min_p` or
  `seed` is accepted and not applied, because clients commonly send a
  temperature; the response does not say so, and the server's log names each such
  parameter once, the first time a sampled request carries it
  ([MODEL_CAPABILITIES.md](MODEL_CAPABILITIES.md#requests-of-a-model-without-logits)).
- `--tokenizer-mode hy4_incremental` is registered by the plugin's entry point
  (`hy4/vllm_renderer.py`):
  vLLM's renderer with the tokenising of a rendered chat taken from the stored
  prompt of the same conversation, so that only the new turns are tokenised.
  The ids are the tokenizer's own. Without it vLLM tokenises every prompt whole.
- `HY4_VLLM_ADMIN_PORT` serves the loop's `/stats`, `/health` and `/admin/*`
  (policy, block width, park rule, store) from the engine process;
  `prompt_tokens_details.cached_tokens` is what the loop's store reused.
- The limits below do not apply to this adapter, except the length of a
  conversation and `--data-parallel-size 1`.

## Limits

- A request's prompt and output together hold at most 1,048,576 positions
  (`--max-model-len`; a launch may set less, and the workbench shrinks with it).
  The pool holds every conversation, stored ones included: 314 frames are
  2,572,288 positions, about two and a half conversations of full length.
- `--data-parallel-size 1` only; at most 8 running requests (`--max-num-seqs`).
- Two running requests that share a full frame decode in separate passes of a
  step (the decode step takes a frame in one row's table only).
- A prompt that continues a stored conversation is prefilled again from the last
  full frame (8,192 positions), or from its middle with the top-up adapter, not
  from where the stored conversation ended.
- A request needs one of the 8 running slots before its first prefill chunk:
  nothing is prefilled ahead for a queued request.
