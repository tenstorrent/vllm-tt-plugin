# Hy4-preview on a Blackhole Galaxy

`tencent/Hy4-preview` (architecture `HYV4ForCausalLM`) is served by tt-metal's
`models.experimental.hy4_preview` on the 32 chips of one Blackhole Galaxy: a
prefill stack that writes up to 4,096 prompt tokens of one request per pass, a
pool of KV frames of 8,192 positions, and a fused decode step of 8 rows that
reads and appends pool frames through per-row frame tables. It runs without
prefill-decode disaggregation: both paths are resident on the one mesh, and a
step is either prefill or decode.

vLLM 0.33 carries the checkpoint's `hy_v4` config, its reasoning parser and its
tool-call parser. Two tt-metal classes serve the model, and the plugin registers
the first under `TTHYV4ForCausalLM`:

| Class (`models.experimental.hy4_preview.fused.serve.`) | Who schedules the device | Selected by |
|---|---|---|
| `generator_vllm_board:HYV4BoardEngine` | the plugin's serving loop ([below](#the-serving-loop-as-the-scheduler)): the form the published figures were measured in | default: a launch that sets no `TT_MODEL_CLASS_OVERRIDES` |
| `generator_vllm_engine:HYV4EngineForCausalLM` | vLLM's scheduler, with vLLM's KV blocks as the pool frames (the next two sections and [Limits](#limits)) | `TT_MODEL_CLASS_OVERRIDES="TTHYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm_engine:HYV4EngineForCausalLM"` |

The two take different launch arguments; each section below gives its own. The
first launch below is the older adapter's and needs its override in the
environment. tt-metal's `fused/serve/serve_vllm.sh` sets an override for every
value of its `HY4_VLLM_CLASS` (`sched`: the board engine; `engine`, that
script's own default: the older adapter).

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

It is the class the plugin registers for `TTHYV4ForCausalLM`, so a launch needs
no `TT_MODEL_CLASS_OVERRIDES` for it (tt-metal's `serve_vllm.sh` with
`HY4_VLLM_CLASS=sched` sets the same class explicitly). Launch without the KV,
prefix-cache, chunking, sampling and speculative settings:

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

## What to expect from the scheduler

What the serving loop does to a request's waits, as bounds read off
`hy4/scheduler.py` and `hy4/policy.py`. The settings are the serving form's
(`HY4_VLLM_SERVE` above); every name in `code` is a `ServeConfig` field that
`HY4_VLLM_SERVE` sets.

### Room in the store, and a request without `max_tokens`

A request is admitted when the store has frames for its prompt and its output
limit together, `ceil((prompt + limit) / 8192)` frames, and it holds them until
it ends. The frames are not grown while it decodes.

- **A request that names no limit.** vLLM gives a chat completion without
  `max_tokens` what the context leaves, `--max-model-len` minus the prompt
  (a `/v1/completions` request without it gets vLLM's own default of 16
  tokens). That would reserve a whole conversation
  (128 frames of the pool's 314 at 1,048,576 positions) whatever the prompt.
  The loop serves such a request with `default_max_new` output tokens instead:
  65,536, which is 8 frames. The client sees the answer end with
  `finish_reason: "length"` after 65,536 completion tokens, unless the model's
  end token or a stop condition ends it earlier. A request that wants more names
  its `max_tokens` (or `max_completion_tokens`); a named limit below what the
  context leaves is served as it is. A named limit at or above what the context
  leaves reaches the loop as the same number as no limit (vLLM cuts it to that)
  and gets the default too. `"default_max_new": 0` turns the default off. The
  standalone server has its own default for a request without `max_tokens`,
  1,024 tokens, and does not read this field.
- **A request that does not fit now** waits, and the requests behind it are
  tried: one that fits is admitted past it. Idle stored conversations are
  evicted for a request, least recently used first; conversations of requests
  in flight are not. Once a waiting request has waited `max_wait_s` (7 s),
  nothing is admitted past it, so the frames that requests in flight give back
  go to it. Its wait is then bounded by the requests that were in flight when
  it came of age: it is admitted when enough of them have ended.
- **A request that can never fit**, more frames than the pool has or more than
  the 128 of one conversation, is refused with an error when it arrives.
- `--override-generation-config '{"max_new_tokens": N}'` is not the way to set
  the default: vLLM 0.33 applies that number as a ceiling to every request,
  also to one that names a larger `max_tokens`.

Reserving a small number of frames and growing a conversation while it decodes
is not built. It needs a frame allocation that can fail in the middle of an
answer (and then a rule for which request waits or ends), a table write at
every frame a row crosses, the pass queued ahead held back at a frame's end,
and on the model's side a row's table that can be extended after admission.

### The prefill queue: who gets the next pass

One request is prefilled at a time, one pass of up to 4,096 tokens per turn of
the loop. `queue` orders the requests that still need passes: `sjf` gives the
next pass to the request with the least work left to its last token, its
passes left and its output limit together (a pass counts as 37 output tokens).
The limit in that sum is the one the request is served with, so a request
without `max_tokens` counts with `default_max_new`, not with the rest of the
context.

A request that has been in the queue for `max_wait_s` (7 s) since its
admission goes before every younger request, the oldest first, whatever the
order. Without this, `sjf` and `srpt` give a long prompt no pass for as long as
shorter jobs keep arriving. With it the queue is shortest-job-first for 7 s and
first-come-first-served from then on: a long prompt that has come of age keeps
the workbench until it is prefilled, and the short prompts that arrive
meanwhile wait behind it.

### Prefill against decode: the worst cases

Every pass uses the whole device, so a prefill pass stalls every decoding row
for its length. Three rules decide which pass runs (`hy4/policy.py`):

- `guard`: a prefill pass runs whenever a request waits for one, unless an
  answer with an output limit of at most `policy_k` (256) tokens is decoding;
  it runs anyway once the oldest waiting request has waited `max_wait_s` (7 s).
- The cap: at most `prefill_cap` (8) prefill passes in a row **while any row
  can decode**, that is while a request is bound to a decode row or prefilled
  and waiting for one. When nothing can decode there is nobody to stall and
  no cap: a prompt of 500K tokens then runs its 123 passes back to back.
- The park rule: while an answer of at most `park_short` (256) tokens decodes
  and more than `park_rows` (5) requests are in decode, the longest answers
  beyond 5 that have had their first token get no row of the pass, for at most
  `park_max_s` (2 s) at a time.

The bounds below follow from those rules. `P` is the time of one prefill pass
with its store copies, `D` the time of one decode pass; the last column is for
`P` = 0.9 s (a full pass of 4,096 tokens at 78 layers) and `D` = 0.03 s.

| What waits | Bound | Serving form |
|---|---|---|
| A decoding row, for its next pass, while requests are prefilled | `prefill_cap * P` | 7.2 s |
| ... and again after ONE decode pass, for as long as the guard lets prefill run (no short answer decodes, or a waiting request is 7 s old) and the queue has work: one decode pass per `prefill_cap * P + D` | rate, not a single gap | 1 pass per 7.2 s |
| The oldest request of the prefill queue, for its first pass, while a short answer decodes | `max_wait_s + max(P, D) + D` | 7.9 s |
| Any request of the prefill queue, for its first pass | the line above, plus the passes still owed to the requests admitted before it: `passes * (P + D / prefill_cap)` | |
| A parked answer, between two tokens | `park_max_s + 2 * D`; with prefill passes before the decode pass that brings it back, up to `park_max_s + prefill_cap * P + 2 * D` | 2.1 s; 9.3 s |
| A parked answer, between two such stretches | it keeps a row for at least `park_max_s` | 2 s |

- The stall at the cap is not a one-off. A fresh prompt of 500K tokens that
  arrives while only long answers decode is 123 passes: those answers get one
  decode pass per 7.2 s for about 110 s. The guard protects answers of up to
  256 tokens, and those for 7 s.
- The 7 s of the guard are counted from the admission of the oldest request in
  the prefill queue, and the pass that then runs goes to that request (the
  queue's aging above), so the bound is on the request that waited.
- A parked answer is in decode and bound: it is not prefilled again, and it has
  its row back in the first decode pass the loop lays out after 2 s, or as soon
  as no short answer decodes. With short answers arriving all the time, a long
  answer in a crowded pass alternates stretches of up to 2 s without tokens
  and at least 2 s with them.
- `"park_rows": 0` turns the park rule off; a smaller `prefill_cap` or a
  larger `max_wait_s` trades prefill waits for decode stalls. On the admin
  port, `POST /admin/policy` changes the policy, its `k`, `max_wait_s` and the
  queue's order while serving, and `POST /admin/model` the park rule;
  `prefill_cap` is the launch's.

### Waiting for a decode row

A pass has 8 rows and the loop binds at most 8 requests to them. A prefilled
request is bound in the next decode pass when one of the 8 places is free
(before any further prefill pass). When all 8 are taken it waits, first come
first served, until a bound request **ends**: at its limit, on a stop, or by a
cancel. In the serving form a request keeps its place to the end of its answer
(`row_quantum` 0, `first_burst` 0), and a parked request keeps its place while
it is parked. So with more than 8 requests prefilled at once:

| What waits | Bound |
|---|---|
| A prefilled request, for a row, while 8 requests are bound | the shortest answer still to come among the 8: its remaining tokens (at most its limit) at one or more tokens a pass, `remaining * D`, plus the stalls of the section above. Seconds behind short answers; minutes behind eight long ones |
| The same, while fewer than 8 are bound | one pass: `max(P, D)` |

With at most 8 requests in flight, as with 8 users who each wait for their
answer, nobody waits for a row. Two switches trade the wait, both off in the
serving form because every hand-over is a table write, the loop queues no
decode pass ahead while a request waits for a hand-over, and more answers are
part-way through at any moment:

- `row_quantum` = q > 0: when all rows are taken and a request waits, the
  requests that held a row longest hand theirs over every q passes (one table
  write a round) and wait in turn.
- `first_burst` = b > 0: a new request gets its first b tokens at once, then
  the rows stay with the oldest requests; `short_first` = n puts requests with
  at most n tokens left before the long ones.

A waiting request does not take the place of a parked one. A parked request
holds one of the 8 places, not a row of the pass, so that would mean more
places than rows: when the short answers end, every parked request has its row
back in the same pass, and with nine requests and eight rows one of them would
be in decode without a row and without the park rule's 2 s limit. That needs a
hand-over rule of its own and is not built.

### What vLLM's metrics show

vLLM hands every request to the loop when it arrives (up to `--max-num-seqs`)
and lists it as running from then on. The plugin's scheduler reports the
loop's state to vLLM's `/metrics` instead:

- `vllm:num_requests_waiting` counts the requests that have not had their
  first device pass: they wait for room in the store or for their first
  prefill pass. `vllm:num_requests_running` counts the others that have not
  ended; it can exceed the 8 rows, because a request between two prefill
  passes, waiting for a row, or parked is among them.
- `vllm:request_queue_time_seconds` is the time from a request's arrival to
  its first device pass, and `vllm:request_prefill_time_seconds` the time from
  there to its first token.
- `vllm:prefix_cache_queries` and `vllm:prefix_cache_hits` count, per admitted
  request, its prompt tokens and the tokens the loop's store reused: the same
  number as `prompt_tokens_details.cached_tokens` in the response.
- `vllm:kv_cache_usage_perc` stays 0. The store's frames, the three queues
  (`hy4_serve_requests_waiting_kv`, `_waiting_prefill`, `_waiting_row`), the
  rows bound and the evictions are on the admin port's `/metrics` and `/stats`.

### When the loop fails

If a pass raises (a device call that does not come back within
`TT_METAL_OPERATION_TIMEOUT_SECONDS`, or a pass the loop cannot explain and
stops itself on), nothing is served from that state. The loop ends the
requests in flight with an error, and the engine ends:

1. the engine process releases the model and closes the mesh, on the thread
   that owns the device (the same steps as after a SIGTERM; `stats_final.json`
   is written);
2. only then vLLM is told. Its API server answers the requests in flight with
   HTTP 500, `/health` stops answering 200 (503, then the port closes), and
   both processes exit by themselves within seconds.

A supervisor that restarts the launch on exit gets a fresh server; nothing has
to be killed. The order in step 1 and 2 is deliberate: vLLM's API server sends
its engine process a SIGTERM about a second after it learns of the death, and a
process that still had the mesh open then would leave the board wedged. During
step 1 (the time the model's release and the mesh's close take) the launch
still answers `/health` with 200 and serves nothing.

If the release itself fails, the mesh may still be open and the engine is not
ended: every request is answered with an error, the log says so, and one
SIGTERM stops the launch the ordinary way. The standalone server keeps its own
behaviour in every case: errors and `/health` 503 until it is stopped.

## More conversations than the pool holds

Without a tier, a conversation that has to leave the pool loses its rows and is
prefilled again when it returns. With the KV tiers it is kept instead:

- the **host tier**: host memory behind the pool, pinned for the chips in 1 GiB
  huge pages. The chips push a leaving conversation's frames there and pull them
  back when it returns (about 5 ms a frame of 8,192 positions over the 32 chips).
  The loop runs these moves in slices of whole frames between passes, so a
  decoding row waits at most `host_slice_s` (one frame by default) for them; a
  conversation that came back keeps its unchanged frames in the host tier (its
  clean prefix), and its next eviction pushes only what changed.
- the **disk tier** behind it: host threads copy parked conversations from host
  memory to one file (spill) and back (load); no chip takes part. Spills run
  behind (the least recently used parked conversations, ahead of need), so the
  host tier usually frees room by giving up a copy that is also on disk. A
  request for a conversation on disk only waits for its load without holding
  the admission line, then pulls it back as from the host tier. Every part is
  checked against a checksum on load; a failed load is prefilled again.
- A fork from a parked conversation pulls the shared start from its host frames.
  Write-behind (`pool_clean_tokens`) keeps the least recently used idle
  conversations clean in the host tier, so that most evictions need no push.

### Flags

The model's arguments (`HY4_VLLM_MODEL_ARGS`; `--engine-arg` of the standalone
server; read in tt-metal):

| Argument | Env | Meaning |
|---|---|---|
| `host_frames` | `HY4_HOST_FRAMES` | frames of the host tier (0: none). Rounded up to whole regions |
| `disk_frames` | `HY4_DISK_FRAMES` | frames of the disk tier (0: none; needs `host_frames`) |
| `disk_dir` | `HY4_DISK_DIR` | the disk tier's directory |
| `disk_workers` | `HY4_DISK_WORKERS` | load threads (8); spills use half as many |
| `disk_direct` | `HY4_DISK_DIRECT` | `O_DIRECT` when the file system allows it (true) |

The loop's settings (`HY4_VLLM_SERVE`; `--set` of the standalone server;
`ServeConfig` fields):

| Field | Default | Meaning |
|---|---|---|
| `host_slice_s` | 0.006 | tier moves a turn before a decode pass while a row is bound (0: every move whole) |
| `host_slice_prefill_s` | 0.060 | the same before a prefill pass, and the slice of write-behind on an idle device |
| `host_slice_idle_s` | 0.25 | tier moves a turn while no row is bound |
| `host_retain` | true | keep a returned conversation's clean prefix in the host tier |
| `pool_clean_tokens` | 393216 | write-behind target (48 frames; 0: off) |
| `host_low_tokens` | 0 | spill-behind mark (0: the store's default, an eighth of the host tier, at least 32 frames, at most half) |
| `disk_jobs` | 2 | spills at a time (loads are not counted) |
| `disk_retain` | true | keep the disk copy of a conversation that came back; its next spill writes only what changed |
| `tier_patience_s` | 30 | how long a request waits for a tier (a spill that makes host room) before the lossy way is taken |

```bash
export HY4_VLLM_MODEL_ARGS='{..., "host_frames": 284, "disk_frames": 2000, "disk_dir": "/path/to/kv_disk"}'
export HY4_VLLM_SERVE='{..., "host_slice_s": 0.006}'
# the standalone server through tt-metal's launch script:
serve_engine_board.sh <log> 18760 <the form's arguments> --engine-arg host_frames=284 \
    --engine-arg disk_frames=2000 --engine-arg disk_dir=/path/to/kv_disk --set host_slice_s=0.006
```

### Sizing

A frame of the serving form (the draft layer's slot included) is 14,968,832
bytes a chip, 479 MB over the 32 chips, in host memory and on disk alike. A
region is one 1 GiB huge page a chip and holds 71 frames (72 without the draft
layer); every chip pins the same number of regions, at most 16 (a chip has 16
outbound PCIe windows):

| Regions a chip | Host memory | Host frames | Positions |
|---|---|---|---|
| 1 | 32 GiB | 71 | 0.58 M |
| 2 | 64 GiB | 142 | 1.16 M |
| 4 | 128 GiB | 284 | 2.33 M |
| 7 | 224 GiB | 497 | 4.07 M |
| 16 | 512 GiB | 1,136 | 9.31 M |

**With a disk tier, give the host tier at least twice the longest
conversation** (256 frames at 1,048,576 positions: 4 regions a chip). A
returning conversation's own host copy and the rows of the conversations it
pushes out of the pool must fit in the host tier together; when they cannot,
those victims lose their rows at once (counted as `overflow`) rather than wait
for a spill that cannot make the room. The model logs a warning at launch when a
disk tier stands behind a smaller host tier.

The disk tier needs 479 MB a frame (2,000 frames: 958 GB, 16.4 M positions); the
file is sparse, and only frames that were written take blocks.

### Before the launch

- **Huge pages.** The host tier takes free 1 GiB huge pages, 32 a region (one a
  chip): `/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages` must count
  at least `32 x regions`. Raising the pool
  (`echo N > .../nr_hugepages`) needs root and may fail on a fragmented host;
  the launch does not do it.
- **Checks before the build.** The model refuses to build (within seconds,
  before the many minutes of the build) when the regions exceed 16, when fewer
  huge pages are free than the plan needs (the message names the shortfall),
  and when the disk directory cannot be made, is not writable, is in use by
  another server (its `LOCK`), or its file system has less room than the tier
  (`HY4_DISK_OVERCOMMIT=1` skips the room).
- **The disk directory** holds `LOCK` (held for the server's life, never
  removed), `stamp.json` (the model, the frame layout and the code that wrote
  the file) and `frames.bin`. A clean stop removes `frames.bin` and
  `stamp.json`. A killed server leaves both, with real blocks for every frame
  it wrote; the next start in the same directory reports and removes the file
  unread. Nothing removes the file of a directory that is never used again.
  A file is never read by another process: the tier does not outlive the
  server.

### What `/stats` and `/metrics` show

`/stats` (the admin port's under `vllm serve`) has a block `tiers`:

- `host`: `capacity_tokens`, `used_tokens`, `conversations` (parked),
  `clean_prefix_tokens` (positions of conversations in the pool that the host
  tier also holds), `overflow`, `overflow_tokens`;
- `disk`: `capacity_tokens`, `used_tokens`, `conversations` (on disk only),
  `state` (`on`, `none`, `off: <error>` after three failed spills in a row),
  `jobs` (in flight), `mode` (`direct`, `buffered`), `bytes_written`,
  `bytes_read`, `aborted`, `full`;
- `moves`: `pushed_frames`, `pulled_frames`, `push_s`, `pull_s` (device time),
  `jobs_queued`, `jobs_urgent`, `aborted`, `walk_host_move` (passes the host
  wrote instead of queueing them ahead, because of tier work);
- `tier_stall_ms`, `tier_stall_prefill_ms`: device time of tier moves before a
  decode (prefill) pass while a row was bound, as a histogram and its maximum;
  `restore_ms`: per restored request, its grant to its first place in the
  prefill queue or among the ready ones; `return_gap_s`: per returning
  conversation, the time since its last request ended, by the tier it was found
  in (`pool`, `host`, `disk`, `lost`);
- `waits`: `tier` (waits for a spill or for victims' pushes), `io` (for a load),
  `patience` (requests that ran out of `tier_patience_s`).

The store's own counters are under `store` (`host_parks`, `host_restores`,
`disk_spills`, `disk_loads`, `evicted_tokens`, `reprefill_tokens`,
`host_overflow`, ...). `/metrics` adds the gauges
`hy4_serve_host_used_tokens`, `hy4_serve_disk_used_tokens`,
`hy4_serve_tier_jobs` and the counters `hy4_serve_kv_host_parks_total`,
`hy4_serve_kv_host_restores_total`, `hy4_serve_kv_disk_spills_total`,
`hy4_serve_kv_disk_loads_total`, `hy4_serve_kv_reprefill_tokens_total`,
`hy4_serve_kv_lost_tokens_total` (positions given up), `hy4_serve_kv_host_overflow_total`
and `hy4_serve_tier_move_seconds_total`. `summarize.py` and `analyze_run.py`
print one paragraph a run of the same figures (`hy4/tier_stats.py`).

## Limits

- A request's prompt and output together hold at most 1,048,576 positions
  (`--max-model-len`; a launch may set less, and the workbench shrinks with it).
  Without the KV tiers the pool holds every conversation, stored ones included:
  314 frames are 2,572,288 positions, about two and a half conversations of
  full length ([More conversations than the pool holds](#more-conversations-than-the-pool-holds)).
- `--data-parallel-size 1` only; at most 8 running requests (`--max-num-seqs`).
- Two running requests that share a full frame decode in separate passes of a
  step (the decode step takes a frame in one row's table only).
- A prompt that continues a stored conversation is prefilled again from the last
  full frame (8,192 positions), or from its middle with the top-up adapter, not
  from where the stored conversation ended.
- A request needs one of the 8 running slots before its first prefill chunk:
  nothing is prefilled ahead for a queued request.
