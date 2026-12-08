# Hy4-preview: the line between the plugin and the model

The plugin owns the **serving loop** of `tencent/Hy4-preview`: every decision about
what the device runs next. tt-metal owns the **model**: what a device step does.
This page is the contract between the two. It is implemented on the plugin's side
by [`vllm_tt_plugin/hy4/`](../src/vllm_tt_plugin/hy4/) and on the model's side by
tt-metal's `models/experimental/hy4_preview/fused/serve/board_engine.py`
(`BoardEngine`, and `generator_vllm_board.py` `HYV4BoardEngine` for `vllm serve`).

```
 vLLM            HTTP, chat template, tokenizer, parsers, streaming, a request's stop conditions and life cycle
   |  arrivals, departures  ->  tokens per request            (docs/MODEL_EXECUTION.md "Model-scheduled serving")
 plugin          hy4/vllm_loop.py   ServingLoop: one Scheduler.turn() per engine step
                 hy4/server.py      the same Scheduler behind the standalone OpenAI server (the form of record)
                 hy4/scheduler.py   admission, prefix reuse on the prefill grid, the prefill queue, the rows,
                                    verify blocks, the park rule, the pass queued ahead
                 hy4/policy.py      guard / sjf / the cap on consecutive prefill passes, deal_rows, park_rows
                 hy4/store.py       the books of the paged KV store: frames, conversations, eviction, prefix index
                 hy4/config.py      ServeConfig
                 hy4/prompt.py, hy4/vllm_renderer.py   the chat template and the incremental tokenising
   |  the engine: the steps below
 tt-metal        BoardEngine -> PrefillDecodeModel: the prefill stack(s) in a workbench, the fused decode model
                 on a pool of frames, the table tensors, the walk on the device, the kernels
```

## What is on which side

| The plugin decides | The model does |
|---|---|
| which request is admitted, which conversation of the store it continues, what is evicted | holds the frames it is told to hold: it never sees a conversation, only frame numbers |
| where a prefill restarts (the grid) and which request gets the next prefill pass | runs one prefill pass over given positions; chooses the prefill **stack** for a pass by its size (the short stack) |
| prefill pass or decode pass next (the policy, the cap) | runs the pass |
| which requests hold rows, how many rows each (verify blocks), who is parked | runs the rows it is given; makes the drafts inside the pass |
| whether the next decode pass may be queued ahead | queues it behind the read (the walk), reports whether it did |
| a request's limit and end token | nothing: an engine has no request |

Nothing on the model's side chooses between steps, and nothing on the plugin's
side touches a tensor. tt-metal keeps no second copy of a rule: the modules that
used to hold the loop there (`fused/serve/policy.py`, `scheduler.py`, `config.py`,
`engine.py`, `prompt.py`, `server.py`, the simulators, `kv_store/manager.py`) are
re-exports of the plugin's modules under their old names (tt-metal's
`fused/serve/_plugin.py`), so the standalone server and the simulators run this
code whichever name they import.

## The engine

One object, built on the thread that owns the device. **Every call below is made
by that thread, is synchronous, and uses the whole mesh**: nothing else runs on
the device until it returns. The types are in
[`hy4/engine.py`](../src/vllm_tt_plugin/hy4/engine.py) (`Engine`, `Block`,
`BlockResult`); `EmulatedEngine` there is the same contract without a device.

### The store's numbers

The loop keeps its books in the device's units; an engine must have this layout.
tt-metal holds them against its own address arithmetic
(`fused/serve/tests/test_plugin_split.py`).

| Name (`hy4/store.py`) | Value | Meaning |
|---|---|---|
| `FRAME_TOKENS` | 8,192 | positions of one frame; a conversation's positions `[k * 8192, (k + 1) * 8192)` are in its k-th frame |
| `PERIOD` | 4,096 | positions of one stripe period; the default prefill grid and the size of a prefill pass (`chunk`) |
| `TABLE_FRAMES` | 128 | frames one decode row's table holds |
| `UNMAPPED` | `0xFFFFFFFF` | table entry of a frame a conversation does not have |
| `LAYER_BANK_BYTES` | 22,528 | bytes of one layer slot of a frame in a DRAM bank of the widest pool tensor (the latent rows: one 32-row shard of 704 B rows) |
| `FRAME_BANK_BYTES` | 1,757,184 | bytes of one frame of the 78 layers in such a bank. A table entry is a frame's byte offset in a bank as uint32, which bounds an emulated pool at 2,445 frames (`scheduler.max_pool_frames()`). A model built with drafts keeps the draft layer's cache in one more layer slot of every frame (79 slots, 1,779,712 B): its pool is bounded at 2,414 frames (`max_pool_frames(draft_layer=True)`, what the loop takes for an emulated engine with verify blocks). An engine on the device reports its own `pool_frames` |

### Required

| Member | Contract |
|---|---|
| `rows: int` | decode rows of a pass (8) |
| `chunk: int` | tokens of the longest prefill pass (4,096) |
| `busy_s: dict`, `count: dict`, `frames_copied: int` | seconds and calls by operation kind, for `/stats`; the loop subtracts `sum(busy_s.values())` to time itself |
| `copy_in(pairs)` | `(pool frame, workbench frame)` pairs: the stored prefix of the conversation that is prefilled next |
| `prefill_pass(start, end, ids)` | one pass in the workbench: tokens `ids[start:end]` at positions `[start, end)`, `start % grid == 0`, `0 < end - start <= chunk`; rows `[0, start)` are in the workbench |
| `copy_out(pairs)` | `(workbench frame, pool frame)` pairs: the frames the passes wrote |
| `copy_pool(pairs)` | `(pool frame, pool frame)` pairs: the shared start of a forked conversation |
| `write_tables(tables)` | `tables["frames"]`: per decode row its conversation's pool frames in order (an unbound row: none). With verify blocks also `tables["frames_by_row"]` (every row of a block has its conversation's frames) and `tables["blocks"]` (binding slot -> its rows). The engine makes the device's tables; it may skip a write that changes nothing |
| `decode_pass(steps)` | `steps`: `(row, input token id, position)` per active row. Returns each step's next token id, in order. The pass appends the KV row of `position` through the row's table |
| `close()` | release the model; the same thread. Under `vllm serve` the mesh itself is the plugin's to close |

### Optional (the loop asks with `getattr` / `hasattr` and serves without each)

| Member | Contract |
|---|---|
| `pool_frames: int` | frames the pool has; absent: the loop sizes an emulated store from `ServeConfig.kv_tokens` |
| `bench_frames: int` | frames of the workbench (logged) |
| `max_context: int` | positions one conversation may hold (prompt + output) |
| `grid: int`, `set_grid(grid)` | where a prefill pass may start (a divisor of `chunk`, a multiple of 32; 512 in the serving form). `set_grid` is called on a cleared store only |
| `max_block: int`, `decode_blocks(blocks, ahead=False)`, `pass_cost(live_rows)` | verify blocks. `blocks`: one `Block` per conversation of the pass (`rows`, `token`, `position`, `drafts`, `want`, `start`, `last`); returns one `BlockResult` (`accepted`, `tokens`, `drafts`) per block, in order: `tokens` are the `accepted + 1` tokens the pass commits. `pass_cost`: seconds of a pass with that many rows in use, what the loop weighs a further row against |
| `walk: bool`, `in_flight: bool`, `drop_flight()`, `walk_stats()`, `ahead_refused` | the walk on the device. `decode_blocks(blocks, ahead=f)`: `f` is a zero-argument function the engine calls **behind the pass's read**; if it is true the engine queues the next decode pass ahead and `in_flight` becomes true. While `in_flight`, the loop's next device call is `decode_blocks` again (the pass as it was queued) or `drop_flight()` (it ran for nobody). `ahead_refused`: why the engine did not queue ahead although asked |
| `work_area_built`, `work_area(when)` | the model's allocator books: what the build found, and the books read again (`when`: `"asked"` or `"shutdown"`; no device program). Shown by `/stats` as `work_area` |
| `model_switch(query) -> dict or None` | the model's own switches behind `POST /admin/model` (whatever is not the loop's `park_rows`, `prefill_grid`, `reasoning_split`): a mapping of strings in, what is in force out; `None`: no model on a device |
| `host_frames: int`, `host_push(pairs)`, `host_pull(pairs)` | the host tier: frames of host memory behind the pool, read and written by the chips. `host_push`: `(pool frame, host frame)` pairs, frames of a conversation that leaves the pool (or, written behind, one that stays); `host_pull`: `(host frame, pool frame)` pairs, frames of one that comes back (or the shared start of a fork, read from the host frames of the parked conversation it forks). Both copy: the source stays as it was. The loop calls them with a slice of a job's pairs (whole frames) between two passes, within a budget of device time a pass (`host_slice_s`, `host_slice_prefill_s`, `host_slice_idle_s`), and measures them in `busy_s["host"]`. Device calls like the others |
| `host_cost(frames, pull) -> float` | the engine's estimate, in seconds, of a push (`pull` false) or pull of that many frames: what the loop sizes its slices by (without it: the configuration's `host_move_s` + `host_push_per_frame_s` / `host_pull_per_frame_s` a frame). `BoardEngine` learns a fixed and a per-frame part from its own calls |
| `host_same(pairs)` | `(pool frame, host frame)` pairs the store frees while it keeps their rows only in those host frames (a clean prefix of a conversation that was pulled back and did not write them): an engine whose model can compare frames (the scripted pool) asserts that the two hold the same rows. The loop hands it to the store as `on_clean` |
| `disk_frames: int`, `disk_start(kind, pairs) -> ticket`, `disk_poll()`, `disk_abort(ticket)`, `disk_notify(fn)` | the disk tier behind the host tier (needs `host_frames`): host threads copy host frames to disk frames and back, no chip takes part. `disk_start("spill", [(host frame, disk frame)])` / `disk_start("load", [(disk frame, host frame)])` returns a ticket at once and raises on a pair that cannot be (a books error: the loop ends). `disk_poll()`: `[(ticket, None or error text)]` ended since the last call, never blocks. `disk_abort(ticket)`: the job's parts that have not started are skipped; the ticket still ends. `disk_notify(fn)`: `fn()` is called from any thread when a job ends (the loop wakes then) |
| `disk_stats() -> dict` | the disk tier's own figures (`mode`: `direct` / `buffered`, `bytes_written`, `bytes_read`, ...), shown by `/stats` in `tiers.disk` (without it: `mode` "emulated", the byte counts 0) |
| `last: dict`, `late_s`, `rows_in_passes`, `block_rows`, `accepted`, `clock`, `probes`, `probe_summary()`, `probe_every`, `probe_replays` | measurements shown by `/stats` |

### Construction

- Standalone: `python -m vllm_tt_plugin.hy4.server --engine board [--engine-class module:Class]`
  calls `Class.open(**engine arguments)` in its main thread and `close()` there.
  The default class is tt-metal's `BoardEngine`. tt-metal's old command,
  `python -m models.experimental.hy4_preview.fused.serve.server`, is the same program.
- `vllm serve`: the model class declares
  `model_capabilities["device_step_engine"] = True`
  ([MODEL_CAPABILITIES.md](MODEL_CAPABILITIES.md)) and its
  `initialize_vllm_model(hf_config, mesh_device, max_batch_size, max_seq_len, ...)`
  returns the built engine on the mesh the plugin opened. The plugin's runner
  wraps it in `hy4.vllm_loop.ServingLoop`.
- The KV tiers are the model's arguments (`host_frames`, `disk_frames`,
  `disk_dir`, `disk_workers`, `disk_direct`); the engine reports what it built
  as `host_frames` / `disk_frames`, and the loop sizes its store's tiers by
  them. The model checks the free huge pages and the disk directory before it
  builds anything ([hy4-preview.md](hy4-preview.md#more-conversations-than-the-pool-holds)).

## What the loop promises an engine

- One thread makes every call, in the loop's order; no two calls overlap.
- `write_tables` is called before the first pass that uses a changed binding or
  layout, and only then.
- While `in_flight`, no copy, prefill pass or table write is issued: the next
  call is `decode_blocks` or `drop_flight`.
- A frame handed to `copy_out` / `copy_pool` as a destination belongs to no bound
  row at that time; a row's frames are not given to another conversation while
  the row is bound.
- Every policy runs with a cap on consecutive prefill passes
  (`ServeConfig.prefill_cap`) that holds while any row can decode: a request
  is bound to a row, or prefilled and waiting for one. When nothing can decode,
  prefill passes run back to back as long as the queue has work.
  `prefill_first` is refused off the mock.
- The loop reads no model state except through the members above.
- No row that is live in a pass has a table that names a frame a host tier move
  writes, and no tier move runs while a pass is in flight. A conversation with a
  push or pull in flight is bound to no row; a request whose rows are being
  pulled back waits in the state `restore` and joins the prefill queue (or the
  ready ones) when its pull is done.
- A victim's pool frames stay its own until its push is done (two-phase
  eviction): a frame a push still reads is never handed to anyone else.
- A host frame is handed to a disk job only after the device move that wrote it
  has returned, and a pull has read its host frames before they are handed to a
  load.

## What an engine promises the loop

- A disk job's ticket is reported by `disk_poll` only when no host thread is in
  any part of that job, whatever its result: a job's first error is its result,
  its parts that have not started are skipped, and the parts that have started
  are awaited (the same for `disk_abort` and for the engine's close). So when the
  loop gives a job's frames to someone else, nothing still writes or reads them.
- A load whose bytes differ from what its spill wrote ends with an error (a
  checksum of every part); the loop then prefills the conversation again. Rows
  that failed a check are never served.

## What vLLM adds around the loop

`ServingLoop.serve_step(arrivals, departures)` is the `serve_step` of
[MODEL_EXECUTION.md](MODEL_EXECUTION.md): departures become cancels, arrivals
become the loop's requests, then exactly one `Scheduler.turn()` (at most one
device pass). A request that names no output limit arrives with what the context
leaves; the loop serves it with `ServeConfig.default_max_new` and reports that
limit in the step's `limits`, where vLLM then ends the request. The runner hands
the loop a probe of vLLM's input queue (no pass is
queued ahead past what waits there) and a way to ask for a step when another
thread gave the loop an order. A turn that raises fails the step: the plugin's
worker then calls the loop's `release_persistent_capture` (which calls the
engine's `close()`), closes the mesh, and ends vLLM's engine
([when the loop fails](hy4-preview.md#when-the-loop-fails)). The launch's
environment: `HY4_VLLM_SERVE`
(`ServeConfig` fields as JSON), `HY4_VLLM_ADMIN_PORT` (`/stats`, `/health`,
`/metrics`, `/admin/*`: the standalone server's own handlers), `HY4_VLLM_OUT`
(the loop's records). `--tokenizer-mode hy4_incremental` is registered by the
plugin's entry point.

## Checks that hold the line

| Check | Where |
|---|---|
| the loop's device operations are the same through the standalone path, `serve_step`, and the plugin's scheduler + runner, and the same as before the loop moved here (850 operations of one script in the serving form) | tt-metal `fused/serve/tests/test_generator_vllm_board.py` |
| each old module name in tt-metal is the plugin's module; the model's side imports nothing that schedules; the model itself (`fused/model`, `fused/mtp`, the `kv_store` modules it reaches) imports nothing of the plugin and is built without it; the store's numbers agree | tt-metal `fused/serve/tests/test_plugin_split.py` |
| the declaration, the wrap, the step contract on an emulated engine | `tests/test_hy4_serving_loop.py` |
