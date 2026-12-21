# TT Scheduling and Execution Flow

This note summarizes how TT execution works in the current TT vLLM integration, how scheduling and queueing behave today, and how that differs from upstream vLLM.

The emphasis here is on the concepts:

- sync vs async
- single-process non-DP vs single-process lane-DP vs standard multi-process DP
- what is coordinated within one process vs what remains independent per rank

Code pointers are intentionally minimal. The main entry points are
`src/vllm_tt_plugin/platform.py`, `src/vllm_tt_plugin/scheduler.py`,
`src/vllm_tt_plugin/lane_scheduler.py`, `src/vllm_tt_plugin/worker.py`,
`src/vllm_tt_plugin/model_runner.py`, `src/vllm_tt_plugin/async_decode.py`, and
`src/vllm_tt_plugin/utils/dp_discovery.py`.

The [model capability reference](MODEL_CAPABILITIES.md) lists the declarations
that enable each execution path. Generic speculative decoding follows the
[speculative decoding contract](SPEC_DECODE_CONTRACT.md) and can combine
ordinary single-token decoding with multi-token verification in one launch.
The [model-plugin interface](MODEL_INTERFACE.md) defines the adapter calls,
input and output formats, and lifecycle responsibilities used by this flow.

## Short Version

The current TT path is more specialized than upstream vLLM:

- A TT step is treated as either all-prefill or all-decode.
- TT does not support mixed prefill+decode batches.
- Token-chunked prefill is supported, but only for models whose tt-metal class
  declares that its generator can resume a prefill (never for block-output
  models); a chunk continuation is prefill work and only ever runs in a prefill
  step.
- CPU-device work overlap is a decode optimization.
- Standard multi-process DP runs independent per-rank engines.
- Single-process lane-DP coordinates lanes within one process and executes one
  merged TT batch.

Upstream vLLM is more general:

- The scheduler is token-budget based, not phase-based.
- A single step can naturally include both "prefill-like" and "decode-like" progress.
- Chunked prefill is part of the normal scheduler model.
- Async queueing is a generic executor pipeline mechanism, not a TT-specific decode overlap mechanism.

## Mental Model

There are three important scheduler-side collections:

- `waiting`: requests not yet admitted into active execution
- `kv_holding_waiting`: requests not yet admitted that already hold KV blocks,
  for example a streaming-input session waiting for its next chunk. vLLM admits
  from this queue before `waiting`.
- `running`: requests already admitted and holding active scheduler state

A request that is temporarily blocked, for example while its structured-output
grammar is compiled, stays in its waiting queue, and vLLM's prefill pass skips
it until it is ready. TT treats `waiting` and `kv_holding_waiting` together when
checking for pending prefill work. A partly prefilled request sits in `running` with
`is_prefill_chunk` set; TT counts it as pending prefill work too, because only
a prefill step can advance it. What TT changes is not the existence of these
collections, but the rules for choosing what kind of work a step may contain
and how that scheduled work is executed afterward.

For TT, it is useful to think in terms of two batch types:

- prefill batch: admits ready work from the pending prefill queues and advances
  partial-prefill continuations from `running`
- decode batch: advances already-running work from `running`, with partial
  prefills hidden

That is a simplification compared with upstream vLLM, but it matches how the TT path is intentionally organized today.

TT still performs continuous batching in the broad sense: requests arrive in
`waiting`, may wait there while blocked, are admitted while other requests
remain active, can be preempted back to `waiting`, and leave independently as
they finish. The restriction is within each device step: TT does not mix
prefill and decode work in the same batch.

## Current TT Execution Flow

### 1. Request admission

New requests enter the scheduler's `waiting` queue.

The TT scheduler prefers to admit waiting work first, because TT wants to form a clean prefill step when possible. If no prefill can be admitted, and there are already-running decode requests, the scheduler can fall back to a decode-only step so progress continues and KV pressure can relax.

### 2. Scheduler decision

The current TT scheduler enforces one important rule: no mixed prefill+decode
batch. A chunked prefill stays on the prefill side of that split, so its
continuations are scheduled by prefill steps only.

So each TT scheduling step picks one of:

- prefill-only
- decode-only
- empty step

This is the main conceptual difference from upstream.

### 3. Engine step selection

The scheduler runs in one of three topologies:

1. Single-process non-DP: one engine, one scheduler, and one TT worker.
2. Single-process lane-DP: one engine coordinates multiple lane schedulers and
   submits one merged TT batch. A model selects this mode by declaring
   `model_capabilities["folds_dp_into_lanes"]`, as the legacy Galaxy
   generators (Llama3 70B, Qwen3-32B) do; GPT-OSS folds without declaring it.
   With the declaration absent or `False`, `--data_parallel_size N` is
   standard multi-process DP.
3. Standard multi-process DP: each rank has an independent engine, scheduler,
   KV cache, TT worker, and TT submesh.

Each engine process can execute synchronously or use async decode overlap. The
choice depends on:

- whether the effective `async_scheduling` setting is enabled
- whether the selected model declares async decode support
- whether the current batch satisfies the steady-decode fast-path conditions

vLLM normally enables async scheduling when the configuration is compatible.
The TT platform turns it off when the selected model does not declare
`supports_async_decode`. Block-output models are stricter: the platform
refuses to start unless `--no-async-scheduling` is passed. The one exception
is a model that also declares `tt_adaptive_block_output`. That declaration
removes the block-output refusal, but the model must still declare
`supports_async_decode` for async scheduling to remain enabled. Adaptive
block-output reservation is decided per step; see "Block-output reservation"
below.

A generic speculative launch has another requirement: when async scheduling
remains enabled, `TTPlatform.check_and_update_config` requires
`supports_async_spec_decode` as well. `supports_async_decode` alone does not
cover deferred verification or the lifetime of the target hidden state.

With standard DP there is no global prefill/decode decision. One rank can run
prefill while another runs decode.

### 4. Worker/model-runner execution

The TT worker forwards scheduled work into the TT model runner.

For non-DP, lane-DP, and standard-DP ranks, execution is split into forward and
sample phases:

1. `execute_model()` prepares and submits the TT forward.
2. `sample_tokens()` applies sample-time grammar state and produces tokens.

Prefill remains effectively synchronous. Decode may return a deferred output
whose host readback and sampling are finalized asynchronously.

Even when a call crosses an async-looking executor boundary, TT prefill still behaves like a synchronous step in practice. The meaningful overlap optimization is decode.

### 5. State update

When model output is available, the scheduler updates request state, moves requests between `waiting` and `running` as needed, and emits outputs back to the engine.

In async decode mode, there can be a controlled one-step lag between:

- submitting decode work to the device
- applying the completed result back to scheduler/host state

That lag is intentional and is what creates host/device overlap.

## How TT Scheduling Works Now

### Local scheduler policy

The TT scheduler behaves like this:

- if `waiting` or `kv_holding_waiting` contains pending prefill work, or any
  running request is a partial-prefill continuation, run the prefill scheduling
  pass so newly ready requests can be admitted and continuations can advance.
- otherwise, advance decode work
- if pending prefill work cannot be admitted, fall back to decode to free
  capacity. Partial prefills do not make this fallback viable: a decode step
  cannot advance them, so only genuine running decodes count.
- once `decode_interleave_prefill_steps` consecutive prefill steps have run,
  spend the next `decode_interleave_decode_steps` steps on decode anyway, so a
  running request's inter-token latency does not scale with another request's
  prompt length. Both counts default to 1 decode step after 2 prefill steps.
  See "Decode interleave" below.
- under async scheduling, return an empty step right after a prefill that
  produced tokens, and between a decode whose tokens the engine has not
  committed yet and a prefill. See "Releasing output before the next step"
  below.

The reason for this policy is simple: TT wants a homogeneous batch type per
step.

At configuration time the platform turns requested chunked prefill off for
every model that does not declare
`model_capabilities['supports_chunked_prefill']`, and for every block-output
model, which cannot resume a split prompt, and zeroes
`long_prefill_token_threshold` (the base scheduler applies that cap before it
consults `enable_chunked_prefill`, so leaving it set would still split a
prefill). When chunked prefill stays on, `max_num_batched_tokens` is left as
vLLM set it (2048 for `vllm serve` / `server_example_tt.py`, 8192 for `LLM()`,
or an explicit `--max-num-batched-tokens`). When chunked prefill is off and
`max_num_batched_tokens` is smaller than `max_model_len`, it raises that token
budget to `max_model_len` so a full prompt can be admitted instead of leaving
an unschedulable request in `waiting`. When it turns chunked prefill off, it
raises `max_num_scheduled_tokens` the same way if that is set, because the
scheduler budgets each step by `max_num_scheduled_tokens` when it is set.

### Chunked prefill

For a model that declares support, the base scheduler may give a long prompt
only part of the token budget. The request then moves to `running` with
`is_prefill_chunk` set, and later prefill steps schedule the next chunk until
the prompt is fully computed.

A positive `long_prefill_token_threshold` caps each chunk. vLLM lifts that cap
when `get_request_counts` reports a single request, because a lone prefill
starves no other request. A TT prefill pass hides the running decodes from the
base scheduler, but they wait for the whole step, so
`TTScheduler.get_request_counts` still counts them during that pass. The cap
therefore holds for a long prompt that arrives beside running decodes and for
each later chunk of it. In single-process lane-DP, every lane runs the one
prefill step, so `TTLaneCoordinator._schedule_all_lanes` also has each lane's
prefill pass count the requests that the other lanes hold, running or waiting.
The cap is lifted only when no other request is running or waiting, on any
lane.

Two things follow for the TT execution path:

- The value handed to the generator as `prompt_lens` is the *end position of
  the scheduled chunk* (`num_computed_tokens + num_scheduled_tokens`), not the
  sequence length. The generator processes `tokens[start_pos:prompt_lens]`.
- A chunk that does not finish the prompt is *intermediate*: its forward writes
  KV state but emits no token. Those rows are marked in
  `TTModelInput.intermediate_prefill_mask`, force the step onto host sampling
  (device sampling would advance device RNG state for them), get a generator
  clone so the request's RNG does not drift, and report `[]` in the
  `ModelRunnerOutput` instead of a sampled token.

#### Multimodal requests without prefill resume

A model that declares `model_capabilities['supports_multimodal_prefill_resume']`
False (see [model capabilities](MODEL_CAPABILITIES.md)) computes a multimodal
prompt only from position 0, with every multimodal item in its first prefill
step. The Qwen3.8 adapter declares False: it builds the M-RoPE positions and
vision rows of a prefill step from that step's tokens. A prefix-cache hit would
start the prompt in its middle, and a chunk end before the end of the last item
would leave an item, or part of it, to a later step. So for such a model, and
only for it:

- `TTScheduler.add_request` sets `prefix_cache_hit_limit = 0` on a request
  with multimodal items, so it never reads the prefix cache. (vLLM's
  `strip_covered_mm_data` would also drop the pixels of an item a hit
  covers.) vLLM still caches its blocks. Their hashes carry the item
  identifiers from the first item on, so only the text before the first item
  can match another request. A hit also needs the state at its block
  boundary, and the first prefill chunk keeps that state at one boundary
  only: the prompt's last cacheable position, its
  [prefill checkpoint](MODEL_EXECUTION.md#prefill-checkpoints). vLLM's
  `_mamba_block_aligned_split`, which ends a chunk on a block boundary and so
  keeps the state there, does not shorten this chunk. So another request
  reuses the text before the first item only when that item starts after
  the checkpoint.
- `TTScheduler._multimodal_prefill_grant` gives the first prefill chunk of
  such a request every multimodal item: the whole prompt when it fits what is
  left of the step, past `long_prefill_token_threshold`. When it fits an empty
  step but not this one, the request waits for the next step. A request
  replayed after preemption carries its output tokens and can outgrow one
  step; its first chunk then ends on a KV block boundary at or after the end
  of its last item, and the rest follows as text chunks. What is left of a
  step is counted from the grants of the step, tokens against
  `max_num_scheduled_tokens` and tokens plus draft slots against
  `max_num_batched_tokens`.
- `TTScheduler._try_schedule_encoder_inputs` makes vLLM's encoder scheduling
  all or nothing: when the encoder cache or the step's encoder budget cannot
  take an item of the chunk, vLLM would end the chunk before that item; the
  request waits instead.
- `TTPlatform.validate_request` rejects a multimodal prompt longer than one
  step (`multimodal_prefill_limit`): at most `max_num_scheduled_tokens` (when
  set) and `max_num_batched_tokens` less the draft slots, rounded down to a
  multiple of the KV block size when chunked prefill is on. The check covers
  the whole prompt, not only its items.

Text requests of the same launch keep prefix caching and chunked prefill. A
model that declares True, or omits the key, keeps vLLM's multimodal rules.

#### Long prompts

Two `additional_config["tt"]` keys bound the prefill work of one step further.
Both need chunked prefill: the platform refuses either key on a launch where
chunked prefill is off. Both are off when absent, and `TTScheduler` logs one
line at startup for each key that is set.

The platform also refuses `max_concurrent_partial_prefills` above 0 on a launch with a KV connector: `--kv-transfer-config`, or `--kv-offloading-size`, which vLLM turns into a connector. vLLM queues a request that may load KV asynchronously in `async_kv_waiting`, and a request whose remote KV has arrived in `kv_holding_waiting`. The limit selects only from `running` and `waiting`, so these requests would bypass it.

`max_concurrent_partial_prefills` (integer, at least 0, default 0 = no limit)
limits the *multi-chunk* requests of a step: requests whose uncached
remainder needs more than one chunk. Without it, the base scheduler gives
every running partial prefill and every admitted waiting request a chunk in
each step, so several long prompts on one engine advance together and all
reach their first token late. With a limit L above 0:

- A prefill step advances at most L multi-chunk requests, oldest first:
  running partial prefills in `running` order, then waiting requests in queue
  order. A request whose remainder fits in one chunk (a short prompt, or the
  last chunk of a long one) is always admitted, within the step budget.
- While a waiting multi-chunk request that has a place under L waits next to
  waiting single-chunk requests, the single-chunk requests go first, also
  ahead of a multi-chunk request of higher priority under
  `--scheduling-policy priority`. This lasts at most 8 consecutive prefill
  steps that admit a request ahead of it (`SHORT_FIRST_MAX_STEPS`), so a
  stream of short prompts cannot starve a long one. A prefill pass that
  admits nothing, because running decodes hold every slot, the scheduler is
  paused or KV blocks run short, does not count. Once the bound is reached,
  single-chunk requests stop going first until a multi-chunk request that has
  a place is admitted.
- A waiting request that the base pass would skip in this step is not a candidate (`TTScheduler._can_start_waiting_request`): its structured-output grammar still compiles or failed to compile, its remote KV has not arrived, it waits for streaming input, or its output from before a preemption is still in flight. It takes no place under L, makes no multi-chunk request wait for it as a single-chunk request, and is not held. It stays in `waiting`, where the base pass promotes it when it is ready, or reports its grammar error. A grammar that finishes compiling after the selection and before the base pass reaches its request lets that request start in the same step, even when it needs more than one chunk and L requests already advance. From the next step it is a running partial prefill and counts against L.
- One chunk is what `Scheduler.schedule` gives a request from where it
  starts: at most `max_num_scheduled_tokens`, `max_num_batched_tokens` less
  the draft slots, a positive `long_prefill_token_threshold` and the
  `prefill_chunk_cap_table` cap. The multimodal part of a prompt of a model
  that declares `supports_multimodal_prefill_resume` False takes a whole step.
  vLLM's lift of the threshold for a lone request, its adaptive floor and the
  chunk ends of its Mamba split are not modelled.
- A waiting request that has computed nothing starts where its prefix-cache
  hit would end. `TTScheduler._estimated_cache_hit` asks the KV cache
  coordinator's `find_longest_cache_hit`, which only reads the block pool. For
  a model with `MambaSpec` groups, the hit holds only up to a block boundary
  where the GDN state block is cached too, so a follow-up turn whose cached
  attention blocks reach past the last cached GDN state is not taken for a
  short prompt. The lookup has the bound that `get_computed_blocks` uses
  (`Request.get_max_cache_hit_length`), so a request that asks for prompt
  logprobs counts at most its `prompt_logprob_start` tokens, and none unless
  it sets `skip_reading_prefix_cache` False. A model's
  `confirm_prefix_cache_hit` and a KV connector's external tokens are not
  asked.

`_schedule_prefill_only` hides the requests the limit holds back (held
requests, `HeldPrefills`) from its base `schedule()` pass, like the running
decodes, and puts them back in their places before it returns. A held partial prefill keeps its computed tokens, blocks and slot,
and lowers both `max_num_running_reqs` and `max_num_active_reqs` for the pass.
`get_request_counts` counts the held requests during the pass, so the
threshold stays on the prompt that runs while they wait. Outside the pass
nothing is hidden: `_has_pending_prefill`, the decode interleave, the decode
fallback and a prefill kept in `_deferred_prefill` see every request. Requests
in `kv_holding_waiting` are neither held nor counted. vLLM queues a waiting
request there when it holds KV blocks (`Scheduler._enqueue_waiting_request`).
Without a KV connector, which the platform refuses beside the limit, that is
a resumable streaming-input request whose earlier input is computed.

In single-process lane-DP, each lane's `TTScheduler` applies
`max_concurrent_partial_prefills` to its own requests only, so one prefill
step of N lanes can advance up to N times L multi-chunk requests, at most L
on each lane.

`prefill_chunk_cap_table` (list of `[start_tokens, max_chunk_tokens]` integer
pairs, default empty) caps a text chunk by the depth it starts at: a chunk
that starts at depth `s` holds at most the `max_chunk_tokens` of the pair with
the largest `start_tokens <= s`, and a chunk that starts before every pair is
not capped. Attention work per token grows with depth, so deeper chunks can be
kept shorter to bound a step's duration. `start_tokens` must be at least 0
and unique; `max_chunk_tokens` must be positive and a multiple of
`prefill_chunk_alignment`, and of the KV block size when vLLM's Mamba split
ends chunks on KV block boundaries (`MambaSpec` groups in mode `align`).
`TTScheduler.__init__` checks the alignment, which it alone knows for a model
with `MambaSpec` groups. In `_mamba_block_aligned_split` the cap applies after
vLLM's split and before `_align_prefill_chunk_end`. Unlike
`long_prefill_token_threshold`, it also caps a request that runs alone. Decode
steps and multimodal chunks are not capped. For a model that declares
`supports_multimodal_prefill_resume` True, that is every chunk of a multimodal
request. For a model that declares False, it is the chunk that holds the
multimodal items, which `_multimodal_prefill_grant` sizes; the text chunks
after the last item are capped.

Example: `{"tt": {"max_concurrent_partial_prefills": 1, "prefill_chunk_cap_table": [[0, 16384], [131072, 8192]]}}`.
With `long_prefill_token_threshold` 16384, a 200000-token prompt then runs in
chunks of 16384 tokens up to depth 131072 and of 8192 after it, and a second
long prompt waits for it while short prompts still join its steps.

### Decode interleave

Preferring prefill whenever prefill work is pending has one bad consequence.
A step carries either prefill rows or decode rows, so a prompt the base
scheduler splits into N chunks occupies N *consecutive* prefill steps, and
every running decode waits for all of them. The inter-token latency a decode
request observes therefore grows with the other requests' prompt lengths.
Splitting a long prompt does not fix that by itself: the chunks are simply
consecutive. Upstream vLLM has no equivalent problem, because its token-budget
scheduler puts one prefill chunk and the running decodes in the same step; TT
cannot mix, so the interleave granularity is a whole step and the scheduler
has to choose to alternate.

`TTDecodeInterleavePolicy` (in `scheduler.py`) bounds that run. It holds two
counters and answers one question per step, from state the scheduler already
has:

- `decode_interleave_prefill_steps` (default 2): consecutive prefill steps
  allowed before a decode-only step is inserted.
- `decode_interleave_decode_steps` (default 1): how many decode-only steps
  one insertion runs. Reaching this count stops the policy choosing decode; it
  never forces a prefill step.
- `decode_interleave_enabled` (default `true`): the off switch, which restores
  the strictly prefill-first policy.

Both counts are step counts, not token counts, because the interleave
granularity is a whole step. They bound each side separately: a running decode
waits at most `decode_interleave_prefill_steps` steps for its next step, and
pending prefill work waits at most `decode_interleave_decode_steps` steps for
its next step. Neither side starves.

Four properties keep the policy contained:

- It only ever chooses decode *in place of* prefill. It never forces prefill,
  so it cannot delay a decode that would have run anyway.
- Only a running decode can be inserted. A partial-prefill continuation is not
  one: `_schedule_decode_only` hides it and it samples no token, so a step
  inserted on its account would be empty.
- It never replaces the first step of a prefill run with a decode. That is what
  keeps a new prompt's time to first token unaffected: a prompt arriving into
  steady decode gets its prefill step on the next step, and the policy only
  fires once a run of prefill steps is already under way.
- An interleaved step goes through the same `_schedule_decode_only` pass as
  every other decode step, which hides both waiting queues and the partial
  prefills. Only step *ordering* changes, never any per-request state machine,
  so greedy output is identical with the policy on and off.

The zero-progress fallback above is separate and unchanged: a prefill pass that
schedules no tokens still falls back to decode on its own account.

Mode switches are not free. Entering prefill drains pending async decode
overlap (the steady-decode fast path; see
[DECODE_RELOAD_CONTRACT](DECODE_RELOAD_CONTRACT.md)), and the decode step after
a prefill step reloads its full forward inputs instead of taking the fast path.
The policy therefore trades some decode-overlap efficiency and some time to
first token for a bounded inter-token latency.

Two relations describe what each count does, and they are what to reason with
when tuning:

- **A run of consecutive prefill steps is `decode_interleave_prefill_steps`
  steps long**, so the gap a decode request sees spans that many chunks. This
  count sets the inter-token-latency bound.
- **The share of steps spent on prefill is `prefill_steps / (prefill_steps +
  decode_steps)`**, so the *ratio* sets how device time splits between
  admitting new prompts and advancing running ones. That is what moves time to
  first token and throughput.

`decode_interleave_prefill_steps` appears in both relations and
`decode_interleave_decode_steps` in only the second. Raising
`decode_interleave_decode_steps` therefore does not loosen the bound; it buys
more decode progress per insertion, and it does so more cheaply than a short
prefill run does, because the fixed cost of leaving and re-entering decode is
spread over a longer decode run. So the time to first token given up per decode
token delivered falls as `decode_interleave_decode_steps` rises.

Under async scheduling a step's sampled token is published once the *next* step
has been submitted, not when the step itself finishes. Within one insertion,
every decode token but the last is published as the following decode step is
submitted, which is immediate. The last one is followed by a prefill step,
which on TT runs a whole chunk inside its submission, so the scheduler returns
an empty step before it (see "Releasing output before the next step" below) and
that token is published before the chunk runs, like its siblings. The gap a
decode request observes is therefore the whole run of prefill steps.

Turning chunked prefill on can make the worst decode gap *worse* than leaving
it off, and the interleave is what removes that. Two effects compound, and the
larger one is not chunking overhead:

- **Contiguity.** With chunked prefill off, `_disable_chunked_prefill` raises
  `max_num_batched_tokens` to `max_model_len`, so one step can prefill a whole
  prompt, and several whole prompts if they fit the budget. Prompts that arrive
  spaced apart then leave gaps in which `_has_pending_prefill` is false and
  decode steps run, so a decode request waits for one step at a time. Split
  into chunks, the next prompt arrives before the previous one finishes,
  pending prefill work never drains, and the runs merge: the decode request
  waits for *every* queued prefill instead of one. This term grows with the
  number of prompts whose prefills overlap.
- **Chunking overhead.** A prompt split across steps costs more total prefill
  time than the same prompt in one step. One contributor is padding:
  `get_padded_prefill_len` in tt-metal rounds a chunk up to 128, to 1024, or to
  the next power of two, so a chunk size that is not already such a length runs
  padded work every step. This term is the smaller of the two.

The interleave attacks the first term, which is why it recovers more than
chunking costs. The benefit is proportional to how long the run of consecutive
prefill steps actually is, so at a token budget large enough that a prompt is
one or two chunks and the queue drains between arrivals, the policy changes
very little.

`decode_interleave_prefill_steps` is the knob to reach for: raise it to favour
time to first token, lower it to favour inter-token latency, and raise
`decode_interleave_decode_steps` to buy decode progress within a chosen bound.
The measurements the defaults rest on are in the pull request that introduced
this policy.

In single-process lane-DP, decode interleaving is decided jointly for all
lanes: `TTLaneCoordinator` holds one policy and `_negotiate_forced_mode`
inserts a decode step when some lane has a decode that a decode step can
advance. Every lane executes the one negotiated mode, so a per-lane decision
would let lanes disagree. Standard multi-process DP needs nothing cross-rank:
each rank runs the policy on its own scheduler state.

### Releasing output before the next step

Under async scheduling, `EngineCore.step_with_batch_queue` keeps up to two
steps in its queue. It commits step N's output (`update_from_output`, which
publishes the step's tokens to the client) only after it has scheduled and
submitted step N+1. `TTModelRunner` runs a prefill to the end inside its
submission. Without the measures below:

- A prefill's tokens wait for the submission of the next step: a whole prefill
  when another prompt follows (the first token of a request prefilled alone
  would wait for the next request's prefill as well), or the build and
  submission of the first decode or verify, which after a prefill rebuilds its
  full inputs.
- A decode's tokens wait for a whole prefill when a prefill follows.

`TTScheduler` remembers the last step it returned that produces output tokens
(a decode step, or a prefill step that completes a prompt) until
`update_from_output` commits it. A prefill chunk that does not complete its
prompt produces none, so the chunks of one prompt run back to back.

When that step is a prefill, the next `schedule()` call returns an empty step,
whatever would come next. The engine executes it; its queue then holds two
steps, so it commits the prefill and publishes its tokens before it returns.
The following call schedules as usual.

When that step is a decode or a verify, prefill work is pending, and the decode
interleave does not take the step for decode:

1. `schedule()` runs a base scheduling pass with every queue hidden
   (`_schedule_release_step`). The pass schedules nothing and drains the
   per-step cleanup (`finished_req_ids`, freed encoder entries, preempted
   requests).
2. `schedule()` runs the prefill pass. If it schedules tokens, `schedule()`
   keeps it and returns the empty step from step 1.
3. The engine executes the empty step and commits the held step.
4. The next `schedule()` call returns the kept prefill.

With a model that declares `supports_prefill_over_pending_spec`, a held
speculative decode step (every request carries scheduled drafts), and a
prefill pass that schedules prefill work only, with no resumed or preempted
request, no multimodal input and no forced-reset discard counts waiting,
`schedule()` returns the prefill at step 2 instead of the empty step, with the
cleanup from step 1 (`_prefill_runs_behind_verify`). `TTModelRunner` submits
the prefill behind the unread verify, and the verify's tokens are published
after the prefill (see
[prefill behind an unread verify](MODEL_INTERFACE.md#prefill-behind-an-unread-verify)).
When the runner finds no unread `argmax_ids` verify there (the held step ran
as an ordinary decode, or its output was already read), it reads what is
pending first, as for any prefill. The held prefill is still followed by an
empty step.

If the prefill pass schedules nothing (every slot taken, KV pressure, a request
waiting for its grammar), `schedule()` returns the decode fallback with the
cleanup from step 1, so running decodes keep their overlap; no empty step
comes between two decodes. With `--no-async-scheduling` the engine commits
every step before it schedules the next one, and none of this happens.
Single-process lane-DP does not do it: `TTLaneCoordinator` runs its lanes in
forced modes.

Between the call that keeps the prefill and the call that returns it, the
engine commits the held step and handles client calls. The kept prefill is
finalized when it is kept and returned unchanged:

- A forced prefix-cache reset (`reset_prefix_cache(reset_running_requests=True)`,
  which `pause_scheduler(clear_cache=True)` and `release_kv_cache_memory` also
  run) preempts the kept prefill's requests and counts the frames the prefill
  reserved. The prefill
  still runs, and `_finalize_scheduler_output` attaches the discard counts to
  a later step, because the runner can discard a frame only after the step that
  produces it has run.
- A request aborted in between is still prefilled. The runner drops it, and
  its output, with the next step's `finished_req_ids`.
- During a pause in mode "keep" the prefill is not returned until the pause
  ends, although the engine still calls `schedule()` while finished requests
  wait to be reported. The empty steps of those calls do not carry the
  `finished_req_ids` of the kept prefill's requests or any freed encoder
  entries. `TTScheduler` adds them to the first step after the kept prefill,
  so a request aborted during the pause is prefilled and then dropped, as
  outside a pause.

Each empty step costs one engine iteration, in which `EngineCoreProc` sleeps
1 ms because nothing executed. The runner drains pending async decode for an
empty step ahead of a prefill, which it does for the prefill anyway; after a
prefill nothing is pending.

### Generic speculative decoding

The generic speculative path uses `speculative_config` and a model's
`spec_plan` admission result. `TTPlatform.check_and_update_config` rejects
speculation for models with `output_tokens_per_step > 1`. Standard
multi-process DP keeps speculation local to each independent rank.
Single-process lane-DP speculates over its one merged lane batch; see
"Speculation in lane mode" below.
The [speculative decoding contract](SPEC_DECODE_CONTRACT.md) defines supported
methods, model hooks, request controls, and acceptance semantics.

The scheduler and runner divide the work as follows:

1. `TTPlatform.check_and_update_config` writes `spec_plan.effective_k` back to
   `speculative_config.num_speculative_tokens`, so the scheduler reserves the
   admitted draft width.
2. `TTScheduler` reserves `K+1` additional KV positions for a model-owned
   `custom_class` drafter, where `K` is the admitted draft width. The drafter
   can write its next proposal over the committed anchor and `K` candidates.
   The host `ngram` drafter needs no additional proposal-side KV reservation.
3. `TTModelRunner` builds a candidate block of width `1+K` when a decode step
   carries drafts or unresolved multi-token acceptance. `TTModelRunner` also
   uses that width when the model cannot serve ordinary narrow decode within
   the speculative launch.
4. `TTModelRunner` uses an ordinary width-1 decode when no row carries drafts,
   no row has unresolved multi-token acceptance, and the admitted model can
   serve narrow decode. Ordinary decode can use the existing async overlap
   path when the reload and sampling conditions permit it.
5. `TTAsyncDecodeController` drains pending work before verification.
   Verification can defer readback, but verification does not overlap another
   outstanding step. The host acceptance result must be available before
   `TTModelRunner` builds the next candidate block.

For synchronous scheduling, `EngineCore` transfers proposed token IDs through
`TTScheduler.update_draft_token_ids`. For async scheduling, `TTModelRunner`
retains the proposals and uses the scheduler's placeholder reservation to
limit the next verification. A forced prefix-cache reset counts pending
output frames, not reserved token positions: one speculative output frame can
contain several committed tokens.

On a model that serves only `argmax_ids`, the acceptance path certifies greedy
requests. `TTModelRunner._publish_draft` withholds proposals from requests with
nonzero temperature or penalties. Such requests never enter a verification
step. On a model that declares narrow decode, every step that includes one
runs as an ordinary decode with each request's own sampling controls, and the
drafts the other requests hold for that step are dropped. On a model without
narrow decode, every decode step is a verification step, so `TTPlatform`
refuses those requests at admission. A model that also serves `logits`
verifies a step with such a row in `logits` mode, and `TTModelRunner` samples
each row on the host under its own controls.

### Block-output reservation

Output placeholders (see "Why TT uses an async-style scheduler even in
TT-specific flows" below) have a second user: a synchronous block-output model
reserves one complete output block through the same accounting, even though
there is no decode lookahead.

When `output_tokens_per_step > 1`, the base scheduler reserves its normal
sampled-token placeholder and `TTScheduler` reserves the remaining physical
block width. All placeholders are consumed when that block result is applied;
client-visible output is still trimmed at EOS, stop tokens, and `max_tokens`.
See [DiffusionGemma block serving](diffusion-gemma.md) for the current
256-token block contract. Block-output reservation is separate from generic
speculative decoding: the block-output model owns its committed token block,
and a launch cannot combine `output_tokens_per_step > 1` with
`speculative_config`.

#### Adaptive block-output reservation

A model declaring `tt_adaptive_block_output` commits a block on SOME steps and
a single baseline token on the others, so the reservation above is not the
model-wide rule -- it is a per-step decision. `TTScheduler._update_after_schedule`
adds the extra placeholders only when all four of these hold for the request:

1. the step is **solo** -- exactly one request in `num_scheduled_tokens`;
2. the step is a **decode** -- the prompt was fully computed BEFORE this step;
3. the request is not a prefill chunk;
4. the request **owns the model's single speculative session**, tracked in
   `TTScheduler._spec_session_owner` by `_mirror_spec_session`.

Every other step reserves one placeholder, matching the one baseline token the
model emits for it. The capture frontier
(`tt_adaptive_block_max_prompt_tokens`) is not a fifth condition: it is a
property of the prefill that armed the session, applied once in
`_mirror_spec_session` against the same `prompt_lens` quantity the model
measures, and thereafter carried by ownership.

Each step's decision is recorded on that step's own `SchedulerOutput`, in the
`_tt_block_step_decisions` map (`set_tt_block_step_decisions` /
`get_tt_block_step_decisions`), and bound in `update_from_output` before the
base loop commits. That is the mechanism that makes async block serving safe:
under async scheduling the next step's `schedule()` overwrites `Request` state
before this step's output commits, so a decision stored on the request would be
read against the wrong output, while the engine core always hands back the
`SchedulerOutput` that produced the output being committed.
`_update_request_with_output` raises rather than guesses when a request commits
output with no recorded decision. It sits next to the forced-reset discard
counts, which block steps reject outright: a stale async frame cannot balance a
K-placeholder reservation.

### TT fields on `SchedulerOutput`

TT attaches per-step state to `SchedulerOutput` beside its dataclass fields:
forced-reset discard counts, the requests whose output frames the step
reserved, block-step decisions, and lane step state.
`TT_SCHEDULER_OUTPUT_FIELDS` in `scheduler.py` lists them all, and
`set_tt_scheduler_output_field` refuses any other name. A scheduler that
rebuilds a `SchedulerOutput` from its dataclass fields alone loses them; it
copies them over with `carry_tt_scheduler_output_fields`.

`TTScheduler.update_from_output` releases the step's output-frame reservations
in its `finally`, through `tt_release_output_frames`. A subclass whose
`update_from_output` does not reach `TTScheduler`'s calls that hook once per
committed step itself.

A scheduler paired with a TT worker may define a `validate_tt_config(vllm_config)`
classmethod. `TTPlatform.check_and_update_config` calls it once pairing and
capability resolution are done, so a scheduler can refuse a config it cannot run
before any device opens. vLLM builds the scheduler only after the model loads.

### Why TT uses an async-style scheduler even in TT-specific flows

TT uses an async-capable scheduler base because decode overlap needs output placeholders: a request can be scheduled one step ahead before the previous step's output has been fully applied on the host.

This does not mean the whole TT path is fully asynchronous.

It means:

- the scheduler can safely "reserve" the next decode token
- the engine can submit the next decode step before the prior result is fully retired

That mechanism matters most for steady-state decode.

## Queueing Within One Engine Process

### What is queued

When async scheduling is enabled, an engine keeps a host-side queue of
in-flight scheduled steps. This applies to a non-DP engine, the one engine in
lane-DP, and each independent engine rank in standard DP. Conceptually, each
queue entry contains:

- the scheduled batch description
- a future or future-like handle for its output

The queue is used with a "fill before blocking" policy:

- if more work can be scheduled, submit it first
- only block on the oldest in-flight result when needed

### What async really means here

For TT, async primarily means:

- decode submission can run ahead of host-side result application
- device readback/finalization can complete later
- the host can spend that time scheduling the next decode step

It does not mean:

- arbitrary prefill/decode mixing
- unlimited queue depth of useful overlapped TT work
- every model step is non-blocking in the same way

In practice:

- prefill remains a synchronous-style step
- decode can use the steady async path when invariants hold
- at most two scheduled steps can be outstanding; this allows overlap but does
  not guarantee it for every batch

### Threading and waiting

There are three different mechanisms involved, and they serve different purposes.

#### 1. Engine batch queue

The engine keeps a small queue of in-flight scheduled steps. With async
scheduling enabled, the queue depth is `2`.

This queue defines how many scheduled steps can be outstanding. It is an engine/executor queue, not a TT-model-internal queue.

#### 2. Executor-side future resolution

When the engine submits `execute_model(..., non_block=True)`, it gets back a future or future-like object.

What happens next depends on the executor mode:

- uniprocess mode: if the TT runner returns an async output wrapper, a single background `ThreadPoolExecutor` thread calls `get_output()`
- multiprocess mode: the worker process itself calls `get_output()` before sending the response back to the engine

In uniprocess mode there is one background output thread. In multiprocess mode the waiting happens inside the worker process.

#### 3. TT decode completion signaling

Inside the TT runner, async decode completion is tracked with deferred output
objects, `threading.Event` objects, and lock-protected deques.

These structures do not execute the device decode. They ensure that deferred
host readback and finalization run exactly once, even if the executor output
thread and the engine thread reach the same result concurrently.

The important pieces are:

- `_pending_async_steps`: submitted decode steps that may still need finalization
- `_pending_async_overlap_ok`: whether each pending step can remain overlapped
- `_completed_decode_steps`: decode results that have completed readback/finalization but have not yet been applied back to runner state
- `_steady_decode_lock`: protects those deques

The completion event is set after one-time finalization completes, whether
finalization was triggered by `get_output()` or by an explicit runner drain. It
means "this decode result is ready to consume", not merely "submission
happened".

#### 3a. Basic TT async mechanism

Under the hood, TT async decode is built on asynchronous host readback, not on a separate device-side execution thread managed by vLLM.

The basic sequence is:

1. Submit decode work with `decode_forward(..., read_from_device=False)`.
2. Ask the model to start host readback with `read_decode_output(..., async_read=True)`.
3. Keep the returned read events with the submission record.
4. Later, during finalization, wait on those read events with `ttnn.event_synchronize(...)`.
5. Only after those events complete, convert the decode output into normal host tensors and sampling results.

So the low-level meaning of "non-blocking" here is:

- do not immediately read the decode output back to the host
- issue host read requests asynchronously
- defer the blocking wait until finalization time

This is why the higher-level future/event bookkeeping exists. It is tracking when those asynchronous readbacks have become safe to consume.

#### 4. Where the code actually waits

There are two important wait points:

- engine-level wait: when the batch queue cannot be filled further, the engine blocks on the oldest queued future
- runner-level drain: before leaving the steady decode fast path, TT finalizes
  all pending deferred decode outputs and applies the completed steps

The runner drain calls the idempotent `ensure_finalized()` operation. It does
not merely wait for another thread to set an event, because the engine may need
to drain before the executor has resolved the older future.

So the host does not continuously poll. It blocks or finalizes at explicit
boundaries:

- `future.result()` at the engine/executor boundary
- `ensure_finalized()` when the runner must drain pending async decode work

### When steady async decode is allowed

Async scheduling is first gated by model capability. If a model does not
declare `supports_async_decode`, the platform disables async scheduling. The
steady path also requires TT tracing, so `trace_mode="none"` disables overlap.

TT only keeps decode overlapped when the batch is "steady" enough. In plain
terms, overlap is allowed only when the batch shape and sampling path are
stable and sampling can run on device.

Overlap is disabled and pending async work is drained when correctness would otherwise become ambiguous, for example when there is:

- prompt activity or resumed prefill work
- layout change in the decode batch
- structured outputs that require host sampling
- penalties, allowed-token masks, bad-word filtering, or logits processors
- any other requirement for host-side sampling
- logprobs, including an explicit `logprobs=0`, or other features that force a
  more synchronous path

When device sampling is operator-enabled, a model declares
`supports_device_grammar`, its loaded sampler reports compatible runtime
support, and the submitted batch has no logprobs or other host-only option, a
structured decode keeps logits on device until `sample_tokens()` supplies and
remaps the packed grammar mask. Sampling-path eligibility is batch-wide: one
ineligible request moves the whole submitted TT batch to host sampling. The
runner submits device sampling after the mask arrives. With async decode enabled,
token readback starts at sample time and is finalized through the ordinary async
output wrapper. A steady continuation can submit its next forward before that
readback completes; its sampling still waits for the host to apply the previous
token and build the next grammar mask. Eligibility uses the submitted step's
captured reload plan. Layout changes, prefill, and host-sampling transitions
still drain pending work. Without async decode, the sampling tail finalizes
tokens before returning. Upstream's batch queue samples each forward before it
submits the next, so only one deferred logits payload is needed. Structured prefill and
ineligible structured decode retain host sampling. Block-output models reject
structured outputs.

That choice is made before forward submission. A deferred decode that later
receives no mask, an incomplete request-to-mask mapping, or a device-sampling
failure invalidates the runner; it cannot safely retry the already-submitted
step on host. Under async scheduling, a request that finished while the step
was in flight is the exception: vLLM gives it no mask row, its row samples
unrestricted, and vLLM drops the token. If every structured request in the step
finished, the step samples without a mask.

So the TT async path is best understood as a fast path for steady decode, not as a universal async execution model.

The effective `async_scheduling` setting controls this engine and device
overlap. It can be disabled explicitly with `--no-async-scheduling`.
`--async_engine` in the offline example controls use of vLLM's asynchronous
client API and is a separate option.

The exact model-side reload commands, host-authority rules, transition table,
and requirements for declaring `supports_async_decode` are specified in
[`DECODE_RELOAD_CONTRACT.md`](DECODE_RELOAD_CONTRACT.md).

## Queueing in Single-Process Lane TT

Single-process lane-DP uses one vLLM engine process and one TT worker: that
process owns the whole device mesh, so the `N` lanes of
`--data_parallel_size N` share one mesh instead of one submesh per rank
(`folds_dp_into_lanes` in [MODEL_CAPABILITIES.md](MODEL_CAPABILITIES.md);
GPT-OSS folds without declaring it).
`TTLaneCoordinator` owns one independent `TTScheduler` per lane. Each lane has
its own `waiting` and `running` queues, admission decisions, KV cache manager,
and lane-local block ID space.

New requests are assigned to the least-loaded lane (score `waiting * 4 +
running`, the weighting vLLM's DP load balancer uses) and remain bound to that
lane. Each lane's prefix cache is separate, so a request whose prompt prefix
an earlier request computed only hits the cache on the lane that holds it.
With `lane_prefix_cache_routing` (default `true`) such a request goes to the
lane holding more of its prompt than the least-loaded lane does, unless that
lane has no free slot once its queued requests are admitted while the
least-loaded lane has one, or the prefill queued ahead on it (the uncached
tokens of waiting requests that are ready to schedule, plus running partial
prefills' remaining prompt tokens) exceeds the least-loaded
lane's queue by more than the extra prefill the hit saves over the
least-loaded lane's own hit; among lanes holding the same prefix the less
loaded one is the candidate, and equal hits resolve on load. So a long shared
prefix draws its followers to one lane, up to its
capacity, while a short one (a common system prompt) spills to the other lanes
as their queues grow. A preemption or a prefix-cache reset drops the
admission-time estimates, since the affected requests recompute their whole
prompt. The lookup is the KV cache manager's own longest-hit search and
allocates nothing. Because the device executes all lanes together, the coordinator
selects one shared mode for each step:

- if any lane can admit prefill, all lanes run a prefill step
- otherwise, all lanes run a decode step
- a lane with no work for the selected mode contributes an empty part of the
  merged batch

If a forced prefill step admits zero tokens while any lane has running decode
requests, the coordinator retries the step in decode mode. This prevents KV
pressure from causing a no-progress loop.

The coordinator merges the per-lane `SchedulerOutput` objects, the worker
builds one merged TT input, and the runner splits the output back by lane in
process. No process-level collectives are involved.

Lane mode reuses the non-DP TT async queue depth, but each queued item is a
merged multi-lane step; decode overlap uses the same steady-state checks, and
if any lane breaks them pending async decode work is drained before the next
step.

For single-execute models, `--data_parallel_size N` is transparently folded
into `N` in-process lanes. This covers models that declare
`folds_dp_into_lanes`, such as the Galaxy generators selected with
`TT_MODEL_CLASS_OVERRIDES`, and GPT-OSS selected by its model
architecture. The user-provided `--max_num_seqs M` remains the capacity per
lane, so the engine's global capacity becomes `N * M`.

Lane-DP does not currently support request-specific RoPE state, including mRoPE
vision models.

### Speculation in lane mode

A speculating lane launch runs the generic speculative path over the merged
lane batch, with one difference from the front-packed path: where the padding
rows sit. The lane decode batch is the slot batch, `lanes x per_lane` rows in
slot order, and a verify's candidate block is that batch widened to
`[lanes x per_lane, 1+K]`. The scheduled slots are its live rows and every
other slot, empty or holding a request the step did not schedule, is a
padding row (token 0 and position -1 in every column, no drafts,
`accepted_counts` 1), so the padding rows sit between the live rows rather
than after them. On a speculating launch an unscheduled occupied slot is
sent inactive on ordinary decode steps too, so a drafter's per-slot session
never advances for a request the step commits nothing for.
`TTLaneInputBatch._build_decode_input` builds the block through the
same `TTModelRunner._spec_decode_rows` the front-packed builder uses, and
records the scheduled slots on `TTModelInput.live_rows`; the accept walk,
the commit, the proposal and the sampling capture read rows through it and
assume nothing front-packed.

What follows from the layout:

- `spec_plan` is called with the folded `max_num_seqs`, the total across
  lanes, not one lane's share: one device launch verifies every lane's rows
  together, so that is the batch the verify cost is dimensioned against.
  `SpecPlan.k_by_rows` and `SpecPlan.draft_cap` read the live rows of the
  whole lane batch for the same reason.
- KV reservation is unchanged. Each lane's `TTScheduler` reserves the
  `K+1` lookahead positions per request for a model-owned drafter, as
  "Generic speculative decoding" above describes.
- A lane verify is submitted and read back exactly as a front-packed verify
  is, through `TTAsyncDecodeController.submit_decode` with no selective
  readback of the scheduled slots, because the walk reads the mode's whole
  `[B, 1+K]` return. Synchronously it finishes through the speculative tail
  of `_finish_front_packed_sync`; asynchronously
  `TTAsyncDecodeController.submit_async_lane_decode` routes it to the same
  deferred speculative path as a front-packed verify, which never overlaps
  the next step. A lane step with nothing to verify, on a model declaring
  `supports_narrow_decode`, is the ordinary lane decode and still asks the
  proposer afterwards, over the slot batch.
- The `supports_async_spec_decode` requirement for a launch that keeps async
  scheduling applies unchanged.

## Standard Multi-Process DP

Models that do not fold into lane-DP use upstream vLLM's standard
multi-process DP when started with `--data_parallel_size N`.

Each DP rank has:

- an independent engine core process
- its own `TTScheduler`, `waiting` queue, and `running` set
- its own KV cache
- its own TT worker and TT submesh

The ranks do not negotiate a shared batch mode. Each rank independently chooses
prefill or decode, executes a local TT batch, and updates only its own request
state. From the scheduling perspective, this is equivalent to running `N`
independent TT servers behind vLLM's DP request routing.

On a single host, the plugin discovers TT device groups at startup and assigns
one group to each rank through `TT_VISIBLE_DEVICES`. Discovery splits only the
chips that the server's own `TT_VISIBLE_DEVICES` selects. On PCIe-only hosts,
each group uses host-wide integer ids when `TT_VISIBLE_DEVICES` is unset or
lists only integers, and full PCI addresses when it lists any PCI address or
mixed entry. On hosts with ethernet-attached chips (such as N300/T3K),
discovery binds one whole card per rank and always names each card by its full
PCI address. Two DP servers on disjoint chip lists of one host therefore do not
share chips. Request routing binds each request to one rank; requests do not
migrate between ranks.

Each rank is a separate tt-metal process, so the worker also separates their
diagnostics before the first device open, using tt-metal's own variables
(`tt_metal/llrt/rtoptions.cpp`); the plugin adds none of its own:

| Variable | tt-metal meaning | Per rank `n` |
|---|---|---|
| `TT_METAL_INSPECTOR_RPC` | `0` disables the Inspector RPC server | read only |
| `TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS` | `host:port` the server listens on (default `localhost:50051`) | `host:port+n` |
| `TT_METAL_LOGS_PATH` | directory for everything tt-metal generates: inspector, watcher, dprint, profiler, NoC logs, reports (default: working directory) | `<inherited>/dp_rank_<n>` |
| `TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE` | shell command run on a dispatch timeout (tt-metal documents `./tools/tt-triage.py`) | the rank's Inspector host, port and log path inserted as quoted words after the `triage` / `triage.py` / `tt-triage.py` word |

Note the log layout: under standard DP everything that used to land in
`<TT_METAL_LOGS_PATH>/generated/...` lands in
`<TT_METAL_LOGS_PATH>/dp_rank_<n>/generated/...`, one tree per rank, so ranks
no longer overwrite each other's watcher, dprint or inspector files. Single-rank
and MPI launches keep the plain layout. The triage command stays the operator's:
one that already names an Inspector flag, or has no triage word, is left as
written with a warning that gives the rank's values. Without this all ranks
bind `localhost:50051`, and a triage run from a rank that lost the bind reads a
neighbouring rank's device list, which does not intersect its own
`TT_VISIBLE_DEVICES` set, so every dispatcher-backed dump is skipped. tt-metal
offsets these by rank only for MPI launches (tenstorrent/tt-metal#63345 asks
for a same-host equivalent, at which point this goes away). See
`utils/dp_lane_metal_env.py`.

vLLM's DP load balancer (`DPLBAsyncMPClient.get_core_engine_for_request`,
in the API server) picks the least-loaded rank, and each rank's prefix cache
is separate, so a prompt whose prefix an earlier request computed only hits
the cache on the rank that was sent it. With `dp_prefix_cache_routing`
(default `true`) the plugin applies the lane rule above to the ranks: the
request goes to the rank that was sent the most of its prompt, unless that
rank has no free slot while the least-loaded one has, or the prefill queued
ahead there outweighs the extra prefill the hit saves; among ranks sent the
same prefix the less loaded one is the candidate, and equal hits resolve on
load. The API server cannot read a rank's cache, so the plugin keeps its own
record of which rank each prompt block was sent to
(`vllm_tt_plugin.prefix_routing.PrefixCacheMirror`), hashed per cache block
over the identity inputs the KV cache manager folds into its block hashes,
where it folds them: the block's prompt tokens; the identifier and
block-relative offset of each multimodal item the block overlaps, as vLLM's
block hasher keys them, so a conversation that appends an image keeps the
identity of the blocks before it; and the request's `cache_salt`, which seeds
the chain. The mirror then pins the request through
`EngineCoreRequest.data_parallel_rank`, which the balancer honors ahead of its
own choice; a request the caller already pinned keeps its rank. The routing
only applies where a hit is possible: with prefix caching disabled no record
is kept, and a request the engine will not look up in its cache
(`skip_reading_prefix_cache`, which `prompt_logprobs` sets) is load-routed
while its blocks are still recorded for the requests after it. The record is
not told of an eviction, is cleared by a prefix-cache reset, and is per API
server, so `--api-server-count` above 1 routes on each server's own
dispatches. Queued prefill is estimated from the balancer's waiting count and
the uncached prompt tokens of the newest requests sent to that rank. `false`
leaves every request to vLLM's least-loaded routing.

For standard DP, `--max_num_seqs M` is the capacity of each rank. The plugin
does not multiply the rank-local model or KV-cache capacity by the number of
ranks.

Async decode is also rank-local. Each rank has its own queue and applies the
same steady-decode checks described above. One rank draining or switching to
prefill does not force the other ranks to do the same.

Standard DP does not currently support MoE models. Single-execute models that
need internal data-parallel lanes, such as GPT-OSS, are folded into lane-DP
instead.

## Non-DP vs Standard DP

| Topic | Non-DP TT | Standard multi-process DP |
| --- | --- | --- |
| Scheduler state | One local scheduler | One independent scheduler per rank |
| Batch type per step | Prefill-only or decode-only | Same, selected independently per rank |
| Queueing shape | One host-side in-flight queue | One host-side queue per rank |
| Prefill behavior | Synchronous-style | Synchronous-style per rank |
| Decode overlap | Yes, when steady | Yes, independently per rank |
| Shared batch-mode or model-data coordination | None | None |
| Execution payload | One local TT model input | One local TT model input per submesh |

## TT vs Upstream vLLM

### 1. Scheduling model

Upstream uses a generic token-budget scheduler.

The important property is that upstream scheduling is not organized around an explicit "prefill batch vs decode batch" split. A request simply has computed tokens and target tokens, and the scheduler assigns more token work subject to budgets and constraints.

That naturally supports:

- mixed progress across different requests in one step
- chunked prefill
- a more uniform scheduling model across backends

The current TT path is more constrained:

- it treats prefill and decode as separate batch modes
- it avoids mixed prefill+decode batches
- it allows chunked prefill only for models that declare support for it, and
  always on the prefill side of the split

### 2. Async queueing model

Upstream has a generic batch-queue path that lets the engine keep the executor fed before blocking on the oldest completed result.

That queueing model is backend-agnostic. It is mainly about executor pipelining.

TT inherits that idea, but changes the meaning of "async":

- in each TT engine process, useful overlap is limited to steady-state decode
- in lane-DP, each queued item is one merged multi-lane step
- in standard DP, every rank owns an independent queue

### 2a. Waiting model

Upstream generic async queueing is mostly expressed as futures around executor work.

The TT path adds more explicit decode-completion bookkeeping:

- a background output thread in uniprocess mode, or blocking output handling inside the worker process in multiprocess mode
- TT decode completion events
- a lock-protected queue of completed decode steps that are applied later

So compared with upstream, TT has more explicit "submit now, finalize later, apply later" logic around decode completion.

### 3. Sampling boundary

In upstream vLLM, execution and token sampling are more naturally separable.

In the TT path, more of the decode and sampling behavior is bundled into TT-specific execution handling because the device/host readback path and device-sampling path are part of the TT execution contract.

This is one reason TT needs extra execution helpers instead of using only the generic upstream engine path.

### 4. DP behavior

Standard TT DP uses upstream vLLM's independent per-rank engine model. TT adds
device discovery and submesh assignment, but it does not add per-step
cross-rank scheduling or execution collectives.

Single-process lane-DP is TT-specific because one engine coordinates several
device lanes. It adds:

- static request-to-lane assignment
- one prefill/decode mode shared by all in-process lanes
- merging lane scheduler outputs into one TT input
- splitting the merged result back into lane-local scheduler state
- conservative all-lane checks before allowing steady decode overlap

## Practical Takeaways

If you want the most accurate mental model for the current TT stack, use this:

- The scheduler is local, but TT execution rules are specialized.
- TT prefill and decode are treated as different batch modes.
- Async mainly means decode overlap, not fully async end-to-end execution.
- Each engine process uses a local queue of in-flight steps.
- Standard DP ranks schedule and execute independently.
- Lane-DP coordinates multiple schedulers only within one process.
- Upstream vLLM scheduling is more general and less phase-constrained than the
  TT path.

That is why TT keeps a specialized scheduler and model-runner path while still
using upstream's engine and standard DP structure where possible.
