# Configuration

Plugin options passed through `--additional-config`, device sampling, structured
outputs, fabric, and KV cache capacity.

TT options are passed through vLLM's generic additional config namespace:

```bash
--additional-config '{"tt": {"sample_on_device_mode": "all"}}'
```

Plugin code reads this through `vllm_tt_plugin.config.get_tt_config()`, which
returns `vllm_config.additional_config["tt"]`.

Common options:

| Key | Purpose |
| --- | --- |
| `sample_on_device_mode` | Select on-device sampling mode, currently `all` or `decode_only` when supported by the model. |
| `seeded_sampling_policy` | `auto` (default) or `host`. Select host sampling for submitted seeded requests during prefill and decode; affects the whole submitted forward. Single-token-output models only; incompatible with speculative decoding. |
| `trace_mode` | Control TT tracing: `all`, `decode_only`, or `none`. Default: `all`. |
| `enable_model_warmup` | Warm up the model before the server reports healthy. Default: `true`. |
| `trace_region_size` | Trace region size for TT runtime tracing. |
| `worker_l1_size` | Worker L1 size override. |
| `l1_small_size` | Small L1 size override. |
| `fabric_config` | Fabric config such as `DISABLED`, `FABRIC_1D`, `FABRIC_2D`, `FABRIC_1D_RING`, `FABRIC_2D_TORUS_XY`, or `CUSTOM`. Any `ttnn.FabricConfig` name is accepted. Overrides model defaults; otherwise defaults to Wormhole Galaxy `FABRIC_1D_RING`, Blackhole Galaxy `FABRIC_2D_TORUS_XY`, other multi-device `FABRIC_1D`. |
| `fabric_reliability_mode` | Fabric reliability mode, such as `STRICT_INIT` or `RELAXED_INIT`. |
| `dispatch_core_axis` | Dispatch core axis, `row` or `col`. |
| `always_compat_sampling` | Use the host logits processor and sampler path even when not required by the batch. Default: `false`. |
| `decode_interleave_enabled` | Insert decode-only steps into a run of consecutive prefill steps, so a running request's inter-token latency does not scale with another request's prompt length. Default: `true`. |
| `decode_interleave_prefill_steps` | Consecutive prefill steps allowed before one insertion. Raise it to favor time to first token, lower it to favor inter-token latency. Default: `2`. |
| `decode_interleave_decode_steps` | How many decode-only steps one insertion runs. Reaching this count stops the policy choosing decode; it never forces a prefill step. Does not loosen the latency bound; buys more decode progress per insertion, and more cheaply than a shorter prefill run does. Default: `1`. |
| `lane_prefix_cache_routing` | Lane mode only (`folds_dp_into_lanes`): route a new request to the lane that already holds the most of its prompt in its prefix cache, unless that lane has no free running slot while the least-loaded one has, or the prefill queued ahead there outweighs the prefill the hit saves. `false` keeps plain least-loaded routing. Default: `true`. |
| `dp_prefix_cache_routing` | Adds prefix-cache awareness to vLLM's load-aware routing for standard DP (see [Data parallelism](SCHEDULING.md#standard-multi-process-dp)). Default: `true`; set to `false` to keep upstream routing. |
| `optimizations` | Select model/runtime optimization profile, such as `accuracy` or `performance`. |
| `register_test_models` | Register non-production TT test models for infrastructure tests. Default: `false`. |

## Default top-k for device sampling

The TT device sampler draws only from the 32 most probable tokens. A model class declares this limit as `max_device_top_k` (see [sampling capabilities](MODEL_CAPABILITIES.md#sampling-and-async-capabilities)). When a request has a temperature above 0 and a `top_k` that is unset or above the limit, the plugin samples the whole batch on host for that step. Host sampling reads back the full-vocabulary logits on every decode step, so decode is much slower than with device sampling.

A model that declares `supports_device_full_vocab_sampling` is the exception for unrestricted requests. When every sampled row of the batch has no `top_k`, `top_p` 1 and a temperature from 2^-64 to 2^64, and no row has a request seed or asks for logprobs, the plugin keeps the batch on device and the model samples it exactly over the whole vocabulary. A request with `top_k` of 32 or less still samples on device with the bounded top-k sampler. Other filtered requests, for example `top_k: 64`, or `top_p: 0.9` without `top_k`, sample on host, and so does a batch that mixes unrestricted and filtered requests.

Most requests do not set `top_k`: the OpenAI Python client has no `top_k` argument, and `vllm bench serve` sends no sampling parameters. vLLM then uses the default from the model's `generation_config.json`. Llama 3.1, Llama 3.3 and GPT-OSS define no `top_k` default, which means all tokens. Gemma 3 and Gemma 4 define `top_k: 64`. So with these models, every request that does not set `top_k` samples on host.

To keep these requests on the device, start the server with a default `top_k` equal to the device limit:

```bash
--override-generation-config '{"top_k": 32}'
```

vLLM merges this value into the model's default sampling parameters. It applies only to requests that do not set `top_k`. A request that sets its own `top_k` keeps it, and a value above 32 still samples on host.

Use this setting when all of these are true:

- `sample_on_device_mode` is set, and the model supports device sampling on the mesh.
- The model's default temperature is above 0. Greedy requests do not use `top_k`.
- The model's default `top_k` is unset or above 32.
- The model does not declare `supports_device_full_vocab_sampling`, or its default sampling is filtered (`top_k` above 32 or `top_p` below 1). With the capability, unrestricted requests already sample exactly on device, and the override would turn them into the top-32 approximation.

Do not use it when the model's default `top_k` is 32 or less, for example Qwen3 (`top_k: 20`). The override replaces the model default, so it would widen it. Do not use it when the server samples on host, because it then only changes the distribution and does not make decode faster.

The setting is an approximation: "all tokens", or 64 for Gemma, becomes the 32 most probable tokens. A client that needs the model's full distribution sets `top_k` in the request (for example `extra_body={"top_k": 0}` with the OpenAI client). Without `supports_device_full_vocab_sampling` that request samples on host; with it, it samples on device when its batch qualifies (see above).

Some model classes do not declare `max_device_top_k`, for example the tt-metal `models/demos/gemma4` and `models/demos/llama31_8b_qb2` classes ([tenstorrent/tt-metal#60365](https://github.com/tenstorrent/tt-metal/issues/60365)). For them, the plugin does not route by `top_k`, and the device sampler changes any `top_k` above 32 to 32 without a message. The setting is still recommended for these models: the request then asks for what the device does.

## Structured Output Sampling

Structured-output decode can use TT device sampling on models that declare
`supports_device_grammar`. It is off by default. To enable it, set a
`sample_on_device_mode`. The example also sets
the [default top-k](#default-top-k-for-device-sampling), because requests
without `top_k` to the default Llama model would otherwise sample on host:

```bash
MESH_DEVICE=T3K \
python examples/server_example_tt.py \
  --override-generation-config '{"top_k": 32}' \
  --additional-config '{"tt": {"sample_on_device_mode": "decode_only"}}'
```

Device grammar works with and without async scheduling. Under async scheduling
steady structured decode can overlap token readback and host grammar updates
with the next forward. Sampling waits for that step's grammar mask; transitions
that require current host state still drain pending work before the forward.

| Step | Sampling path |
| --- | --- |
| Structured prefill | Host sampling |
| Eligible structured decode | TT device sampling after the sample-time grammar mask arrives |
| Structured decode with logprobs, another host-only sampling option, or no effective device-grammar support | Host sampling |

Eligibility also requires a compatible runtime sampler (not row-sharded),
model warmup when tracing, and no logprobs (including `logprobs=0`) or other
host-only sampling option. The ordinary device-sampling limits,
`max_device_top_k` and `supports_device_penalties`, also apply. Eligibility is
batch-wide: one ineligible request moves the whole decode step to host
sampling. Block-output models reject structured outputs rather than falling
back.

Fallback is selected before forward submission. Once an eligible decode is
submitted with deferred device sampling, its sample-time grammar mask must be
present and valid. A missing mask or a device-sampling failure is terminal for
that runner and requires recovery/restart; it is not retried on host, because
the device decode and sampler state may already have advanced. One exception:
under async scheduling, a request that finished while the step was in flight
has no mask row. Its row samples unrestricted and vLLM drops the token.

With `VLLM_LOGGING_LEVEL=DEBUG`, each device-grammar step logs
`TT device grammar sampling active`. See
[`docs/SCHEDULING.md`](SCHEDULING.md#when-steady-async-decode-is-allowed)
for the execution flow and
[`docs/MODEL_CAPABILITIES.md`](MODEL_CAPABILITIES.md#sampling-and-async-capabilities)
for the capability contract. Model authors implement the
[device grammar contract](DEVICE_GRAMMAR_CONTRACT.md).

## Custom logits processors

Classes named by `--logits-processors`, and processors installed under the `vllm.logits_processors` entry-point group, must implement vLLM's V2 interface, `vllm.v1.worker.gpu.sample.logits_processor.LogitsProcessor`. `TTModelRunner` refuses any other class when it starts. While custom processors are loaded, every step samples on the host. The host sampler applies them after the penalties and before temperature, `min_p`, top-k and top-p.

A request keeps its processor slot, and the processors' per-request state, from its admission until it finishes, is preempted, or comes back in a `scheduled_new_reqs` entry, as in vLLM's V2 runner. `add_request` runs once per such lifetime; a step that does not schedule the request does not call it again. The `req_states` buffers are host tensors: `.gpu`, `.cpu` and `.np` name the same storage.

The processors see only the rows whose sampled token the runner keeps, each at its request's last committed position. A request that a step does not schedule is not shown, as in vLLM's V2 runner. A request whose step prefills an intermediate chunk of its prompt is not shown either, but vLLM's V2 runner shows it. The TT runner does not sample a step in which every row is an intermediate chunk, so if it showed intermediate chunks, the number of `apply` calls for a request would depend on the other requests in its steps.

Custom processors from either source are refused with speculative decoding and with block-output models.

## Model Fabric Configuration

A model class may declare `model_capabilities["fabric_config"]` as a dictionary
of keyword arguments to `ttnn.set_fabric_config`, using TTNN enums and config
objects directly. For example:

```python
model_capabilities = {
    "fabric_config": {
        "config": ttnn.FabricConfig.FABRIC_1D_RING,
        "num_planes": 2,
    },
}
```

The worker applies hardware defaults, then the model's dictionary, then explicit
`fabric_config` and `fabric_reliability_mode` launch overrides. It forwards the
result with `ttnn.set_fabric_config(**fabric_kwargs)` before opening the mesh.
Any TTNN fabric argument is supported, including `router_config`; TTNN validates
the arguments. The plugin does not mutate the model's dictionary or store its
TTNN objects in the serialized vLLM configuration. Single-device meshes do not
initialize fabric. Models without this capability keep the hardware defaults.

## `max_model_len` And KV Cache Capacity

TT does not profile device memory. `get_num_available_blocks_tt()` instead
derives a block count from the model's `max_tokens_all_users`, a per-model,
per-device token budget declared by the model class in tt-metal
(`get_max_tokens_all_users`, default 131072, sometimes exposed as an environment
override such as `GEMMA4_MAX_TOKENS_ALL_USERS`), plus headroom for vLLM's
worst-case block allocation and for sliding-window groups on hybrid models.
`TTWorker.determine_available_memory()` publishes that count both as
`cache_config.num_gpu_blocks_override` and as an equivalent byte budget. The
latter is what reaches the engine-side KV planner, which in standard DP runs in
a different process from the worker that set the override.

That pool is the budget shared by *all* concurrent requests. It is set
independently of `max_model_len`, the *per-request* context limit, except that
eligible hybrid models raise it to admit one `max_model_len` request (see
below). Since vLLM
sizes and validates the KV cache against it, the two must be chosen together:

| `--max-model-len` | Behavior |
| --- | --- |
| numeric, fits the pool | Used as given. Maximum concurrency is roughly `pool / max_model_len`. |
| numeric, exceeds the pool | Startup fails in `get_kv_cache_configs` with the estimated maximum servable length. Block-output models fail earlier, in the TT worker: they must fit `max_model_len` plus one output canvas. Lower `--max-model-len` or raise `max_tokens_all_users`. Eligible hybrid models are the exception: those that set `_HYBRID_KV_CACHE_GROUPS_ENABLED` and whose `get_kv_cache_spec` hook returns a nonempty spec. For them the TT worker raises the pool to the smallest size upstream admits for one `max_model_len` request, plus the output reservation, and logs the change. That pool must still fit device memory, which TT does not profile; KV allocation fails at startup if it does not. With chunked prefill off, every sliding-window group is sized at the full context, so the raised pool can be several times `max_model_len`. |
| `-1` | vLLM auto-fits `max_model_len` to the pool and syncs the result to the workers and the API-server process. For block-output models the TT worker fits `max_model_len` to the pool minus one output canvas before vLLM's auto-fit runs. |
| omitted | vLLM uses the HF-derived value. Startup fails if that value exceeds the pool, except for eligible hybrid models, which raise the pool as in the numeric case. |

Explicit `-1` auto-fit picks the largest length that fits **one** request, so it
lands at roughly the whole pool with maximum concurrency `1.00x`: a single long
request can occupy the entire KV cache and stall the rest. Prefer an explicit
positive `--max-model-len` for serving, sized around
`max_tokens_all_users / max_num_seqs`, and treat auto-fit as a convenience for
one-off runs.

## Chunked prefill

Chunked prefill is gated on the model's declared capability, not on a
`model_type` allowlist. vLLM enables it by default; pass
`--no-enable-chunked-prefill` to opt out. When it stays on,
`max_num_batched_tokens` is left as vLLM set it (2048 for `vllm serve` /
`server_example_tt.py`, 8192 for `LLM()`, or an explicit
`--max-num-batched-tokens`). When it is disabled, a `max_num_batched_tokens`
smaller than `max_model_len` is raised to `max_model_len`, and so is a set
`max_num_scheduled_tokens`, so a full prompt still fits in one step. Resume offsets need an
alignment that depends on the model's program config and on the length of
each remaining span, and the tt-metal generator corrects them itself.

## API-server TTFT levers

Two environment variables cut API-server work before a request's first token.
Both are off unless set. Each one patches a vLLM frontend function when the
plugin registers, and keeps the output text the same. If a patch cannot be
applied, the plugin logs a warning and serves with vLLM's own function.
The names stay outside vLLM's reserved `VLLM_` prefix, so vLLM's environment
validation, including `--fail-on-environ-validation`, accepts them.

| Variable | Effect |
| --- | --- |
| `TT_DETOK_PRIME_TAIL=N` | Prime the incremental detokenizer with a prompt tail of at least `N` ids instead of every prompt id. The tail grows (up to `N + 64` ids) until it decodes to text that does not start inside a character. A prompt that ends inside a character, a missing tokenizer, or a decoder that is not a plain ByteLevel decoder keeps full priming. `0` or unset: off. `file:PATH`: read `N` from `PATH` at each new request. |
| `TT_HARM_CACHE=1` | Cache the Harmony render of a chat conversation per message (LRU, at most 256 MiB of keys and token arrays), so a multi-turn request renders only its new messages. A request with a system or developer message after the leading ones uses the stock render. A request with a `cache_salt` (chat or Responses) uses the stock render and neither reads nor fills the cache. The cache is shared by all requests of the API server process and keeps the text of each cached message, in its key, until LRU eviction or process exit. If vLLM's `OnlineRenderer` lacks the methods through which the plugin sees a request's salt, the cache stays off and the plugin logs a warning. `2`: render both ways, serve the stock render, and log any token mismatch. `0` or unset: off. `file:PATH`: read the mode from `PATH` at each request. |

The priming cost grows with the prompt (about 4 ms at 8K prompt tokens and
66 ms at 128K), and the Harmony render grows with the conversation history.
