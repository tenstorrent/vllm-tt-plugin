# Model Capabilities

A TT model class declares which plugin features it supports in a
`model_capabilities` dict. The plugin enables a feature only when the class
declares it, so a new model opts in here, with no edit to the plugin. A
capability left out counts as `False`.

```python
class MyModelForCausalLM(Generator):
    model_capabilities = {
        "supports_sample_on_device": True,
        "supports_async_decode": False,
        "supports_prefix_caching": False,
        "supports_chunked_prefill": True,
        "supports_tt_lane_dp": True,
        "supports_topk_logprobs": False,
        "supports_model_owned_rope_deltas": False,
        "accepts_prefill_occupied_slots": False,
        "has_row_local_kv_cache": False,
    }
```

## Capabilities

| Capability | Declare it when the model... | Without it |
| --- | --- | --- |
| `supports_sample_on_device` | Runs the full on-device sampling pipeline. | Requesting `sample_on_device_mode` fails at startup. |
| `supports_async_decode` | Supports split decode submission: `decode_forward(..., read_from_device=False)` followed by `read_decode_output(..., async_read=True)`. | `--async-scheduling` is turned off with a warning. |
| `supports_prefix_caching` | Can reuse KV blocks across requests that share a prompt prefix. | Prefix caching is turned off. It is also turned off for sliding-window models, whatever is declared. |
| `supports_chunked_prefill` | Can resume a prefill: `prefill_forward` gets a nonzero `start_pos` (the first position of the chunk) and continues from the KV already in the paged cache, as a tt-metal `chunk_start_idx` prefill does. | Chunked prefill is off and `max_num_batched_tokens` is raised to `max_model_len`, so a full prompt is one prefill. |
| `supports_tt_lane_dp` | Drives data parallelism inside one process on one shared device execute: `initialize_vllm_model` gets `tt_data_parallel=N` and the global batch `N * max_num_seqs`. | `--data_parallel_size N` runs as `N` separate engine processes, each with its own submesh. |
| `supports_topk_logprobs` | Returns top-32 logprobs from device as a `(logprobs, indices)` tuple (`use_topk_logprobs=True`). | Requests for top-N logprobs fall back to host sampling. |
| `accepts_prefill_occupied_slots` | Takes `occupied_slots` in `prefill_forward` (lane DP only): the global slots that other live requests hold, i.e. the step plan's assigned rows minus the ones being prefilled. An empty list means the prefill has the device to itself, which a model can use to spread one prompt over the whole device. | `prefill_forward` gets no `occupied_slots`. |
| `supports_model_owned_rope_deltas` | Uses M-RoPE (`mrope_section` in its config) but applies each request's position delta itself: `prefill_forward` returns logits only, not `(logits, rope_deltas)`, and `decode_forward` gets no `rope_deltas_all_users`. A text-only model qualifies trivially, since its deltas are always 0. | The plugin tracks the deltas per request, which lane DP cannot do yet, so an M-RoPE model fails in lane DP. |
| `has_row_local_kv_cache` | Keeps each lane row's KV in a cache of its own instead of vLLM's paged pool, so a prefix-cache hit is real only on the row whose KV holds those tokens. Under lane DP the coordinator then records the prompt each row's KV holds, sends a request to the free row of its lane with the longest matching prefix, and caps the hit there; `prefill_forward` gets a nonzero `start_pos` only for KV that row really has. Needs `supports_prefix_caching`. | A hit counts any block the lane cached, which for such a model may be on another row. Declared without lane DP, prefix caching is turned off. |

Chunked prefill, lane DP and top-K logprobs were keyed on model names before
these capabilities existed. A class that does not declare one of the three
still gets the old behaviour, with a deprecation warning:

- `supports_chunked_prefill`: HF `model_type` `gemma4` or `gemma4_unified`.
- `supports_tt_lane_dp`: class name `GptOssForCausalLM`, or
  `TT_LLAMA_TEXT_VER=llama3_70b_galaxy` / `TT_QWEN3_TEXT_VER=qwen3_32b_galaxy`.
- `supports_topk_logprobs`: HF `model_type` `gpt_oss`.

A declared value always wins over these rules. They are removed once tt-metal
declares the capabilities on Gemma4, GPT-OSS and the Galaxy generators (see
`src/vllm_tt_plugin/capabilities.py`).

## Fabric router config

A model class that needs non-default fabric routers (for example a larger
fabric packet payload for its collectives) defines a class method
`fabric_router_config(vllm_config)` that returns a `ttnn.FabricRouterConfig`,
or `None` for the default. The worker calls it before it opens the mesh and
passes the result to `ttnn.set_fabric_config`. A class without the method, or
a mesh without fabric, keeps the default routers.

## Model types `transformers` does not know yet

vLLM reads a model's config through `transformers.AutoConfig`. If the pinned
`transformers` does not know the model's `model_type`, add a config shim to
`_TT_CONFIG_SHIMS` in `src/vllm_tt_plugin/entrypoints.py`:

```python
_TT_CONFIG_SHIMS = {
    "qwen4_exp": (
        "models.demos.qwen38_flash_next.tt.qwen4_exp_config:register_qwen4_exp_config"
    ),
}
```

The function registers the config classes with `AutoConfig`. The plugin calls
it at startup in every vLLM process, and only while `transformers` lacks the
model type, so a `transformers` upgrade retires the shim. A shim that is missing
from the installed tt-metal, or fails, is skipped and every other model still
loads.

To register the model class itself, add it to `register_tt_models()` in
`src/vllm_tt_plugin/platform.py` or ship it as an `EXTRA_MODELS_DIR` bundle (see
the README).
