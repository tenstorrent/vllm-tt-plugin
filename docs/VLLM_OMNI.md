# vLLM-Omni

[vLLM-Omni](https://github.com/vllm-project/vllm-omni) serves a model as a
pipeline of stages, each its own engine, with `vllm serve <model> --omni`. With
vLLM-Omni installed beside the plugin, a stage can run on TT hardware: the
plugin supplies vLLM-Omni's platform, the stage workers and runners, and a
generic single-stage pipeline for TT LLMs. Nothing in vLLM or vLLM-Omni is
patched.

The plugin does not depend on vLLM-Omni; the `vllm_tt_plugin.omni` package is
loaded only through vLLM-Omni's own entry points.

## Installation

Install vLLM and the plugin as usual ([Installation](INSTALLATION.md)), then,
from the repository root and in the same environment:

```bash
source docs/install-vllm-omni.sh
```

The script installs the vLLM-Omni release aligned with the pinned vLLM
(0.34.0) and its common requirements, keeping the environment's `torch`,
`numpy` and `transformers` as installed. Like `docs/install-vllm-tt.sh`, source
it; do not execute it.

## Serving a TT LLM

vLLM-Omni serves only a model that resolves to a registered pipeline, and
registers none for a plain text LLM. The plugin registers `tt_llm`: one
autoregressive stage, text output, running the model's TT architecture as plain
`vllm serve` does (`TT` plus the checkpoint's architecture, including
`EXTRA_MODELS_DIR` bundles). Select it in a deploy config;
[examples/omni/tt_llm.yaml](../examples/omni/tt_llm.yaml) is a starting point:

```bash
MESH_DEVICE=P150 vllm serve meta-llama/Llama-3.1-8B-Instruct --omni \
    --deploy-config examples/omni/tt_llm.yaml
```

TT options that plain `vllm serve` takes through `--additional-config` go under
the stage's `additional_config` in the deploy config.

## Stage requirements

Every TT stage:

- runs vLLM-Omni's Model Runner V2 configuration (the only one vLLM-Omni 0.34
  accepts) with Omni's scheduler-side transport: Omni's scheduler moves
  payloads between stages, and the TT runner opens no connector. A pipeline
  that declares `supports_native_mrv2_data_plane` is refused, so TT stages use
  TT pipelines, not the upstream pipelines that declare it;
- needs `async_scheduling: false`. vLLM-Omni defaults a stage to async
  scheduling, so the deploy config sets it.

A generation stage, such as an audio decoder, also needs `async_chunk: true`.

| Stage type | Worker | Scheduler | Runner |
|---|---|---|---|
| Autoregressive (`ar`) | `TTOmniARWorker` | `TTOmniARScheduler` (Omni's AR scheduler over `TTScheduler`) | `TTOmniARModelRunner` over `TTModelRunner` |
| Generation | `TTOmniGenerationWorker` | Omni's `OmniGenerationScheduler` | `TTOmniGenerationModelRunner`, no token KV cache |

`TTOmniPlatform` selects the workers; the scheduler pairing replaces the
scheduler vLLM-Omni writes into each stage with the one its worker declares.
Each stage process is confined to its `devices` through `TT_VISIBLE_DEVICES`.

## Stage inputs and outputs

### Stage inputs

A stage model that declares `supports_stage_inputs` receives each request's
`additional_information` on prefill
([stage inputs](MODEL_LIFECYCLE.md#stage-inputs)).

### Stage outputs

An autoregressive stage model that declares `supports_stage_outputs`
publishes one stage frame per decode step
([stage outputs](MODEL_EXECUTION.md#stage-outputs)). Under vLLM-Omni a frame's
`data` is the stage's nested Omni payload, for example a talker frame:

```python
{
    "codes": {"audio": codes},  # int64, [1, num_codebooks]
    "meta": {"codec_frame_valid": torch.ones(1, dtype=torch.int8)},
}
```

The runner flattens it to Omni's wire keys (`codes.audio`,
`meta.codec_frame_valid`) and returns it as that request's row of
`multimodal_outputs` and `inter_stage_outputs`. A stage that publishes no
frames, such as a text LLM, returns vLLM's output unchanged.

A generation stage model returns `multimodal_outputs` as a mapping of keys to
one entry per scheduled request, and receives finished request IDs through
`on_requests_finished`.

## Limits

- No diffusion stages: vLLM-Omni's diffusion engine has its own worker and
  runner, for which the plugin supplies no TT version.
- Synchronous scheduling only, so TT async decode is off in a vLLM-Omni stage.
- An autoregressive stage runs one-token steps: no block output and no
  speculative decoding.
