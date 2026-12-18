# Supported models

The plugin registers model adapters with vLLM at startup. Each adapter
implements model execution on Tenstorrent hardware. If a built-in adapter
already serves your checkpoint, no extra registration is needed.

vLLM reads `architectures` from the checkpoint's `config.json`. The plugin
adds `TT` to any unprefixed name when looking up the adapter. For example,
it looks up `CohereForCausalLM` as `TTCohereForCausalLM`.

The plugin registers TT architectures in descending order of priority.

1. [Class overrides](#selecting-a-serving-class-tt_model_class_overrides)
   (`TT_MODEL_CLASS_OVERRIDES`) replace existing registrations.
2. [Model bundles](#registering-models-dynamically-extra_models_dir)
   (`EXTRA_MODELS_DIR`) skip TT names that already have an adapter.
   Bundles can also supply Transformers configurations.
3. [Built-in registrations](#built-in-registrations) supply defaults for any
   remaining TT names.

## Built-in registrations

The [model registry](../src/vllm_tt_plugin/model_registry.py) stores lazy
imports. Check your tt-metal revision for the adapter, supported checkpoints,
device mesh, sequence limits and launch settings before serving.

| Family | Model | TT architecture | Serving notes |
|---|---|---|---|
| **Z.ai GLM** | GLM-5.3-Flash | `TTGlm5NextForConditionalGeneration`, `TTGlm5NextForCausalLM` | Stack adapter on Blackhole Galaxy |
| **Google Gemma** | Gemma 4 | `TTGemma4ForCausalLM`, `TTGemma4ForConditionalGeneration`, `TTGemma4UnifiedForConditionalGeneration` | Text-only default. See [speculative adapters](SPECULATIVE_DECODING.md). |
| | DiffusionGemma | `TTDiffusionGemmaForBlockDiffusion`, `TTDiffusionGemmaForCausalLM` | [Block output](diffusion-gemma.md). These aliases remain active with built-ins disabled. |
| | Gemma 3 | `TTGemma3ForConditionalGeneration` | Multimodal |
| **Alibaba Qwen** | Qwen3.8, 3.6 and 3.5 dense | `TTQwen3_5ForConditionalGeneration` | Blackhole Qwen36 adapter |
| | Qwen3.6-35B-A3B | `TTQwen3_5MoeForConditionalGeneration` | Same adapter, sparse MoE on P150x4 |
| | Qwen 2.5-VL and Qwen 3-VL | `TTQwen2_5_VLForConditionalGeneration`, `TTQwen3VLForConditionalGeneration` | Vision-language |
| | Qwen 2.5 and Qwen 3 | `TTQwen2ForCausalLM`, `TTQwen3ForCausalLM` | Text |
| | Qwen3-ForcedAligner-0.6B | `TTQwen3ASRForcedAlignerForTokenClassification` | Word timestamps via token classification. Use `--runner pooling` with a tt-metal revision containing the [forced aligner adapter](https://github.com/tenstorrent/tt-metal/blob/98cca6bacf549778d671fd5c6915ec7449a1c072/models/demos/audio/qwen3_asr/tt/generator_vllm.py). |
| **Hy4** | Hy4-preview and Hy4 | `TTHYV4ForCausalLM` | Text on Blackhole Galaxy. See launch requirements below. |
| **LG AI Research EXAONE** | EXAONE 4.5 33B | `TTExaone4_5_ForConditionalGeneration` | Text decoder only on P150x8. Set `--max-model-len 131072` for the sliding-window prefill limit. |
| **Aleph Alpha Kolibri** | Kolibri-1 | `TTKolibri1ForCausalLM` | Also registers `Kolibri1ForCausalLM` and the `kolibri1` config. See [output parsers](SERVING.md#model-output-parsers). |
| **OpenAI GPT-OSS** | GPT-OSS 20B / 120B | `TTGptOssForCausalLM` | Text |
| **DeepSeek** | DeepSeek V3 | `TTDeepseekV3ForCausalLM` | Text |
| **Meta Llama** | Llama 3.3 / 3.2 / 3.1 | `TTLlamaForCausalLM` | Text |
| | Llama 3.2 Vision | `TTMllamaForConditionalGeneration` | Multimodal |
| **Mistral** | Mistral and Mistral 3 | `TTMistralForCausalLM`, `TTMistral3ForConditionalGeneration` | Text and multimodal, respectively |
| **Cohere Command** | Command-R 35B | `TTCohereForCausalLM` | Text on Blackhole QuietBox 2 |

For Hy4-preview use tt-metal branch `hy4-preview/dev`. For text-only Hy4 use
`hy4/dev`. Both require `--block-size 8192`, `HY4_VLLM_POOL_FRAMES` and
`HY4_VLLM_MODEL_ARGS`. Set `"key_slots": "frame"` for direct-DRAM NIXL
transfer. The multimodal `HYV4VLForConditionalGeneration` has no built-in entry.

## Registering models dynamically (`EXTRA_MODELS_DIR`)

Instead of adding a hard-coded line to `model_registry.py`, a model can be registered at
startup by dropping a **bundle folder** under a directory named by the
`EXTRA_MODELS_DIR` environment variable. Each subfolder holds a `vllm_metadata.json`
and the adapter class (plus its dependencies):

```text
$EXTRA_MODELS_DIR/
  my-model/
    vllm_metadata.json      # {"arch": "<HFArch>", "main_class": "module:Class", ...}
    <adapter class + deps>
```

The plugin checks `arch` and the `module.path:ClassName` format of `main_class`
before adding a bundle to `sys.path` or registering its configuration. Invalid
metadata for either field triggers one warning and skips that bundle.
The adapter itself loads lazily.

At import time the plugin scans `EXTRA_MODELS_DIR`, appends each valid folder to `sys.path`
(so an installed package of the same name is never shadowed), and registers `arch`
under the plugin's `TT`-prefixed convention (`TT<HFArch>`) pointing at `main_class`.
This lets a distribution tool (e.g. `tt-kernel`) deliver a ready-to-serve model with no
source edit to the plugin. The built-in map above stays enabled by default; set
`TT_VLLM_BUILTIN_MODELS=0` to disable ordinary built-ins.

### Bundles shipped with tt-metal

Set `TT_METAL_HOME` to your tt-metal checkout and include it on `PYTHONPATH`.
Point `EXTRA_MODELS_DIR` at the **parent** of the bundle folders. The plugin
scans immediate children only. For the QuietBox 2 adapters, use

```bash
export EXTRA_MODELS_DIR="$TT_METAL_HOME/models/demos"
```

| Bundle folder | Registered TT architecture |
|---|---|
| `gemma4_26b_a4b_qb2` | `TTGemma4A4BForCausalLM` |
| `gemma4_31b_qb2` | `TTGemma4QB2ForCausalLM` |
| `granite42_30b_qb2` | `TTGraniteForCausalLM` |
| `k2_horizon_7b_qb2` | `TTK2HorizonForCausalLM` |
| `muse_glimmer_30b_qb2` | `TTMuseGlimmerForConditionalGeneration` |
| `qwen38_27b_qb2` | `TTQwen38ForCausalLM` |

If the checkpoint would select a different adapter, specify the bundle's
architecture at launch. For example, the Gemma 4 31B QuietBox 2 recipe uses
`--hf-overrides '{"architectures":["TTGemma4QB2ForCausalLM"]}'`.
Check each bundle's README for its launch arguments.

PaddleOCR-VL 1.6 on P150 ships under a separate parent directory.
Set `EXTRA_MODELS_DIR="$TT_METAL_HOME/models/demos/blackhole/paddleocr_vl/vllm_bundle"`
to register `TTPaddleOCRVLForConditionalGeneration`.

### Custom bundle metadata

Kolibri-1 already has a built-in registration. To supply its configuration
and adapter with built-ins disabled, save this example as
`$EXTRA_MODELS_DIR/kolibri/vllm_metadata.json`.

```json
{
  "arch": "Kolibri1ForCausalLM",
  "main_class": "models.autoports.aleph_alpha_kolibri_1_bf16.tt.generator_vllm:KolibriForCausalLM",
  "hf_config": "kolibri1",
  "register_bare_arch": true
}
```

Both extra fields are optional.

- `hf_config` accepts a model type such as `"kolibri1"` when a plain
  Transformers `PretrainedConfig` can read the checkpoint fields. For custom
  logic, use `"configuration_kolibri1:Kolibri1Config"` to import a
  `PretrainedConfig` subclass and register its nonempty `model_type`.
  The plugin imports the config module during registration, so use trusted
  bundles. Invalid values (including `null`), import errors and registration
  errors produce a warning. Adapter registration continues, but loading the
  checkpoint still requires a valid config.
- `register_bare_arch: true` also registers the unprefixed `arch` when vLLM
  needs it before the platform adds `TT`. This replaces an upstream vLLM
  entry while preserving operator overrides and earlier bundle aliases.
  Supply the unprefixed architecture to register both names.

## Selecting a serving class (`TT_MODEL_CLASS_OVERRIDES`)

Choose the override based on what you want to change for this launch.

| Goal | Option | Gemma 4 example |
|---|---|---|
| Select a different architecture | `--hf-overrides` updates the loaded Hugging Face configuration for this model. | Set `architectures` to `["TTGemma4QB2ForCausalLM"]` to select the [QuietBox 2 bundle](#bundles-shipped-with-tt-metal). |
| Change the class behind an architecture | `TT_MODEL_CLASS_OVERRIDES` updates the process-wide registry. | Keep `TTGemma4ForCausalLM` and select the dFlash adapter. |

You can combine both options. The architecture selected by `--hf-overrides`
must have a registered adapter. For a bundled adapter, set `EXTRA_MODELS_DIR`
so the plugin registers it at startup.

For example, to switch `TTGemma4ForCausalLM` to dFlash, set the class override.

```bash
export TT_MODEL_CLASS_OVERRIDES="TTGemma4ForCausalLM=models.demos.gemma4.tt.generator_vllm:Gemma4DFlashContractForCausalLM"
```

Pair this class with the [custom drafter settings](SPECULATIVE_DECODING.md).
Comma-separate several entries. Each is `Architecture=module.path:ClassName`.

Four things an operator needs to know:

1. **Choose which names to replace.** A `TT`-prefixed override changes only
   the adapter the TT platform selects. A bare name replaces both the bare
   entry vLLM can inspect at startup and the corresponding `TT` entry.
2. **Name the architecture the checkpoint actually resolves to.** Several aliases
   can share one serving class. Overriding one architecture leaves other
   architectures unchanged. Check the `architectures` field of the
   checkpoint's `config.json`.
3. **Precedence.** Overrides register first and unconditionally, so they outrank
   both `EXTRA_MODELS_DIR` bundles and the built-in map for the whole process.
   Each changed alias produces an INFO message of the form
   `Registered TT model <arch> -> <target> (from TT_MODEL_CLASS_OVERRIDES)`.
   Repeated registration of the same target stays silent.
4. **The target must be importable in the worker process**, i.e. on `PYTHONPATH`
   alongside tt-metal's `models/` tree.

The registration environment variables, in the order they are consulted:
`TT_MODEL_CLASS_OVERRIDES`, `EXTRA_MODELS_DIR`, then the built-in map
(`TT_VLLM_BUILTIN_MODELS=0` disables it). `TT_LLAMA_TEXT_VER` and
`TT_QWEN3_TEXT_VER` are deprecated and will be removed in a future release.
They still work and log a warning: a demo value (`llama3_70b_galaxy`,
`llama31_8b_qb2`, `qwen3_32b_galaxy`) names the equivalent
`TT_MODEL_CLASS_OVERRIDES` entry to use instead, and `ttt_compat` or
`tt_transformers` selects the default class. Unset them.

## Serving tt-transformers models (experimental)

[tt-transformers](https://github.com/tenstorrent/tt-transformers) is a
standalone package of TT model implementations. The built-in map does not
register it. Select its class for an architecture with
`TT_MODEL_CLASS_OVERRIDES`:

```bash
export TT_MODEL_CLASS_OVERRIDES="TTLlamaForCausalLM=tt_transformers.vllm_registry:LlamaForCausalLM"
```

Each entry has the form `TT<Arch>=tt_transformers.vllm_registry:<Arch>`, for an
architecture that `tt_transformers.vllm_registry` exports. The class selects its
generator by the `--model` Hugging Face id, given directly or as a Hugging Face
cache snapshot of it; it ignores the snapshot's revision.

Every tt-transformers model is experimental, and its
[support matrix](https://github.com/tenstorrent/tt-transformers/blob/main/SUPPORT.md)
does not qualify vLLM serving. Before launching:

- Use a tt-transformers environment, not the tt-metal one: the package pins
  exact `ttnn`, `torch`, and `transformers` versions. Create it with the
  [tt-transformers install guide](https://github.com/tenstorrent/tt-transformers#install),
  then run `source docs/install-vllm-tt.sh` from this repository. The script
  replaces the `transformers` pin with the range vLLM requires; tt-transformers
  does not qualify that combination.
- Serve only the checkpoints, pinned revisions, and device geometries that the
  support matrix lists, and pass the pinned revision with `--revision`. An
  unlisted checkpoint fails with `UnsupportedModelError` after the device mesh
  opens. Neither the plugin nor tt-transformers checks the revision or the
  geometry.

The plugin applies the selected class's `model_capabilities` as for any model;
see [Model capabilities](MODEL_CAPABILITIES.md). A launch option that the
class does not declare is rejected or turned off at startup: for example,
`--speculative-config` without `supports_spec_decode` fails. A request that
needs an undeclared device-sampling feature, such as structured output without
`supports_device_grammar`, is sampled on the host.
