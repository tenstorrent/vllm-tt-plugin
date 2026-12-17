# Supported models

The model families the plugin registers and how to register or select other
serving classes.

The plugin registers TT-prefixed model architectures backed by tt-metal model
implementations. Current families:

- Llama 3.1 / 3.2 / 3.3 text models (`TTLlamaForCausalLM`)
- Llama 3.2 vision models (`TTMllamaForConditionalGeneration`)
- Qwen 2.5 and Qwen 3 text models (`TTQwen2ForCausalLM`, `TTQwen3ForCausalLM`)
- Qwen 3.5 text models on Blackhole (`TTQwen3_5ForConditionalGeneration`)
- Qwen 2.5-VL and Qwen 3-VL vision-language models
- Mistral and Mistral 3 multimodal models
- Gemma 3 multimodal models
- Gemma 4 text-only models (`TTGemma4ForCausalLM`,
  `TTGemma4ForConditionalGeneration`,
  `TTGemma4UnifiedForConditionalGeneration`)
- DiffusionGemma block-output models (`TTDiffusionGemmaForBlockDiffusion`,
  `TTDiffusionGemmaForCausalLM`)
- DeepSeek V3 (`TTDeepseekV3ForCausalLM`)
- Hy4-preview and text-only Hy4 on Blackhole Galaxy (`TTHYV4ForCausalLM`; registers the `HYV4ForCausalLM` text architecture used by Hy4-preview on tt-metal branch `hy4-preview/dev` and text-only Hy4 launches on `hy4/dev`; multimodal `HYV4VLForConditionalGeneration` is not yet registered; requires `--block-size 8192`, `HY4_VLLM_POOL_FRAMES`, and `HY4_VLLM_MODEL_ARGS`, with `"key_slots": "frame"` for direct-DRAM NIXL transfer)
- GPT-OSS 20B / 120B (`TTGptOssForCausalLM`)

Model availability, supported device shapes, max sequence limits, and required
environment variables are documented in the corresponding tt-metal model demos.
Models verified with direct card-DRAM prefill/decode disaggregation are tracked
in [Prefill/decode disaggregation: Tested models](PD_DISAGGREGATION.md#tested-models).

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

For example, with tt-metal on `PYTHONPATH`, put this in
`$EXTRA_MODELS_DIR/kolibri/vllm_metadata.json` to supply both the checkpoint
configuration and the TT adapter for Kolibri-1.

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

A checkpoint whose architecture already has a serving class can be pointed at a
DIFFERENT one for a single launch, without editing the plugin or building a
bundle. This is how one Gemma 4 checkpoint serves as a plain baseline, as an
MTP speculative model, or as a dFlash speculative model.

```bash
export TT_MODEL_CLASS_OVERRIDES="TTGemma4ForCausalLM=models.demos.gemma4.tt.generator_vllm:Gemma4DFlashForCausalLM"
```

Comma-separate several entries. Each is `Architecture=module.path:ClassName`.

Four things an operator needs to know:

1. **Use the `TT`-prefixed architecture name.** `TTPlatform.check_and_update_config`
   rewrites every checkpoint architecture in place with a `TT` prefix before the
   registry is consulted, so `TTGemma4ForCausalLM` is the name that resolves. A
   bare name is accepted and normalised, but the prefixed form is what takes
   effect.
2. **Name the architecture the checkpoint actually resolves to.** Several aliases
   can share one serving class -- Gemma 4 has six -- and overriding one alias
   leaves the rest on the default class. Check the `architectures` field of the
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
