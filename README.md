# `vllm-tt-plugin` – Tenstorrent Backend Plugin for vLLM

`vllm-tt-plugin` enables offline inference and OpenAI-compatible serving of large language and
multimodal models on Tenstorrent hardware using vLLM.

The plugin integrates through vLLM's standard plugin mechanism, without requiring changes to
vLLM core. Once installed, vLLM automatically discovers the Tenstorrent platform when
[`ttnn`](https://docs.tenstorrent.com/tt-metal/latest/ttnn/index.html) is available.

[Install](#installation) · [Serve](#example-qwen3-06b-on-one-blackhole-p150) · [Test](#testing) · [Contribute](#contributing) · [Models](docs/MODELS.md) · [Docs](docs/README.md)

## Installation

[Install tt-metal](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md) and activate its Python 3.11–3.13 environment first.
From the plugin repository root, run

```bash
source docs/install-vllm-tt.sh
```

The script builds vLLM `0.34.0` from source with `VLLM_TARGET_DEVICE=empty`
and installs `vllm-tt-plugin` while keeping tt-metal's `torch`. vLLM discovers
the TT platform automatically when [`ttnn`](https://docs.tenstorrent.com/tt-metal/latest/ttnn/index.html)
is importable. See the
[installation guide](docs/INSTALLATION.md) for dependency ownership,
partial reinstalls and [plugin discovery](docs/INSTALLATION.md#verify-plugin-discovery).

For an older vLLM release, check out the matching `compat/vllm-X.Y.Z` tag
before installing. These tags are unmaintained snapshots.

## Serving

Use `vllm serve` to run a model on Tenstorrent hardware through an
OpenAI-compatible API.

- [Supported models](docs/MODELS.md) lists adapters, bundles and class overrides.
- [Configuration](docs/CONFIGURATION.md) explains TT options under `--additional-config`.
- [Serving guide](docs/SERVING.md) covers launch commands, requests and benchmarks.

### Example: Qwen3-0.6B on one Blackhole P150

Start the server in the activated tt-metal environment.

```bash
export HF_MODEL=Qwen/Qwen3-0.6B
MESH_DEVICE=P150 vllm serve "$HF_MODEL" --max-num-seqs 8
```

Once the server is ready, send a completion request from another terminal.

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "prompt": "The capital of France is",
    "max_tokens": 12,
    "temperature": 0
  }'

# Sample response from the P150 (selected fields)
# {"choices":[{"text":" Paris. The capital of France is also the capital of the","finish_reason":"length"}]}
```

## Testing

**Host tests** run without Tenstorrent hardware.

```bash
PYTHONPATH=tests/host-stubs "$VIRTUAL_ENV/bin/python" -m pytest tests/ --ignore=tests/tt
```

**Device tests** run against a live server. With the [example server](#serving)
running, open a second terminal and use the same model and batch size.

```bash
"$VIRTUAL_ENV/bin/python" -m pytest tests/tt -v -rs \
  --tt-server-url=http://localhost:8000 \
  --tt-model-name=Qwen/Qwen3-0.6B --tt-max-num-seqs=8
```

See the testing guide for [host setup](tests/README.md#host-only-setup),
[other test commands](tests/README.md#run-tests) and
[device options](tests/README.md#device-test-options).

## Architecture

[`TTPlatform`](docs/ARCHITECTURE.md) validates the configuration and selects
the TT worker and scheduler. The table highlights common features.
See [Model capabilities](docs/MODEL_CAPABILITIES.md) for additional features
and adapter-specific restrictions.

| Feature | How it works |
|---|---|
| [Scheduling](docs/SCHEDULING.md) | Each step runs either prefill or decode. Supporting adapters can overlap decode submission with host scheduling. |
| [Parallel execution](docs/ARCHITECTURE.md) | Data parallelism uses in-process lanes or separate worker processes. The model manages tensor and pipeline parallelism internally. |
| [Chunked prefill](docs/CONFIGURATION.md#chunked-prefill) | Supporting adapters process long prompts across multiple steps. Whether a multimodal item can span chunks depends on the adapter and configuration. |
| [Prefix caching](docs/MODEL_CAPABILITIES.md) | Adapters that declare support can reuse cached KV blocks for shared prompt prefixes. |
| [Sampling](docs/CONFIGURATION.md#structured-output-sampling) | The runner selects device or host sampling based on adapter capabilities and request settings, including structured output constraints. |
| [Speculative decoding](docs/SPECULATIVE_DECODING.md) | Supporting adapters verify draft tokens from the host `ngram` proposer or the model's `custom_class` drafter. |
| [Prefill/decode disaggregation](docs/PD_DISAGGREGATION.md) | Direct card-DRAM KV transfer over RDMA (`NixlPushConnector` chunked push and `NixlConnector` pull) on Blackhole hardware. |
| [vLLM-Omni](docs/VLLM_OMNI.md) | With vLLM-Omni installed (`source docs/install-vllm-omni.sh`), `vllm serve <model> --omni` runs its stages on TT hardware: any TT LLM serves as a one-stage `tt_llm` pipeline, and a TT diffusion pipeline class serves through vLLM-Omni's diffusion engine. |

<details>
<summary><strong>Package layout by responsibility</strong></summary>

| Responsibility | Modules in [`src/vllm_tt_plugin/`](src/vllm_tt_plugin/) |
|---|---|
| Plugin discovery and registration | [`entrypoints.py`](src/vllm_tt_plugin/entrypoints.py), [`model_registry.py`](src/vllm_tt_plugin/model_registry.py) |
| Platform and configuration | [`platform.py`](src/vllm_tt_plugin/platform.py), [`config.py`](src/vllm_tt_plugin/config.py) |
| Model loading and execution | [`loader.py`](src/vllm_tt_plugin/loader.py), [`worker.py`](src/vllm_tt_plugin/worker.py), [`model_runner.py`](src/vllm_tt_plugin/model_runner.py) |
| Scheduling and data parallelism | [`scheduler.py`](src/vllm_tt_plugin/scheduler.py), [`lane_scheduler.py`](src/vllm_tt_plugin/lane_scheduler.py), [`prefix_routing.py`](src/vllm_tt_plugin/prefix_routing.py), [`utils/`](src/vllm_tt_plugin/utils/) |
| Request and batch state | [`request_state.py`](src/vllm_tt_plugin/request_state.py), [`input_batch.py`](src/vllm_tt_plugin/input_batch.py), [`model_input.py`](src/vllm_tt_plugin/model_input.py) |
| KV cache and transfer | [`kv/`](src/vllm_tt_plugin/kv/), [`block_table.py`](src/vllm_tt_plugin/block_table.py), [`mamba_checkpoints.py`](src/vllm_tt_plugin/mamba_checkpoints.py), [`mamba_state.py`](src/vllm_tt_plugin/mamba_state.py), [`attention_backend.py`](src/vllm_tt_plugin/attention_backend.py) |
| Async decode | [`async_decode.py`](src/vllm_tt_plugin/async_decode.py) |
| Sampling and structured outputs | [`sample/`](src/vllm_tt_plugin/sample/), [`host_sampler.py`](src/vllm_tt_plugin/host_sampler.py), [`structured_output.py`](src/vllm_tt_plugin/structured_output.py), [`logprobs.py`](src/vllm_tt_plugin/logprobs.py) |
| Speculative decoding | [`spec_admission.py`](src/vllm_tt_plugin/spec_admission.py), [`spec_decode.py`](src/vllm_tt_plugin/spec_decode.py), [`ngram_proposer.py`](src/vllm_tt_plugin/ngram_proposer.py), [`spec_accept.py`](src/vllm_tt_plugin/spec_accept.py), [`spec_chain.py`](src/vllm_tt_plugin/spec_chain.py), [`spec_token_mask.py`](src/vllm_tt_plugin/spec_token_mask.py) |
| Pooling and pipeline outputs | [`pooling.py`](src/vllm_tt_plugin/pooling.py), [`stage_outputs.py`](src/vllm_tt_plugin/stage_outputs.py) |
| Output parsers | [`parsers/`](src/vllm_tt_plugin/parsers/) |
| vLLM-Omni platform, stage workers, runners and pipelines | [`omni/`](src/vllm_tt_plugin/omni/) |
| Logging and exceptions | [`logger.py`](src/vllm_tt_plugin/logger.py), [`exceptions.py`](src/vllm_tt_plugin/exceptions.py) |
| Legacy tt-run / MPI launcher | [`launcher.py`](src/vllm_tt_plugin/launcher.py) (vLLM 0.34.0 does not invoke this launcher) |

</details>

### Operational Constraints

- The TT backend does not support LoRA or multi-host MPI data parallelism.
- Request validation rejects prompt logprobs.

For other limits, see [Configuration](docs/CONFIGURATION.md) and the request
checks in [`TTPlatform.validate_request`](src/vllm_tt_plugin/platform.py).

## Documentation

[docs/README.md](docs/README.md) indexes every guide and contract page, with
its audience.

## Contributing

**Building a model adapter?** Start with the [model-plugin interface](docs/MODEL_INTERFACE.md)
for registration, KV storage, execution and lifecycle. Its [reading guide](docs/MODEL_INTERFACE.md#reading-guide)
links to the capability, speculative decoding and decode input reload contracts.

Ask questions in [Discussions](https://github.com/tenstorrent/vllm-tt-plugin/discussions).
For bugs and planned changes, [find or open an issue](https://github.com/tenstorrent/vllm-tt-plugin/issues)
and link it in your pull request. See the [contributing guide](CONTRIBUTING.md)
for setup, testing and review requirements. Follow [AGENTS.md](AGENTS.md) for AI-assisted contributions.

## License

- [LICENSE](LICENSE): Overall license for this project (Apache 2.0), except
  where specified
- [LICENSE_understanding.txt](LICENSE_understanding.txt): Tenstorrent's
  clarification of how the Apache 2.0 license applies to this repository
