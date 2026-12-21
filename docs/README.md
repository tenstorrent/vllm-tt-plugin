# Documentation

Operator guides explain how to install, serve, and configure the plugin.
Model contracts specify what a TT model adapter must implement.

## Operator guides

| Page | Contents |
|---|---|
| [Installation](INSTALLATION.md) | Environment setup, dependency ownership, plugin discovery |
| [Serving](SERVING.md) | Offline and server examples, Galaxy lanes, model-output parsers, benchmarking |
| [Configuration](CONFIGURATION.md) | `--additional-config` options, device sampling, structured outputs, custom logits processors, fabric, KV capacity, chunked prefill |
| [Supported models](MODELS.md) | Model families, `EXTRA_MODELS_DIR`, `TT_MODEL_CLASS_OVERRIDES`, tt-transformers |
| [Speculative decoding](SPECULATIVE_DECODING.md) | Drafting methods, accept modes, launch settings, request limits |
| [DiffusionGemma block serving](diffusion-gemma.md) | Launch command, request validation, and block metrics |
| [Runtime architecture](ARCHITECTURE.md) | Runtime classes the plugin selects and the TT execution model |
| [Scheduling](SCHEDULING.md) | Scheduling, queueing, and the execution flow of each data-parallel mode |
| [Prefill/decode disaggregation](PD_DISAGGREGATION.md) | Direct card-DRAM KV transfer over RDMA (`NixlPushConnector` chunked push and `NixlConnector` pull); host requirements, install, launch commands, limits |
| [vLLM-Omni](VLLM_OMNI.md) | TT stages under `vllm serve --omni`: installation, the `tt_llm` pipeline, stage requirements and payloads |

## Model contracts

| Page | Contents |
|---|---|
| [Model-plugin interface](MODEL_INTERFACE.md) | Entry point for model authors; links the pages below |
| [Model setup and KV storage](MODEL_SETUP.md) | Registration, construction, KV budget and allocation, recurrent state |
| [Model execution](MODEL_EXECUTION.md) | Rows and page tables, prefill, decode, readback, sampling |
| [Model lifecycle](MODEL_LIFECYCLE.md) | Warmup and trace capture, request state, KV block operations, shutdown |
| [Model capabilities](MODEL_CAPABILITIES.md) | Every `model_capabilities` key, its default, and its validation |
| [Decode reload contract](DECODE_RELOAD_CONTRACT.md) | Resident decode inputs under async device sampling |
| [Device grammar contract](DEVICE_GRAMMAR_CONTRACT.md) | Device sampling under structured-output masks |
| [Speculative decoding contract](SPEC_DECODE_CONTRACT.md) | Candidate blocks, verification, acceptance, `SpecPlan` |

## Scripts

| File | Contents |
|---|---|
| [install-vllm-tt.sh](install-vllm-tt.sh) | Installs vLLM and the plugin into a prepared environment; source it, do not execute it |
| [vllm-overrides.txt](vllm-overrides.txt) | Dependency overrides applied by the install script |
| [pd-install.sh](pd-install.sh) | Builds and installs NIXL's Tenstorrent build (`tenstorrent/nixl`) and `vllm-router` for P/D; run it with `bash` |
| [pd-check-host.sh](pd-check-host.sh) | Checks a host for P/D and prints its RDMA settings; changes nothing |
| [install-vllm-omni.sh](install-vllm-omni.sh) | Installs vLLM-Omni after `install-vllm-tt.sh`; source it, do not execute it |
