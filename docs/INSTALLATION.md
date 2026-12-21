# Installation

Install vLLM and the plugin into a TT environment, and check that vLLM discovers
the plugin.

## Environment Setup

Install tt-metal first by following
[INSTALLING.md](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md).
If installing tt-metal from source, build it, create the virtual environment,
and set the environment variables needed for tt-metal tests.

Activate the environment where tt-metal is installed, then install vLLM
and the TT plugin. Run it from the repository root, which the relative paths
inside assume:

```bash
source docs/install-vllm-tt.sh
```

The script installs vLLM with `VLLM_TARGET_DEVICE=empty` because this plugin
provides the `tt` platform at runtime. It then installs the plugin and its
declared dependencies.

### Dependency ownership

The plugin requires a prepared TT environment; its package metadata alone
does not describe or install the full serving stack.

| Dependencies | Installed by |
|---|---|
| `ttnn`, `torch`, and the compatible NumPy build | tt-metal environment; host-only setup substitutes the TTNN stub and installs CPU torch |
| vLLM, Transformers, and vLLM's common requirements | [install script](install-vllm-tt.sh), subject to [dependency overrides](vllm-overrides.txt) |
| `torchvision` and `numba` | Install script, at explicit pins |
| `PyYAML` and `regex` | Plugin runtime requirements in [pyproject.toml](../pyproject.toml), also supplied by vLLM's common requirements |
| `cloudpickle` | vLLM's common requirements; used by the retained MPI launcher, which upstream vLLM 0.34.0 does not hook into |
| `qwen-vl-utils` | Optional `examples` extra |
| Test and lint tools | Optional `dev` extra; see the [testing guide](../tests/README.md) |

The plugin metadata declares lightweight direct dependencies used by supported
execution paths: PyYAML reads TT cluster descriptors during standard-DP discovery,
and `regex` parses layer names in the model runner. The remaining runtime versions
are coordinated by the environment and installer.

The script also installs vLLM's dependency list itself, fetched from
`requirements/common.txt` at the pinned vLLM tag, and installs vLLM with
`--no-deps`. Resolving them the usual way pulls vLLM's CUDA dependency set
(torch pinned, `flashinfer`, `tilelang`, `nvidia-*`), which would fight the
tt-metal env over `torch` and add several GB. This means the script needs network
access to `raw.githubusercontent.com` beyond the package index. When installing
inside a container, also set `UV_NO_CACHE=1` to keep the uv cache out of the
image layer.

`common.txt` omits `torchvision`, which vLLM imports unconditionally from
several model and processor modules, so the script installs it separately: the
CPU build, with `--no-deps`, at the version the tt-metal env pins alongside its
`torch`. Environments built from tt-metal's `requirements-dev.txt` already
carry it; the `ttnn` wheel does not declare it.

To install or refresh only the plugin package:

```bash
uv pip install -e .
```

To run the offline Qwen-VL example, also install its extra:

```bash
uv pip install -e ".[examples]"
```

After the first setup, activate the same environment before running vLLM:

```bash
source "$PYTHON_ENV_DIR/bin/activate"
```

`VLLM_TARGET_DEVICE` is a build-time variable only and does not need to be set at
runtime. The TT platform is detected automatically when `ttnn` is importable.

Prefill/decode disaggregation requires the Tenstorrent NIXL build (`nixl-tt`) and an RDMA host setup; see [Prefill/decode disaggregation](PD_DISAGGREGATION.md#install).

## Verify Plugin Discovery

The editable install registers two vLLM entry points:

| Entry point group | Name | Target |
| --- | --- | --- |
| `vllm.general_plugins` | `tt_model_registry` | `vllm_tt_plugin.entrypoints:register` |
| `vllm.platform_plugins` | `tt` | `vllm_tt_plugin.entrypoints:platform_plugin` |

`platform_plugin()` returns `vllm_tt_plugin.platform.TTPlatform` only when
`ttnn` is importable. This keeps ordinary vLLM environments from accidentally
selecting the TT platform.

Quick checks:

```bash
python -c "import vllm_tt_plugin; print(vllm_tt_plugin.__file__)"
python -c "import ttnn; print('ttnn available')"
```

If `VLLM_PLUGINS` is set, it must allow both TT entry point names:

```bash
export VLLM_PLUGINS=tt,tt_model_registry
```
