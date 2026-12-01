# Tests

Tests follow the component and boundary they exercise. Logprobs, logging, and
model-output parsers use this layout; existing tests at the root and under
`spec/` remain in place until their owning area is reorganized.

| Location | Scope |
|---|---|
| [unit/test_logprobs.py](unit/test_logprobs.py) | Public packing helpers, deterministic tensor inputs, shapes, ranks, and ownership |
| [unit/test_logger.py](unit/test_logger.py) | Logger setup, warning deduplication, record context, and stdlib-only startup |
| [unit/parsers/test_kolibri1.py](unit/parsers/test_kolibri1.py) | Kolibri thinking switches, reasoning/content extraction, streaming, and input ownership |
| [unit/test_model_registry.py](unit/test_model_registry.py) | `TT_MODEL_CLASS_OVERRIDES` parsing and malformed-entry errors |
| [integration/test_parser_registration.py](integration/test_parser_registration.py) | General entry point and vLLM registries: lazy resolution, aliases, repeated setup, and existing-name precedence |
| [integration/test_model_registration.py](integration/test_model_registration.py) | Built-in TT architectures, deprecated `TT_*_TEXT_VER` selectors, override precedence, `EXTRA_MODELS_DIR` bundles, the Kolibri-1 config type, and `tt.register_test_models` validation against the vLLM and Transformers registries |
| [integration/test_decode_logprobs.py](integration/test_decode_logprobs.py) | Decode controller and runner cooperating on host logprob payloads |
| [integration/test_logprob_token_ids.py](integration/test_logprob_token_ids.py) | `SamplingParams.logprob_token_ids` through the input batches, host-sampling routing, and `TTHostSampler`, including batches that mix named-id rows with top-N rows |
| [support/logprobs.py](support/logprobs.py) | Ranked-payload test data shared by those two modules |
| [tt/test_logprobs.py](tt/test_logprobs.py) | Logprobs returned by a live server on TT hardware |
| [tt/test_systemone.py](tt/test_systemone.py) | `/v1/systemone` structured decisions on a live server; skips on models vLLM does not serve it for |

Engineering and test-design rules live in
[AGENTS.md](../AGENTS.md#test-design-and-review-evidence).

## Host-only setup

The host suite needs no Tenstorrent hardware. [host-stubs/ttnn](host-stubs/ttnn)
supplies an import-only `ttnn` whose device entry points raise. Work from the
repository root with `uv` installed. vLLM requires Python 3.11 or newer; CI
covers Python 3.12.

```bash
export VIRTUAL_ENV="$PWD/.venv"
export UV_TORCH_BACKEND=cpu
uv venv --python 3.12 "$VIRTUAL_ENV"
uv pip install torch                # stands in for what tt-metal owns
source docs/install-vllm-tt.sh      # sourced, not executed
uv pip install -e ".[dev]"
```

The `dev` extra pins `pytest>=8,<9` because pytest 9's `caplog`
double-captures records on non-propagating loggers (see
[unit/test_logger.py](unit/test_logger.py)). This is a plugin requirement,
independent of tt-metal's pytest version. For a Tenstorrent host, follow the
[README environment setup](../README.md#environment-setup) instead.

## Run tests

Run from the repository root with the intended virtual environment active.
Use that environment's interpreter explicitly; no task runner is required.
The unit, integration, and doctest commands below use the import-only TTNN stub.
Each `PYTHONPATH` assignment applies only to its command.

Run the unit suite without loading ancestor conftests:

```bash
PYTHONPATH=tests/host-stubs "$VIRTUAL_ENV/bin/python" -m pytest tests/unit --confcutdir=tests/unit
```

Run all integration tests with the root host fixtures:

```bash
PYTHONPATH=tests/host-stubs "$VIRTUAL_ENV/bin/python" -m pytest tests/integration
```

The normal host-suite command discovers both groups and the existing host tests:

```bash
PYTHONPATH=tests/host-stubs "$VIRTUAL_ENV/bin/python" -m pytest tests/ --ignore=tests/tt
```

To run the same host suite against installed `ttnn`, use the prepared tt-metal
environment and ensure its `PYTHONPATH` does not contain `tests/host-stubs`.
Check the import origin before running:

```bash
"$VIRTUAL_ENV/bin/python" -c "import ttnn; print(ttnn.__file__)"
"$VIRTUAL_ENV/bin/python" -m pytest tests/ --ignore=tests/tt
```

Run the executable examples in the exception, logger, logprobs, and parser modules:

```bash
PYTHONPATH=tests/host-stubs "$VIRTUAL_ENV/bin/python" -m pytest --doctest-modules \
  src/vllm_tt_plugin/exceptions.py src/vllm_tt_plugin/logger.py \
  src/vllm_tt_plugin/logprobs.py \
  src/vllm_tt_plugin/parsers
```

To narrow a run, replace the suite directory with a file or node ID, retaining
the command's environment and fixture options. For example:

```bash
PYTHONPATH=tests/host-stubs "$VIRTUAL_ENV/bin/python" -m pytest \
  tests/unit/test_logger.py --confcutdir=tests/unit -q -k warning
```

For device tests, start a TT model server first, use the prepared tt-metal
environment without host stubs, and pass the server's URL and served model name:

```bash
"$VIRTUAL_ENV/bin/python" -m pytest tests/tt -v \
  --tt-server-url=http://localhost:8000 --tt-model-name=MODEL
```

Replace `MODEL` with the actual served name. [tt/conftest.py](tt/conftest.py)
defines the full option set, including `--tt-max-num-seqs` and
`--tt-chunked-prefill-budget`. See [server testing](../README.md#testing)
for model-specific options and [speculative regression tests](tt/spec/README.md)
for their launch configurations, evidence requirements, and driver.

## Fixture boundaries

The [fixture rules](../AGENTS.md#8-state-and-fixture-isolation) say what each
change must update. The mechanics:

- The autouse `reset_tt_platform_class_state` fixture in [conftest.py](conftest.py)
  restores the `TTPlatform` class attributes named in
  `_TT_PLATFORM_CONFIG_ATTRS`, plus runtime patches, their aliases, and
  original-function markers.
- [tt/conftest.py](tt/conftest.py) defines a fixture with the same name to
  disable it. Device tests drive a server over HTTP and never touch
  `TTPlatform` state. The host fixture's plugin import would also run while the
  plugin entry point has `vllm.platforms` half-initialized, which fails with
  `cannot import name 'current_platform'`.

[unit/conftest.py](unit/conftest.py) overrides the root
`reset_tt_platform_class_state` fixture so ordinary full-suite collection also
keeps unit tests independent of engine-reset setup. Unit tests still import the
software dependencies of the component under test, including vLLM output types.

Integration tests inherit [the root fixtures](conftest.py), which restore runtime
patches and platform state. Decode/logprob integration tests keep their model-input
fixture local and use the real `TTModelInput` and `TTSamplingParams` data classes.
The logprob unit and integration modules import their shared ranked payload from
`support/logprobs.py`.

Parser registration integration tests use the real vLLM managers with copied
eager and lazy registries, restored after each test. They replace model
registration when exercising the general entry point so the check stays focused
on parser activation. Kolibri unit tests use a deterministic tokenizer and real
chat request objects, with no downloaded model files.

Model registration integration tests register into a copy of vLLM's
`ModelRegistry` holding only upstream entries, and a copy of Transformers'
`AutoConfig` mapping; both are restored after each test.
