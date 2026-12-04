# Tests

Tests follow the component and boundary they exercise. Logprobs, logging,
model-output parsers, and KV transfer layouts use this layout;
existing tests at the root and under `spec/` remain in place until their owning
area is reorganized.

| Location | Scope |
|---|---|
| [unit/test_logprobs.py](unit/test_logprobs.py) | Public packing helpers, deterministic tensor inputs, shapes, ranks, and ownership |
| [unit/test_logger.py](unit/test_logger.py) | Logger setup, warning deduplication, record context, and stdlib-only startup |
| [unit/parsers/test_kolibri1.py](unit/parsers/test_kolibri1.py) | Kolibri thinking switches, reasoning/content extraction, streaming, and input ownership |
| [unit/test_model_registry.py](unit/test_model_registry.py) | `TT_MODEL_CLASS_OVERRIDES` parsing and malformed-entry errors |
| [unit/test_loader.py](unit/test_loader.py) | Original TT factory construction, embedding pooler attachment, and native pooler preservation |
| [unit/test_pooling.py](unit/test_pooling.py) | Shared plugin exception categories and diagnostics for invalid pooling requests, scheduler state, KV layouts, and adapter outputs; adapter exceptions propagate unchanged |
| [integration/test_parser_registration.py](integration/test_parser_registration.py) | General entry point and vLLM registries: lazy resolution, aliases, repeated setup, and existing-name precedence |
| [integration/test_model_registration.py](integration/test_model_registration.py) | Built-in TT architectures, deprecated `TT_*_TEXT_VER` selectors, override precedence, `EXTRA_MODELS_DIR` bundles, the Kolibri-1 config type, and `tt.register_test_models` validation against the vLLM and Transformers registries |
| [integration/test_embedding.py](integration/test_embedding.py) | Original TT factory and native pooler preservation during embedding conversion, rejection of unsupported conversion pooling, whole-prompt admission, compact LAST pooling, normalization, requested dimensions, and scheduler output format |
| [integration/test_pooling.py](integration/test_pooling.py) | Native token pooling through `TTModelRunner` and upstream poolers: activation, audio inputs, STEP selection, and request validation |
| [integration/test_custom_logits_processors.py](integration/test_custom_logits_processors.py) | V2-interface custom logits processors through the input batches, `Sampler`, the runner's request lifecycle and sampling paths, and the platform config hook: slot lifetimes, token history, and which rows the processors see |
| [integration/test_decode_logprobs.py](integration/test_decode_logprobs.py) | Decode controller and runner cooperating on host logprob payloads |
| [integration/test_logprob_token_ids.py](integration/test_logprob_token_ids.py) | `SamplingParams.logprob_token_ids` through the input batches, host-sampling routing, and `TTHostSampler`, including batches that mix named-id rows with top-N rows |
| [support/logprobs.py](support/logprobs.py) | Ranked-payload test data shared by those two modules |
| [unit/kv/test_layout.py](unit/kv/test_layout.py) | Default and model-declared KV transfer layouts, and the caches the default refuses |
| [unit/kv/test_dram.py](unit/kv/test_dram.py) | KV in DRAM banks: each region read back from simulated banks, a 1-chip server in parts against a 2-chip server, and the KV that NIXL cannot address |
| [unit/kv/test_push.py](unit/kv/test_push.py) | Chunked KV push eligibility and launch constraints |
| [support/kv_cache.py](support/kv_cache.py) | A fake paged KV cache and the cluster facts around it (cards, DRAM bank tables), shared by the KV tests |
| [support/front_packed.py](support/front_packed.py), [support/lane.py](support/lane.py), [support/platform.py](support/platform.py), [support/sampling_routing.py](support/sampling_routing.py) | Runner fakes, scheduler outputs, step plans, and config stubs shared by the custom logits processor tests and older root-level tests |
| [tt/test_logprobs.py](tt/test_logprobs.py) | Logprobs returned by a live server on TT hardware |
| [tt/test_systemone.py](tt/test_systemone.py) | `/v1/systemone` structured decisions on a live server; skips on models vLLM does not serve it for |
| [tt/test_embeddings.py](tt/test_embeddings.py) | Embedding API normalization, dimension reduction, raw pooling, and concurrent request isolation |
| [tt/embedding_diagnostics.py](tt/embedding_diagnostics.py) | Standalone numerical measurements against CPU FP32 LAST embeddings, written to JSON without an accuracy threshold |
| [support/embedding_cases.py](support/embedding_cases.py) | Shared mixed-length and repetitive inputs for embedding tests and diagnostics |

## Host-only setup

The host suite needs no Tenstorrent hardware. [host-stubs/ttnn](host-stubs/ttnn)
supplies an import-only `ttnn` whose device entry points raise. It answers only
the device-independent `ttnn` names the plugin touches, so a test that starts
depending on real hardware fails loudly rather than passing against a fake.
Work from the
repository root with `uv` installed. vLLM requires Python 3.11 or newer; CI
covers Python 3.12.

```bash
export VIRTUAL_ENV="$PWD/.venv"
export UV_TORCH_BACKEND=cpu
uv venv --python 3.12 "$VIRTUAL_ENV"
uv pip install "torch==2.11.0"      # Match torchvision in docs/install-vllm-tt.sh
source docs/install-vllm-tt.sh      # sourced, not executed
uv pip install -e ".[dev]"
```

The `dev` extra pins `pytest>=8,<9` because pytest 9's `caplog`
double-captures records on non-propagating loggers (see
[unit/test_logger.py](unit/test_logger.py)). This is a plugin requirement,
independent of tt-metal's pytest version. For a Tenstorrent host, follow the
[environment setup](../docs/INSTALLATION.md#environment-setup) instead.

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

Run the executable examples in the exception, KV layout, logger, logprobs,
parser, and structured-output modules:

```bash
PYTHONPATH=tests/host-stubs "$VIRTUAL_ENV/bin/python" -m pytest --doctest-modules \
  src/vllm_tt_plugin/exceptions.py src/vllm_tt_plugin/kv/layout.py \
  src/vllm_tt_plugin/logger.py src/vllm_tt_plugin/logprobs.py \
  src/vllm_tt_plugin/parsers src/vllm_tt_plugin/structured_output.py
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
`--tt-chunked-prefill-budget`. See [device test options](#device-test-options)
for model-specific options and [speculative regression tests](tt/spec/README.md)
for their launch configurations, evidence requirements, and driver.

## Device test options

### Embeddings

Start the [Qwen3 embedding server](../docs/SERVING.md#qwen3-text-embeddings)
using the accuracy preset and Matryoshka dimensions, then run the four API
behavior tests separately from the generation tests:

```bash
"$VIRTUAL_ENV/bin/python" -m pytest tests/tt/test_embeddings.py -v \
  --tt-server-url=http://localhost:8000 \
  --tt-model-name=Qwen/Qwen3-Embedding-0.6B \
  --tt-max-num-seqs=4
```

These tests send HTTP requests; the separately started TT server owns the
device. A 404 embedding endpoint skips the module on generation servers;
connection and other HTTP errors fail. All seven inputs, including repetitive
text, remain in the batch-normalization and concurrent-request checks.

Numerical comparisons run as a separate host diagnostic, outside pytest
acceptance. Use the same embedding checkpoint as the server; a local path
works when its served model name is an alias:

```bash
"$VIRTUAL_ENV/bin/python" -m tests.tt.embedding_diagnostics \
  --server-url=http://localhost:8000 \
  --model=Qwen/Qwen3-Embedding-0.6B \
  --reference-model=/path/to/Qwen3-Embedding-0.6B \
  --output=/tmp/embedding-measurements.json
```

The JSON records each input's token count, embedding dimensions, and cosine
against CPU FP32 normalized LAST-token states. The diagnostic preserves all
seven inputs and applies no accuracy threshold. HTTP errors, unavailable
checkpoints, incompatible dimensions, and nonfinite cosine values fail the
command; finite similarities are measurements, not accuracy acceptance.

Successful completion means valid measurements were collected. Numerical
acceptance requires an agreed tolerance and representative evaluation;
diagnostic completion alone does not demonstrate retrieval quality.

### Generation

Device tests cover request isolation, sampling behavior, penalties, logprobs,
host-only parameter handling, and TT utility helpers.

For reasoning models, pass `--tt-reasoning-token-budget=N` to add `N` to the
total generation cap in the bad-word and mixed structured/plain chat tests.
Their original caps (100 tokens for bad words; 8/16/64/16 for
choice/regex/JSON/plain) form the base allowance, and all output assertions
remain in place. Reasoning and answer tokens share the resulting total cap.
The default is 0, preserving existing runs. This option does not change
raw-completion, recall, penalty or token-count tests.

Choose `N` from matched native-reference completions with a generous discovery
ceiling and normal EOS stopping; record reasoning and answer counts separately.
A safety allowance of twice the largest completed reasoning count is a useful
starting point, not a guarantee for unseen prompts or seeds. Include enough
space for the final answer and framing when choosing the extra allowance.
A reference that hits its discovery ceiling or runtime limit has not established
a usable limit. Keep its failure visible and investigate it before treating a
larger test budget as a fix.

For GPT-OSS, run the chunked-prefill recall gate through its supported Harmony
chat rendering. The recall-only options preserve the original user prompts,
three rounds of four concurrent requests, and complete-identifier matching.
Configure the GPT-OSS server with
`--structured-outputs-config '{"reasoning_parser":"openai_gptoss"}'` so that
analysis is separated from the final content returned by chat completions.

```bash
"$VIRTUAL_ENV/bin/python" -m pytest tests/tt -v \
  --tt-server-url=http://localhost:8000 \
  --tt-model-name=openai/gpt-oss-120b \
  --tt-chunked-prefill-budget=8192 \
  --tt-recall-reasoning-effort=low \
  --tt-recall-reasoning-token-budget=1000
```

The recall cap is the original 24 plus the explicit 1,000-token allowance, totaling
1024 for both reasoning and answer tokens. This finite diagnostic ceiling was
used for all 14 original GPT-OSS 120B inputs; it is not inferred from a shorter
observed answer. The gate requires normal stop and nonempty final content;
analysis, tool handoffs and length-truncated answers cannot pass. The chosen
effort is sent to chat completions without rewriting the user's text.

Without `--tt-recall-reasoning-effort`, recall uses the existing legacy requests
and 24-token cap, even if a recall allowance is supplied. The recall-only options
do not change the bad-word/structured allowance or any other test's request cap.
No model name is used to select this behavior. Check the server's effective
chunked-prefill settings before running; a recall pass alone cannot prove that
the scheduler split the prompt. Supported-input diagnostic evidence does not
replace earlier raw-input scores or qualify an untested runtime revision.

## Fixture boundaries

How the shared fixtures isolate state:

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

Device-grammar integration tests (`integration/device_grammar/`) call
real runner and controller methods on fake runners. They build real step inputs,
submissions and grammar output with `support/device_grammar.py`.

Parser registration integration tests use the real vLLM managers with copied
eager and lazy registries, restored after each test. They replace model
registration when exercising the general entry point so the check stays focused
on parser activation. Kolibri unit tests use a deterministic tokenizer and real
chat request objects, with no downloaded model files.

Model registration integration tests register into a copy of vLLM's
`ModelRegistry` holding only upstream entries, and a copy of Transformers'
`AutoConfig` mapping; both are restored after each test.
