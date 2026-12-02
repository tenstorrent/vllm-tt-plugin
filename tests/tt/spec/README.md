# Speculative decoding on a device: the regression suite

These tests drive a running vLLM server that serves tt-metal's
`DummySpecDecodeModel`, which implements the speculative-decoding contract in host arithmetic and does no device work. They exist because the host suite deliberately stops at the runner: the engine core's draft handshake, the real scheduler's budget and preemption, the persistent batch's rows, the worker, and HTTP are all on the far side of it, and a device is needed to reach them because `TTWorker.init_device` opens a mesh whatever the model does.

A reserved Tenstorrent device is therefore required, and one Wormhole chip is enough. `tests/tt` is excluded from the plugin's continuous integration, so this is a manual job; registering it as a device job is a separate step.

The suite validates the plugin's engine, scheduler, worker, and request
lifecycle against a controlled target. `DummySpecDecodeModel` does not execute
a production target or drafter on the device, so passing this suite does not
establish production-model numerical correctness, device KV contents, DMA
completion, or performance. Production adapters must also satisfy the
[speculative decoding contract](../../../docs/SPEC_DECODE_CONTRACT.md) and
declare the required [model capabilities](../../../docs/MODEL_CAPABILITIES.md).

## What each test establishes

| File | Establishes |
| --- | --- |
| `test_acceptance_metrics.py` | drafting happened at all, and acceptance matched the configured depth position by position |
| `test_lossless_device.py` | the speculated output equals the unspeculated output, token for token, through the real stack |
| `test_concurrency.py` | several rows speculate in the same engine steps, with the batch-size claim taken from the scheduler's direct decode-width report |
| `test_termination.py` | `max_tokens`, a stop token and the end-of-sequence id each end a request inside a multi-token committed prefix, identically streaming and not, and a cancelled request frees its row |
| `test_capacity.py` | preemption and replay occurred, and every preempted request still emitted its whole output |
| `test_adaptive_policy.py` | the model drafter offers drafts for one live request, declines for a batch, and resumes after the batch returns to one row |
| `test_async_transitions.py` | asynchronous scheduling remains enabled, ordinary decode overlaps, verify transitions serialize, and output follows the fixed target rule |
| `test_async_correctness.py` | fixed-target async output equality, zero/partial acceptance, cancellation/reuse, preemption, reset, concurrent prefill, and K/length boundaries under the matching launch |
| `test_mixed_sampling.py` | with narrow decode, a sampled request that joins a speculating greedy one is sampled from the fixed target's distribution, the join step drops the greedy request's drafts, and the greedy output stays the rule's sequence; without narrow decode, a sampled or penalized request is refused |
| `test_sampled_speculation.py` | on a launch declaring `logits`: sampled requests speculate, accept and reject, and commit the target distribution under temperature, top-k, top-p and penalties; a greedy penalized request emits its exact reference; a seeded request repeats alone and in company; greedy and sampled rows keep their own semantics in one verify |
| `test_sampled_controls.py` | on a launch declaring `logits`: `allowed_token_ids`, a two-token `bad_words` entry and `min_tokens` hold at every committed token and the pooled counts match the filtered target; logprobs report the target's raw distribution for every committed token; two regular grammars in one batch each hold over their own requests; a grammar the model drafter follows accepts drafts, which under asynchronous scheduling only the deferred grammar handoff allows; one request per control in one batch keeps its own |
| `test_request_admission.py` | logprobs, structured output, `allowed_token_ids`, `bad_words` and `min_tokens` are admitted on a launch declaring `logits` and refused with HTTP 400 on one serving only `argmax_ids`, except structured output on a launch with narrow decode (`solo`); `logit_bias` is refused on both |

The suite checks token IDs, counter deltas, or direct scheduler and runner log
evidence for each tested behavior. The capacity tests skip rather than pass
when `vllm:num_preemptions_total` did not move. A completed HTTP response alone
does not establish that drafting, overlap, or preemption occurred.

## How the tests know what the server is

A speculative server's behaviour depends on how it was launched in ways no endpoint reports. The launch is therefore declared on the command line, and a test skips unless the declared configuration is the one it needs:

| Option | Meaning |
| --- | --- |
| `--tt-spec-k` | the launched `num_speculative_tokens`; 0 skips the whole suite |
| `--tt-spec-accept-depth` | the launched `TT_SPEC_ACCEPT_DEPTH`, or `all` |
| `--tt-spec-target` | the launched `TT_SPEC_TARGET`: `depth` or `fixed` |
| `--tt-spec-drafter` | `model` for the model's own drafter, `ngram` for the host one |
| `--tt-spec-draft-policy` | the launched `TT_SPEC_DRAFT_POLICY`: `always` or `solo` |
| `--tt-spec-accept-modes` | the launched `TT_SPEC_ACCEPT_MODES`, comma-separated: `argmax_ids`, `logits`, or both |
| `--tt-spec-async-scheduling` | whether the launch kept asynchronous scheduling: `true` or `false` |
| `--tt-reference-url` | a second, unspeculated server, for the losslessness comparison |
| `--tt-spec-artifacts` | where the run manifest is written |
| `--tt-spec-server-log` | a server log to copy into the manifest directory |
| `--tt-spec-launch-args` | the exact server command, recorded in the manifest |
| `--tt-metal-home` | the tt-metal checkout whose commit and dirty diff go in the manifest |

Declaring the configuration wrongly makes tests fail rather than pass, because each asserts counter deltas that hold only for its own configuration.

## The two dummy targets, and why both exist

`TT_SPEC_ACCEPT_DEPTH` makes acceptance a knob by having the verify return each draft unchanged up to that depth. That is what every acceptance-accounting assertion wants, and it is why `test_acceptance_metrics.py` can predict the per-position counters exactly. It cannot answer whether speculation is lossless: the output of that target is a function of what was drafted, so a speculated run and a plain run are meant to differ.

`TT_SPEC_TARGET=fixed` applies the same causal successor rule to each input token and position in ordinary decode and verification: `(token * 31 + position * 7 + 11) % vocab`. Verification columns after column zero depend on preceding candidate tokens. The target does not use `TT_SPEC_ACCEPT_DEPTH` to echo a draft or force acceptance. The acceptance walk discards the suffix after rejection, so the committed sequence must match ordinary decoding. The fixed-target drafter follows the successor rule and changes proposals beyond the requested accept depth to exercise rejection.

## Launching

Common to every configuration:

```bash
source /path/to/env.sh                  # TT_METAL_HOME, the venv, HF cache
export MESH_DEVICE="(1, 1)"             # this model does no device work
PLUGIN=/path/to/vllm-tt-plugin
cd "$PLUGIN"                           # all test paths are relative to this checkout
SPEC='{"method":"custom_class","model":"vllm_tt_plugin.model_owned_drafter","num_speculative_tokens":5}'
COMMON="--model models/vllm_test_utils/spec_test
        --tokenizer meta-llama/Llama-3.1-8B-Instruct
        --additional-config {\"tt\":{\"register_test_models\":true}}"
```

Two things about invoking pytest here, both of which fail loudly rather than subtly.

The server commands below run in the foreground. Run their matching test
commands in another terminal with the same environment and checkout setup.
Use real TTNN without `tests/host-stubs` on `PYTHONPATH`.

Pass every option in `--name=value` form. These options are registered in `tests/tt/spec/conftest.py`, which pytest loads only after its first pass over the command line, so on that pass `--tt-metal-home /path/to/tt-metal` leaves the path standing as a positional argument: pytest collects that directory, walks it for `conftest.py` files, and dies importing the tt-metal checkout's root conftest before any test runs.

Put the plugin checkout first on `PYTHONPATH`, because tt-metal has a top-level `tests` package of its own and a tt-metal environment puts tt-metal ahead:

```bash
export PYTHONPATH="$PLUGIN:$PYTHONPATH"
```

The model capability contract decides whether speculation can use asynchronous
scheduling. Async speculative launches require both `supports_async_decode`
and `supports_async_spec_decode`; `supports_async_decode` alone does not cover
deferred verification. Use `--no-async-scheduling` for the synchronous
configurations below. The `async` configuration omits that option, requests
`sample_on_device_mode=decode_only`, and verifies the resolved mode in the
server log. The acceptance tests send greedy requests to exercise the
`argmax_ids` acceptance path. `test_mixed_sampling.py` checks sampled requests
beside greedy requests on a launch whose model does not serve `logits`:
ordinary decode preserves sampling when narrow decode is available, and
admission refuses sampled requests when every step verifies. That file does not
establish sampled acceptance within `argmax_ids` verification.
`test_sampled_speculation.py` and `test_sampled_controls.py` send sampled
requests and requests with logprobs, grammars and token filters that
speculate, and need the launch of recipe 8. `test_request_admission.py` checks
what each kind of launch admits.

**1. Acceptance accounting, full acceptance.**

```bash
mkdir -p /tmp/spec-run/accept-all
TT_SPEC_ACCEPT_DEPTH=-1 "$VIRTUAL_ENV/bin/python" "$PLUGIN/examples/server_example_tt.py" $COMMON \
    --no-async-scheduling --max_num_seqs 8 --max_model_len 2048 --port 8100 \
    --speculative-config "$SPEC" >/tmp/spec-run/accept-all/server.log 2>&1

"$VIRTUAL_ENV/bin/python" -m pytest tests/tt/spec/test_acceptance_metrics.py tests/tt/spec/test_concurrency.py \
    tests/tt/spec/test_termination.py \
    --tt-server-url=http://localhost:8100 --tt-model-name=models/vllm_test_utils/spec_test \
    --tt-max-num-seqs=8 --tt-spec-k=5 --tt-spec-accept-depth=all \
    --tt-spec-draft-policy=always --tt-spec-async-scheduling=false \
    --tt-spec-server-log=/tmp/spec-run/accept-all/server.log \
    --tt-spec-artifacts=/tmp/spec-run/accept-all
```

**2. Acceptance accounting, partial and none.** The same, with `TT_SPEC_ACCEPT_DEPTH=2` and `--tt-spec-accept-depth=2`, then `TT_SPEC_ACCEPT_DEPTH=0` and `--tt-spec-accept-depth=0`.

**3. Losslessness.** Two servers, one speculating and one not, both with the fixed target:

```bash
TT_SPEC_TARGET=fixed TT_SPEC_ACCEPT_DEPTH=2 "$VIRTUAL_ENV/bin/python" "$PLUGIN/examples/server_example_tt.py" \
    $COMMON --no-async-scheduling --max_num_seqs 8 --max_model_len 2048 \
    --port 8100 --speculative-config "$SPEC"
TT_SPEC_TARGET=fixed "$VIRTUAL_ENV/bin/python" "$PLUGIN/examples/server_example_tt.py" \
    $COMMON --no-async-scheduling --max_num_seqs 8 --max_model_len 2048 \
    --port 8101     # no --speculative-config

"$VIRTUAL_ENV/bin/python" -m pytest tests/tt/spec/test_lossless_device.py \
    --tt-server-url=http://localhost:8100 --tt-reference-url=http://localhost:8101 \
    --tt-model-name=models/vllm_test_utils/spec_test --tt-max-num-seqs=8 \
    --tt-spec-k=5 --tt-spec-accept-depth=2 --tt-spec-target=fixed \
    --tt-spec-artifacts=/tmp/spec-run/lossless
```

The two servers need two chips: give each one its own through `TT_VISIBLE_DEVICES`, which is what the driver does (`SPEC_CHIP` and `REFERENCE_CHIP`, defaulting to 0 and 1).

**4. Constrained capacity, for preemption.** Set the dummy model's shared KV-token budget explicitly, so concurrent requests outgrow the pool:

```bash
TT_SPEC_MAX_TOKENS_ALL_USERS=1024 TT_SPEC_ACCEPT_DEPTH=-1 \
"$VIRTUAL_ENV/bin/python" "$PLUGIN/examples/server_example_tt.py" $COMMON \
    --no-async-scheduling --max_num_seqs 8 --max_model_len 512 --port 8100 \
    --speculative-config "$SPEC"

"$VIRTUAL_ENV/bin/python" -m pytest tests/tt/spec/test_capacity.py \
    --tt-server-url=http://localhost:8100 --tt-model-name=models/vllm_test_utils/spec_test \
    --tt-max-num-seqs=8 --tt-spec-k=5 --tt-spec-accept-depth=all \
    --tt-spec-artifacts=/tmp/spec-run/capacity
```

If the capacity tests skip, the run did not reach preemption. Tune `TT_SPEC_MAX_TOKENS_ALL_USERS` against the concurrent workload while keeping each request within `--max_model_len`. Reducing `--max_model_len` alone does not reduce the dummy model's declared shared pool, whose default is 131072 tokens. A skip does not validate preemption.

**5. Adaptive model drafting.** Launch with a model drafter that offers drafts only when one request is live:

```bash
mkdir -p /tmp/spec-run/adaptive
TT_SPEC_DRAFT_POLICY=solo TT_SPEC_ACCEPT_DEPTH=-1 \
"$VIRTUAL_ENV/bin/python" "$PLUGIN/examples/server_example_tt.py" $COMMON --no-async-scheduling \
    --max_num_seqs 8 --max_model_len 2048 --port 8100 \
    --speculative-config "$SPEC" >/tmp/spec-run/adaptive/server.log 2>&1

"$VIRTUAL_ENV/bin/python" -m pytest tests/tt/spec/test_adaptive_policy.py \
    --tt-server-url=http://localhost:8100 --tt-model-name=models/vllm_test_utils/spec_test \
    --tt-max-num-seqs=8 --tt-spec-k=5 --tt-spec-accept-depth=all \
    --tt-spec-target=depth --tt-spec-drafter=model --tt-spec-draft-policy=solo \
    --tt-spec-async-scheduling=false \
    --tt-spec-server-log=/tmp/spec-run/adaptive/server.log \
    --tt-spec-artifacts=/tmp/spec-run/adaptive
```

**6. Asynchronous adaptive drafting.** This launch omits `--no-async-scheduling` and enables decode-only device sampling, which is required for ordinary decode overlap:

```bash
mkdir -p /tmp/spec-run/async
ASYNC_CONFIG='{"tt":{"register_test_models":true,"sample_on_device_mode":"decode_only"}}'
TT_SPEC_DRAFT_POLICY=solo TT_SPEC_TARGET=fixed TT_SPEC_ACCEPT_DEPTH=-1 \
"$VIRTUAL_ENV/bin/python" "$PLUGIN/examples/server_example_tt.py" \
    --model models/vllm_test_utils/spec_test \
    --tokenizer meta-llama/Llama-3.1-8B-Instruct \
    --additional-config "$ASYNC_CONFIG" --max_num_seqs 8 --max_model_len 2048 \
    --port 8100 --speculative-config "$SPEC" \
    >/tmp/spec-run/async/server.log 2>&1

"$VIRTUAL_ENV/bin/python" -m pytest tests/tt/spec/test_async_transitions.py tests/tt/spec/test_adaptive_policy.py \
    --tt-server-url=http://localhost:8100 --tt-model-name=models/vllm_test_utils/spec_test \
    --tt-max-num-seqs=8 --tt-spec-k=5 --tt-spec-accept-depth=all \
    --tt-spec-target=fixed --tt-spec-drafter=model --tt-spec-draft-policy=solo \
    --tt-spec-async-scheduling=true \
    --tt-spec-server-log=/tmp/spec-run/async/server.log \
    --tt-spec-artifacts=/tmp/spec-run/async
```

**7. Sampled requests beside a speculating one.** The adaptive drafter gives the launch narrow decode, and the fixed target gives its logits a known distribution:

```bash
mkdir -p /tmp/spec-run/mixed
TT_SPEC_DRAFT_POLICY=solo TT_SPEC_TARGET=fixed TT_SPEC_ACCEPT_DEPTH=-1 \
"$VIRTUAL_ENV/bin/python" "$PLUGIN/examples/server_example_tt.py" $COMMON --no-async-scheduling \
    --max_num_seqs 8 --max_model_len 2048 --port 8100 \
    --speculative-config "$SPEC" >/tmp/spec-run/mixed/server.log 2>&1

"$VIRTUAL_ENV/bin/python" -m pytest tests/tt/spec/test_mixed_sampling.py \
    --tt-server-url=http://localhost:8100 --tt-model-name=models/vllm_test_utils/spec_test \
    --tt-max-num-seqs=8 --tt-spec-k=5 --tt-spec-accept-depth=all \
    --tt-spec-target=fixed --tt-spec-drafter=model --tt-spec-draft-policy=solo \
    --tt-spec-async-scheduling=false \
    --tt-spec-server-log=/tmp/spec-run/mixed/server.log \
    --tt-spec-artifacts=/tmp/spec-run/mixed
```

The asynchronous variant is the launch of recipe 6 with this selection and `--tt-spec-async-scheduling=true`. On an `always` launch, the same file checks that a sampled request is refused instead.

**8. Sampled speculation.** The dummy declares the `logits` accept mode through `TT_SPEC_ACCEPT_MODES`, and under the fixed target its distribution after a token at a position is the rule's choice at 0.4 and the shared tokens 17, 4099 and 65537 at 0.3, 0.2 and 0.1, for a prefill, an ordinary decode and every verify column alike. The dummy declares `max_device_top_k: 0` and `supports_device_penalties: False`, so a step carrying a sampled or penalized row samples on the host even on a launch with `sample_on_device_mode`, and a greedy-only step can still sample on the device. Its device answer is the argmax, so it raises if a sampled row ever reaches device sampling.

```bash
mkdir -p /tmp/spec-run/sampled
TT_SPEC_TARGET=fixed TT_SPEC_ACCEPT_MODES=argmax_ids,logits TT_SPEC_ACCEPT_DEPTH=-1 \
"$VIRTUAL_ENV/bin/python" "$PLUGIN/examples/server_example_tt.py" $COMMON --no-async-scheduling \
    --max_num_seqs 8 --max_model_len 2048 --port 8100 \
    --speculative-config "$SPEC" >/tmp/spec-run/sampled/server.log 2>&1

"$VIRTUAL_ENV/bin/python" -m pytest tests/tt/spec/test_sampled_speculation.py tests/tt/spec/test_sampled_controls.py \
    --tt-server-url=http://localhost:8100 --tt-model-name=models/vllm_test_utils/spec_test \
    --tt-max-num-seqs=8 --tt-spec-k=5 --tt-spec-accept-depth=all \
    --tt-spec-target=fixed --tt-spec-accept-modes=argmax_ids,logits \
    --tt-spec-async-scheduling=false \
    --tt-spec-server-log=/tmp/spec-run/sampled/server.log \
    --tt-spec-artifacts=/tmp/spec-run/sampled
```

The distribution tests are statistical, each against a chi-square tail of 1e-4. On a synchronous launch the seeded ones draw the same tokens on every run of a correct server, so a seeded failure repeats on a rerun and needs investigating; only the unseeded check draws afresh. Under asynchronous scheduling a prefill-only step drops the model proposal of every request it hides, so arrival timing changes the draft counts and the seeded checks draw afresh too. The deterministic checks beside them are exact: every committed token must be in its context's support, and a greedy penalized request must equal its reference.

`test_sampled_controls.py` relies on how the Llama 3.1 tokenizer the recipes serve with spells the shared tokens: 17 is `"2"`, 4099 is `"pression"` and 65537 is `" Guang"`, and vLLM tokenizes the bad word `"2pression"` to `[[17, 4099]]`. Its grammars, `(2|pression)+` and `( Guang|2)+`, therefore leave the target two shared tokens to sample at every position. The model drafter proposes the rule's choice, which neither grammar admits, so structured requests accept drafts only under the n-gram drafter.

**9. The host n-gram drafter.** Replace the speculative config with
`{"method":"ngram","num_speculative_tokens":5,"prompt_lookup_min":2,"prompt_lookup_max":4}`
and pass `--tt-spec-drafter=ngram`. The n-gram drafter only drafts where the request's own text repeats, and this model's output is an ascending run that repeats no n-gram, so the prompt has to be that same run; the suite's prompts already are.

## The driver

`run_spec_regression.sh` runs every configuration in order: it launches each server, waits for it, runs the matching selection, stops the server, and writes one manifest directory per configuration. It refuses to start while another engine is alive, because a server left behind by an earlier run answers on its port and invalidates everything that follows.

```bash
tests/tt/spec/run_spec_regression.sh /tmp/spec-run                  # every configuration
tests/tt/spec/run_spec_regression.sh /tmp/spec-run capacity         # or one of them
```

The default configurations are `accept-all`, `accept-2`, `accept-0`, `adaptive`, `async`, `capacity`, `lossless`, `async-accept-0`, `async-accept-2`, `async-capacity`, `async-reset`, `async-k1`, `async-k3`, `mixed`, `async-mixed`, `sampled`, `sampled-async`, `sampled-async-device`, `sampled-solo-async`, `sampled-accept-2`, `sampled-capacity`, `sampled-logits-only`, `sampled-ngram`, and `async-logits-only`. The `async-accept-0`, `async-accept-2`, `async-capacity`, `async-reset`, `async-k1`, and `async-k3` configurations run `test_async_correctness.py` with the corresponding acceptance, capacity, reset, or draft-width setting. `mixed` and `async-mixed` run `test_mixed_sampling.py`, and the three `accept-*` configurations run its refusal test; none of them declares `logits`. The `sampled-*` configurations run `test_sampled_speculation.py`, `test_sampled_controls.py` and `test_request_admission.py` with both accept modes declared: synchronously, asynchronously on host sampling, asynchronously with decode-only device sampling (greedy steps sample on the device, sampled steps on the host), under the `solo` policy, with deliberately wrong drafts past depth 2, under a KV budget small enough to preempt, with `logits` alone, and with the n-gram drafter. `async-logits-only` runs `test_async_correctness.py` and the sampled selection asynchronously with `logits` as the only mode. `accept-all`, `accept-2` and `accept-0` also run `test_request_admission.py`, on a launch serving only `argmax_ids`. `async-reset` enables the development reset endpoint; the other configurations do not. The `lossless` configuration needs two chips and is the only configuration that launches two servers.

## The manifest

Each configuration's artifacts directory holds:

- `manifest.json`: the declared configuration, the exact launch command, the plugin and tt-metal commits with their branch, `git describe`, dirty flag, full `git diff` and untracked files, the vLLM version, the Python version, the relevant environment variables, and one record per test with the request bodies, the raw responses and the counter deltas.
- `metrics-final.txt`: the last `/metrics` scrape of the session.
- `server.log`: the server's own output, when `--tt-spec-server-log` was passed.

A device result without that is not reproducible, because these runs are taken against working trees with changes applied by hand, and the diff is part of the identity of the run.
