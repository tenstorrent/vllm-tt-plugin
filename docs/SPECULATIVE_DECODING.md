# Speculative decoding

Drafting methods, accept modes, model selection, launch settings, and request
limits.

The plugin supports speculative decoding through a runner-model contract.
`TTModelRunner` builds candidate blocks, asks the selected tt-metal adapter to
verify candidates, accepts draft tokens, and reports committed tokens to
vLLM. The selected adapter must declare
`supports_spec_decode=True` and return an admissible `SpecPlan` from
`spec_plan`. Architecture registration alone does not enable speculation.

Two drafting methods execute today:

| `speculative_config.method` | Proposal source | Required model implementation |
| --- | --- | --- |
| `ngram` | The plugin's host `NgramProposer` | `spec_plan` and multi-position verification; no model-side proposer |
| `custom_class` | The selected adapter's `propose_draft_tokens` | `spec_plan`, multi-position verification and `device_propose` in `spec_requirements` |

Three accept modes execute, chosen per step from the adapter's `SpecPlan`. With
`argmax_ids` the runner accepts drafts that equal the target argmax, which
certifies greedy requests only. With `fused_sample` the adapter accepts on the
device and returns each row's committed ids and count; it certifies the same
rows as `argmax_ids` and is asked for in its place when offered, and a call may
commit more tokens than the drafts it was sent, at most the block's
`1 + effective_k`, so a plan offering it is served with synchronous scheduling
only. With `logits` the adapter returns
full-vocabulary verify logits and the runner rejection-samples each row on the
host (`spec_accept.accept_sampled_drafts`), so sampled and penalized requests
speculate losslessly under temperature, top-k, top-p, presence, frequency and
repetition penalties and seed, and under structured output, `allowed_token_ids`,
`bad_words` and `min_tokens`, with logprobs returned for every committed token.
No production tt-metal adapter declares `logits`
yet; tt-metal's `DummySpecDecodeModel` validates the path.
`docs/install-vllm-tt.sh` installs `numba` for `NgramProposer`.
Scheduler-owned paged drafter caches and `TTLaneCoordinator` execution are not
implemented for this contract.

## Model selection and launch settings

The following distinctions describe the Gemma serving classes in tt-metal as
of 2026-10-01 ([Gemma4 source](https://github.com/tenstorrent/tt-metal/blob/06f224434f2b5e3f4a9a048de5e049cedd626343/models/demos/gemma4/tt/generator_vllm.py),
[DiffusionGemma source](https://github.com/tenstorrent/tt-metal/blob/06f224434f2b5e3f4a9a048de5e049cedd626343/models/experimental/diffusion_gemma/tt/generator_vllm.py)).
The tt-metal model recipe determines supported checkpoints,
hardware, batch sizes and context lengths; these declarations alone do not
establish validation for every configuration.

| tt-metal serving class | Execution path | How the operator selects speculation |
| --- | --- | --- |
| `Gemma4DFlashContractForCausalLM` | Runner-model contract, `output_tokens_per_step=1` | Select this class and pass the `custom_class` settings below |
| `Gemma4DFlashForCausalLM` | Adaptive block output; the model owns its draft/verify loop | Select this class without `speculative_config` |
| `Gemma4MTPForCausalLM` | Adaptive block output; no MTP contract adapter is present | Select this class without `speculative_config` |
| `DiffusionGemmaForCausalLM` | Fixed block output, not speculative decoding | Follow [DiffusionGemma](diffusion-gemma.md); do not pass `speculative_config` |

New speculative adapters should implement the runner-model contract. Migrating
the existing dFlash and MTP speculative block-output classes does not require
removing DiffusionGemma's fixed block output.

`Gemma4DFlashContractForCausalLM` admits `max_num_seqs > 1`, but the current
adapter speculates only for a request that decodes alone. Shared prefill or a
peer joining the request's decode step ends speculation for that request;
the request continues ordinary decode and does not resume drafting when the
peer leaves. Temporary unscheduling alone preserves the request's retained
proposal. Admitting concurrent requests does not establish batched dFlash
speculation.

For a compatible Gemma4 dFlash model recipe, select the contract class for the
architecture the checkpoint uses. For example, a checkpoint that resolves to
`TTGemma4ForCausalLM` uses:

```bash
export TT_MODEL_CLASS_OVERRIDES="TTGemma4ForCausalLM=models.demos.gemma4.tt.generator_vllm:Gemma4DFlashContractForCausalLM"
export GEMMA4_DFLASH_VERIFY=5
export GEMMA4_CHUNKED_PREFILL_TRACE=0
```

Add the following arguments to the compatible model's server command. The
`model` value is a dispatch marker, not a checkpoint or an importable proposer:

```text
--speculative-config '{"method":"custom_class","model":"vllm_tt_plugin.model_owned_drafter","num_speculative_tokens":5}'
--no-async-scheduling
```

`Gemma4DFlashContractForCausalLM.spec_plan` uses
`effective_k=GEMMA4_DFLASH_VERIFY` (default 5). `spec_plan` rejects smaller
requested draft lengths, and `TTPlatform` reduces larger requested draft
lengths to `effective_k`. To request async scheduling, set
`GEMMA4_CONTRACT_ASYNC=1` before model import and replace
`--no-async-scheduling` with `--async-scheduling`. Both
`supports_async_decode` and `supports_async_spec_decode` must be true.
Verification steps remain serialized through acceptance and proposal;
eligible ordinary decode steps can overlap. Standard multi-process DP is
distinct from the unsupported `TTLaneCoordinator` path. Device validation of
contract async execution with DP greater than one remains unverified here.

Two model-side limits require attention in current dFlash recipes:

- Keep `GEMMA4_CHUNKED_PREFILL_TRACE=0`: traced prefill replay does not capture
  the dFlash hidden-state taps
  ([tt-metal #58432](https://github.com/tenstorrent/tt-metal/issues/58432)).
- A bounded sliding KV ring needs enough capacity to preserve the attention
  window during verification. The contract adapter declines drafting when the
  bounded sliding KV ring cannot safely hold the candidate block; this can
  reduce long-context generation to ordinary decode. The
  [contract CI recipe proposed in tt-metal #57855](https://github.com/tenstorrent/tt-metal/blob/b927276ee8f8c3f0b07e02934d1f69fc15faad17/tests/pipeline_reorg/vllm_model_tests.yaml#L206-L226)
  uses `GEMMA4_SPEC_RING_HEADROOM_BLOCKS=16` with a 64-token page size.
  Extra ring capacity consumes KV memory, so use the model recipe's matching
  memory budget. Automatic sizing remains tracked by
  [tt-metal #57788](https://github.com/tenstorrent/tt-metal/pull/57788).
  The adaptive block-output dFlash class only warns about insufficient ring
  capacity and can corrupt in-window KV
  ([tt-metal #57701](https://github.com/tenstorrent/tt-metal/issues/57701)).

## Request controls and sampling limits

On an adapter that serves only `argmax_ids`, which is every production adapter
today, use `temperature=0` with no penalties to exercise speculation.
`TTModelRunner._publish_draft` withholds drafts for requests with non-zero
temperature or penalties.

**A sampled request never enters an `argmax_ids` verify**, with one
exception below. A verify in `argmax_ids` mode commits the target argmax on
every row, so it cannot apply a row's temperature or penalties. When the model
supports narrow decode, every step that includes a sampled or penalized
request runs as the ordinary decode, with the selected model's normal sampling
path; the other rows' drafts on that step are dropped, so no request
speculates while a sampled one shares its batch. A model without narrow decode
verifies every decode step, so `TTPlatform.validate_request` refuses a request
with a non-zero temperature or a penalty on that launch. An adapter that also
declares `logits` does not have this limit: a step with a sampled or penalized
row verifies in `logits` mode, and the runner samples every row from its own
distribution (section 4h of the contract).

**The exception: an adapter declaring `spec_ids_are_sampled`.** Its
`argmax_ids` verify of a step that samples on the device answers a drafted
sampled row with the device sampler's draws under that row's own temperature,
top-k, top-p and seed, so the id walk is exact rejection sampling and a
request whose only non-greedy control is its temperature speculates. What to
expect on such an adapter:

- it applies only while the step actually samples on the device: configure a
  `sample_on_device_mode` (the capability needs `supports_sample_on_device`),
  and keep requests within the device sampler's limits (the
  [default top-k](CONFIGURATION.md#default-top-k-for-device-sampling)); a step any row
  of which samples on the host withholds the drafts and runs as before;
- a presence, frequency or repetition penalty keeps a request plain, unless
  the adapter also declares `supports_spec_device_penalties` (below);
  logprobs, `bad_words`, `allowed_token_ids` and `min_tokens` are refused on
  a speculative launch, and structured output unless the plan keeps
  `supports_narrow_decode` (see below);
- on an adapter that also serves `logits`, the device draws take precedence on
  a device-sampled step and the host `logits` walk serves the rest;
- a launch without narrow decode still refuses sampled and penalized requests
  per request: the capability lifts the temperature rule for draft
  publication, not for admission.

Section 4i of [the model contract](SPEC_DECODE_CONTRACT.md) gathers the
rules.

On an adapter that serves `logits`, logprobs, structured output, `bad_words`,
`allowed_token_ids` and `min_tokens` speculate too: the host accept walk
applies each of them at every candidate column and returns each committed
token's logprobs, as upstream's rejection sampler does. On an adapter whose
speculative plan has no `logits` accept mode (`argmax_ids` or `fused_sample`
only), `TTPlatform.validate_request` rejects those five on a speculative
launch, except structured output on a launch with narrow decode
(`supports_narrow_decode`), which decodes such a request without speculation;
while it runs, no request speculates on a step it shares (section 4d of
[the contract](SPEC_DECODE_CONTRACT.md)). A request with tools is such
a request too when the server constrains every tool call
(`--tool-strict-level function` or `parameter`, or a parser default such as
`glm47`'s); `--tool-strict-level auto` keeps a `tool_choice` `auto` request
with non-strict tools, and without `parallel_tool_calls: false`, speculating.
`logit_bias` is rejected on every speculative launch,
and vLLM itself rejects it first. Prompt logprobs remain unsupported for all
TT models. Only vLLM's Python frontend runs these checks, so a speculative
launch with `VLLM_USE_RUST_FRONTEND=1` is refused at startup.

On an adapter declaring `supports_spec_device_mask`, a speculative step whose
rows carry structured output, `allowed_token_ids`, `bad_words` or a pending
`min_tokens` verifies in `argmax_ids` mode under a device token mask when the
step samples on the device and the mask certifies its rows, also on a plan
that offers `fused_sample`. Without `logits`, such a launch admits
those four when its plan keeps `supports_narrow_decode`, a
`sample_on_device_mode` is set and it runs no TT lanes; a step that cannot
carry the mask runs as the ordinary decode (section 4j of
[the contract](SPEC_DECODE_CONTRACT.md)).

On an adapter declaring `supports_spec_device_logprobs`, a request that asks
for `logprobs` from 0 to 20, without `logprob_token_ids` and without a control
the token mask applies, on a launch with the default `raw_logprobs`
`logprobs_mode` and a plan that offers no `fused_sample`, does not force the
`logits` verify: the `argmax_ids` verify returns each committed token's
logprob, rank and top 20 alternatives with its ids, so such a request
speculates as a greedy one does (a sampled one on a device-sampled step of an
adapter declaring `spec_ids_are_sampled`). A step built as the ordinary decode
returns the device sampler's logprobs instead, under that sampler's own
limits. Admission does not change: a plan without `logits` still refuses
logprobs (section 4k of [the contract](SPEC_DECODE_CONTRACT.md)).

On an adapter declaring `supports_spec_device_penalties` (with
`spec_ids_are_sampled`), a request with a presence, frequency or repetition
penalty speculates on a step that samples on the device: the adapter applies
the penalties to every column of its verify, so the `argmax_ids` verify
certifies the request and chained verifies continue it. A penalised request
that also asks for logprobs keeps the `logits` verify, and its ordinary decode
samples on the host. Admission does not change (section 4l of
[the contract](SPEC_DECODE_CONTRACT.md)).

On an adapter declaring `supports_spec_device_top_p` (with
`spec_ids_are_sampled`), a sampled request with `top_p` below 1 and no
`top_k` speculates on a launch whose plan offers no `fused_sample`: its
`argmax_ids` verify samples on the device although its top-k exceeds
`max_device_top_k`, because the adapter draws from vLLM's full nucleus. Its
ordinary decode steps sample on the host, no verify chains behind a verify
that holds it, and no prefill runs behind such a verify (section 4m of
[the contract](SPEC_DECODE_CONTRACT.md)).

See [the model contract](SPEC_DECODE_CONTRACT.md) for candidate shapes,
acceptance, K+1 lookahead reservation and lifecycle hooks. See
[the capability reference](MODEL_CAPABILITIES.md) for defaults and
validation, and [the speculative server tests](../tests/tt/spec/README.md) for
the dummy model's validation scope.
