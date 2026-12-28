---
name: "Implement device grammar"
description: "Implement and benchmark device grammar for one tt-metal model."
argument-hint: "MODEL [SKU]"
agent: agent
---

# Usage

```text
Follow .github/prompts/device-grammar.prompt.md for MODEL [SKU].
```

- `MODEL` — Model name or checkpoint ID.
- `SKU` — Infer from tt-metal's `tests/pipeline_reorg/vllm_model_tests.yaml` if omitted.
- Start at the plugin root. Pin its commit.
- Work from `~/tt-metal` using its [prepared environment](../../docs/INSTALLATION.md#environment-setup).
- Push, dispatch CI or open PRs only when authorized.

## Run

| Step | Action |
| --- | --- |
| Select | Model filters match substrings. Check matching jobs, [adapter](../../docs/MODEL_SETUP.md#registration-and-class-declarations) and SKU. |
| Baseline | Record the tt-metal base SHA. Branch temporary `ci` from it. Apply [CI overrides](../../docs/DEVICE_GRAMMAR_CONTRACT.md#device-tests-and-benchmark) there, push and run host-grammar CI. |
| Implement | After baseline passes, branch `feat` from the base SHA. Follow the [test-first contract](../../docs/DEVICE_GRAMMAR_CONTRACT.md#quick-guide). |
| Validate | After host tests pass, merge `feat` → `ci`. Push and dispatch again with identical inputs. |
| Compare | Monitor to completion. [Compare](../../docs/DEVICE_GRAMMAR_CONTRACT.md#compare-host-and-device-grammar) jobs by name, SKU and effective settings. |

## Failed baseline

- Infrastructure failure — Retry the same revision.
- Configuration error — Correct `ci` and rerun the baseline.
- Host-grammar bug — Branch `fix` from the base SHA.
  1. [Test and fix](../../CONTRIBUTING.md#test-design-and-review-evidence) the bug on `fix`.
  2. Merge `fix` → `ci`. Push and rerun host-grammar CI.
  3. Once it passes, propose `fix` separately and stop.

- Next task — Branch `feat` from the verified `fix` SHA.

## Retry and resume

- Fix code on its branch. Merge again before redispatching.
- Changed settings — Repeat both runs from the same base.
- CI unavailable — Report pending runs. Keep validation incomplete.
- Save branch names, SHAs, run IDs and artifacts locally.
- Resume monitoring existing runs before dispatching replacements.

## Output

- Review branch — `fix` or `feat`. Exclude temporary CI changes.
- Report tests, run links and gaps for either branch.
- For `feat`, include timed device usage and benchmark comparisons.

## References

- [Gemma4](https://github.com/tenstorrent/tt-metal/pull/68349/files) — Mask propagation through sampling wrappers.
- [Qwen3.8 QB2](https://github.com/tenstorrent/tt-metal/pull/70155/files) — Separate sampling traces.
- [Granite 4.2 QB2](https://github.com/tenstorrent/tt-metal/pull/71094/files) — Activation before sampler construction.
