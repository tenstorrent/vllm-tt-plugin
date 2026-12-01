# Contributing to `vllm-tt-plugin`

Thank you for your interest in contributing to `vllm-tt-plugin`! Contributions include
documentation, bug fixes, tests, performance improvements, and model integrations.
Start with the problem, agree on the scope, and keep the result small enough for a human
to understand and validate end to end.

## How to Contribute

Search existing [discussions](https://github.com/tenstorrent/vllm-tt-plugin/discussions),
[issues](https://github.com/tenstorrent/vllm-tt-plugin/issues), and
[pull requests](https://github.com/tenstorrent/vllm-tt-plugin/pulls) before starting.
Coordinate on existing work instead of opening a competing pull request.

### Asking Questions

Use Discussions for questions, ideas, and uncertain proposals. Not every idea
needs an implementation; establish the requirement before starting a large change.

### Creating Issues

Open an issue for a reproducible bug or a planned enhancement. Use the applicable
[issue template](.github/ISSUE_TEMPLATE/); if none fits, describe the problem,
expected behavior, and evidence needed to reproduce or assess it. Include relevant
versions and runtime configuration. Add appropriate labels, plus assignees,
project information, and priority when applicable.

**Open or link the corresponding issue before submitting a pull request to `main`.**
An existing tracking issue qualifies. The issue describes the problem or
proposal; the pull request describes its implementation and validation.

## Prepare the Change

Use the [README environment setup](README.md#environment-setup), or the
[host-only setup](tests/README.md#host-only-setup) when working without
Tenstorrent hardware. Then install the pre-commit hooks once, so the checks run
on every `git commit`:

```bash
uv pip install -e ".[dev]"
pre-commit install
```

Python changes under `src/vllm_tt_plugin/` take effect after restarting the
Python or vLLM process. Reinstall the plugin when package metadata or entry
points change, such as edits to `pyproject.toml`.

The shared [engineering standards](AGENTS.md#7-engineering-standards) define design,
typing, numpydoc, examples, exceptions, and test expectations. Consult
[state and fixture isolation](AGENTS.md#8-state-and-fixture-isolation) when
changing shared state or test setup.

Start with the [design direction and reference examples](AGENTS.md#design-direction-and-reference-examples)
for logprobs, logging, parsers, and their tests. The [testing map](tests/README.md)
explains the unit, integration, support, and device-test layout and commands.

For model integrations, start with the
[model-plugin interface](docs/MODEL_INTERFACE.md) and its linked contracts.
Update affected interface pages with model-facing changes. Follow the
[repository boundaries](AGENTS.md#repository-boundaries) and cross-link paired
plugin and model pull requests.

### Package versions

Follow the versioning rule in [pyproject.toml](pyproject.toml). Update the literal
`__version__` in [the package initializer](src/vllm_tt_plugin/__init__.py) for each
plugin release; `pyproject.toml` reads it dynamically.

### Upgrading vLLM

[`docs/install-vllm-tt.sh`](docs/install-vllm-tt.sh) owns vLLM dependency
resolution; [dependency ownership](README.md#dependency-ownership) explains
why. Read it and [`docs/vllm-overrides.txt`](docs/vllm-overrides.txt) before
changing either. Assess upstream changes with the
[upgrade assessment prompt](.github/prompts/vllm-upgrade-assessment.prompt.md).

When bumping the pinned vLLM version, change all of the following together:

- `docs/install-vllm-tt.sh`: the `common.txt` URL (the `v0.x` tag) and the
  `vllm==0.x` install line. Do **not** touch the `torchvision==0.x` line: it
  tracks tt-metal's `requirements-dev.txt` and must match its torch pair.
- `README.md`: the stated version and the `launcher.py` package-layout note.
  Leave generic `compat/vllm-X.Y.Z` guidance generic.
- `docs/diffusion-gemma.md`: the pinned-build version and any affected
  reasoning/tool parser compatibility guidance.
- `docs/vllm-overrides.txt`: re-check every override against the new
  `common.txt` and the tt-metal environment, including version ceilings.

The script installs vLLM with `--no-deps`, so the resolved version and the
documented pin can diverge silently. Confirm the installed version after
installing:

```bash
"$VIRTUAL_ENV/bin/python" -c "import vllm; print(vllm.__version__)"
```

## Submitting Pull Requests

Pull requests are reviewed on a **weekly basis**.

### Pull Request Guidelines

- Fill in the [pull request template](.github/pull_request_template.md) and link
  the corresponding issue.
- Keep the pull request focused on one logical change.
- Follow the [engineering standards](AGENTS.md#7-engineering-standards) and
  [validation instructions](AGENTS.md#4-linting-formatting-and-pre-commit).
  Record commands, results, and validation gaps in the template's Validation
  section.
- Title the pull request with one bracketed label: `[bug]`, `[feat]`, `[perf]`,
  `[ref]`, `[test]`, `[ci]`, `[doc]`, or `[deps]`. For example,
  `[bug] Reject invalid device IDs for standard TT DP.`
- Name branches `<user>/<label>.<short-description>`, with dashes, not
  underscores.
- Write concise, imperative commit subjects with a bracketed label, for example
  `[feat] Enable on-device grammar sampling.` Add details when useful.
  Commit messages describe what changed and why. Keep validation commands,
  results, and pass/fail notes in the PR's Validation section or the task
  handoff, not in commit messages.
- Add appropriate labels; codeowners should specify priority.
  [CODEOWNERS](.github/CODEOWNERS) assigns reviewers.

**Keep the pull request in draft while implementation, local checks, or applicable**
**manually dispatched validation are incomplete.** Once those checks pass, mark it
ready to trigger automatic PR checks. The
[CI workflow](.github/workflows/lint-and-host-tests.yaml) skips draft PRs, so
its automatic checks cannot be a prerequisite for leaving draft. Confirm the
required checks and applicable manual validation pass before requesting final
review and merging.

### Continuous integration

- [Lint and host tests](.github/workflows/lint-and-host-tests.yaml) runs for
  non-draft pull requests into `main` and `release/*`. Converting to draft
  cancels an in-progress run. `required-checks` gates on `pre-commit` and all
  `host-tests-stubbed` legs; require that aggregate check in branch rules.
- The [stubbed host workflow](.github/workflows/host-tests-stubbed.yaml) tests
  Python 3.12 through the documented install script. The release watcher also
  uses it for compatibility checks.
- `host-tests-ttnn` tests real `ttnn` Ubuntu 24.04 release images without
  hardware and is advisory. Its tag resolution is independent of the required
  stubbed job. Both jobs install pytest through `.[dev]`.
- CI resolves torch from tt-metal's `tt_metal/python_env/requirements-dev.txt`
  with [tt-metal-torch-pin.sh](.github/scripts/tt-metal-torch-pin.sh): the
  stable tag for stubbed tests and each tested tag for real-`ttnn` tests. Read
  the workflows for matrix and dispatch details.
- There is no hardware CI. Plugin pull requests do not dispatch tt-metal
  `vllm-model-tests`; see [device validation](AGENTS.md#5-continuous-integration)
  for what device-affecting changes must record instead.
- [close-stale.yaml](.github/workflows/close-stale.yaml) and
  [remove-stale-branches.yaml](.github/workflows/remove-stale-branches.yaml)
  define inactivity automation: timers, exemptions, and whether deletion is
  enabled.

### Responding to Change Requests

Address feedback with focused commits. If you rewrite commits with
`git rebase -i`, coordinate with collaborators and use `git push --force-with-lease`
when updating the remote branch. Re-run checks affected by the revisions and
update Validation before requesting another review.

AI-assisted contributions must also follow [AGENTS.md](AGENTS.md).

## Code of Conduct

This project adheres to the
[Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By participating,
you are expected to uphold this code. Please report unacceptable behavior to
ospo@tenstorrent.com.
