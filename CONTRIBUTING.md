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

## Repository scope

`vllm-tt-plugin` integrates Tenstorrent hardware into vLLM through vLLM's
standard out-of-tree plugin mechanism. Two entry points, both declared in
`pyproject.toml`, activate platform detection and registration:

- `vllm.platform_plugins:tt` maps to `vllm_tt_plugin.entrypoints:platform_plugin`
- `vllm.general_plugins:tt_model_registry` maps to `vllm_tt_plugin.entrypoints:register`

Platform detection and model registration gate on `import ttnn`; without it,
the plugin does not select the TT platform or register TT models.

The plugin is self-contained by design. Model registration, platform detection,
config validation, scheduling, worker execution, model loading, async decode,
and all three (data-parallelism) execution modes live here.

### Repository boundaries

| Repository | Role today |
|---|---|
| `tenstorrent/vllm-tt-plugin` | The plugin. The only place plugin code lives. |
| `tenstorrent/tt-metal` | TTNN ops and the (legacy) model side. Generators, model classes, and the `model_capabilities` declarations the plugin reads. |
| `tenstorrent/tt-transformers` | Newly established package for model implementations. |
| `tenstorrent/vllm` | Deprecated fork. Do not mirror changes there or use it as a reference for current behavior. |
| `vllm-project/vllm` | Upstream vLLM. |

## Prepare the Change

Use the [environment setup](docs/INSTALLATION.md#environment-setup), or the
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

The [engineering standards](#engineering-standards) define design, typing,
numpydoc, examples, exceptions, tests, state isolation, and model capabilities.
The [testing map](tests/README.md) explains the unit, integration, support, and
device-test layout and commands.

For model integrations, start with the
[model-plugin interface](docs/MODEL_INTERFACE.md) and its linked contracts.
Update affected interface pages with model-facing changes. Follow the
[repository boundaries](#repository-boundaries) and cross-link paired
plugin and model pull requests.

### Package versions

Follow the versioning rule in [pyproject.toml](pyproject.toml). Update the literal
`__version__` in [the package initializer](src/vllm_tt_plugin/__init__.py) for each
plugin release; `pyproject.toml` reads it dynamically.

### Upgrading vLLM

[`docs/install-vllm-tt.sh`](docs/install-vllm-tt.sh) owns vLLM dependency
resolution; [dependency ownership](docs/INSTALLATION.md#dependency-ownership) explains
why. Read it and [`docs/vllm-overrides.txt`](docs/vllm-overrides.txt) before
changing either. Agents assess upstream changes with
`.github/prompts/vllm-upgrade-assessment.prompt.md`.

When bumping the pinned vLLM version, change all of the following together:

- `docs/install-vllm-tt.sh`: the `common.txt` URL (the `v0.x` tag) and the
  `vllm==0.x` install line. Do **not** touch the `torchvision==0.x` line: it
  tracks tt-metal's `requirements-dev.txt` and must match its torch pair.
- `README.md`: the stated version and the `launcher.py` package-layout note.
  Leave generic `compat/vllm-X.Y.Z` guidance generic.
- `docs/INSTALLATION.md`: the vLLM version in the dependency table.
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

## Engineering standards

These standards apply to new and substantively changed code, including
internal helpers. A mechanical edit does not require rewriting unrelated code.
Existing debt is not permission to repeat it.

### Design direction and reference examples

1. Favor clear module and class hierarchies, small cohesive files, and code a
   reader can follow from entry point to result.
2. Keep code, abstractions, comments, and test scaffolding proportional to the
   behavior they explain or verify.
3. Prefer direct control flow. Remove duplication and obsolete code while
   preserving explicit contracts and meaningful coverage.
4. Apply the same direction to tests: focused scenarios, visible setup and
   assertions, and purposeful fixtures and helpers.
5. Use the implementations and tests below as worked examples. Adapt their
   patterns to the responsibility and actual callers of the code being changed.

| Area | Implementation | Tests |
|---|---|---|
| Logprobs | [logprobs.py](src/vllm_tt_plugin/logprobs.py) | [Unit](tests/unit/test_logprobs.py), [decode integration](tests/integration/test_decode_logprobs.py) |
| Logging | [logger.py](src/vllm_tt_plugin/logger.py) | [Unit](tests/unit/test_logger.py) |
| Parsers | [Kolibri adapter](src/vllm_tt_plugin/parsers/kolibri1.py), [registration](src/vllm_tt_plugin/parsers/registration.py) | [Unit](tests/unit/parsers/test_kolibri1.py), [registration integration](tests/integration/test_parser_registration.py) |

### Responsibilities, state, and dependencies

1. Give each module one explainable responsibility.
2. A module docstring states the module's purpose, principal entry points, and
   relevant boundaries.
3. Order module contents so a reader can follow the entry points into their
   helpers.
4. Keep files compact. Split a growing file along responsibility boundaries
   when its size obscures that flow; keep related behavior together.
5. Order class members by role: construction (`__new__`, `__init__`,
   `__post_init__`, alternative-constructor classmethods); primary public
   attributes, properties, and methods; secondary public members; protected and
   private helpers; helper staticmethods last. Keep field declarations together
   where Python or dataclasses require it.
6. Use functions for operations and classes for cohesive state, identity, or
   lifecycle behavior.
7. Add an abstraction only when actual callers need a responsibility that
   existing objects cannot express clearly. Do not add wrappers, base classes,
   or delegation layers just to follow a pattern.
8. Give mutable state an explicit owner. Document who initializes, mutates, and
   releases it, its lifetime, and any ordering or concurrency constraints.
9. Distinguish borrowed and owned buffers where that affects correctness.
10. Direct dependencies from orchestration to the operations it uses.
11. Extract behavior only behind a clear interface. Moving coupled code to
    several files without clarifying its contract is insufficient.
12. Prefer an existing responsible module over a miscellaneous helpers module.
13. Identify which interfaces callers may rely on and which helpers are
    internal. Check callers before changing either.
14. For a refactor, state which observable behaviors it preserves. Explain
    intentional corrections, including changes to exceptions, warnings, or
    logging.
15. Reuse existing paths, delete code the change makes unreachable, and keep
    unrelated cleanup separate.
16. Every hunk serves the stated change. Explain changed constants and
    defaults explicitly.

### Types, docstrings, and examples

1. Use concise, meaningful names. Let the enclosing module, class, or function
   supply context: prefer `from_top_k_logprobs(logprobs, ...)` over
   `from_top_k_logprobs(top_k_logprobs, ...)`. Keep distinctions needed to
   understand the value; avoid cryptic abbreviations.
2. Annotate parameters, return values, and non-obvious stored state of new and
   substantively changed functions and methods.
3. Types describe the runtime values callers actually pass. Avoid `Any` or
   unstructured containers when the contract is known. Do not add a runtime
   wrapper merely to add types.
4. Document every module, class, function or method, and nontrivial variable,
   including internal ones.
5. Use [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html): a
   one-liner, then optional details and the applicable sections below.
6. Keep docstrings concise but informative: they carry the contract and the
   non-obvious reasoning, so the code needs few inline comments.
7. Add a section only when it states something the signature and the
   one-liner do not.

   | Section | Required content when applicable |
   |---|---|
   | `Parameters` | Meaning, constraints, defaults with behavioral significance, and input ownership |
   | `Returns` / `Yields` | Result meaning, ordering, ownership, and sentinel values |
   | `Raises` | Deliberate exception types and the conditions that trigger them |
   | `Attributes` | Caller-visible state and its meaning |
   | `Notes` | Non-obvious algorithm, mutation, lifecycle, or concurrency rules |
   | `Examples` | Minimal use of the principal standalone interfaces |
   | `See Also` | References to owners of the object, related objects, etc. |

8. Document tensor shapes, dimension meanings, dtypes, layouts, and units
   where they form part of the contract.
9. Describe mutation and other side effects. Do not list every incidental
   exception a dependency might raise.
10. Give principal standalone APIs small, deterministic examples with explicit
    inputs and observable results. Include imports and required setup; do not
    require unrelated engine scaffolding. State hardware prerequisites when
    needed.
11. Run executable examples with doctest or a named test exercising the same
    example, and record the command and result.
12. Put durable explanations in docstrings. Keep inline comments concise and
    local to a non-obvious operation, ordering constraint, or invariant.
13. Bug-fix history belongs in commits, pull requests, or issues, not in
    comments above repaired code.
14. Update inaccurate comments and docstrings with the code.

### Validation, exceptions, and diagnostics

1. Validate at the boundary that owns the requirement.
2. Distinguish invalid caller input from broken execution state.
3. Raise useful exceptions with the relevant offending values. Never use
   runtime `assert` or invent a fallback that continues after a broken
   invariant: Python run with `-O` removes asserts. `assert` in pytest tests
   is required. Existing production asserts in `src/` are debt; do not convert
   them in an unrelated pull request.
4. Reuse an appropriate exception type. Prefer domain exceptions or a
   hierarchy, especially when callers need that distinction.
5. Preserve the cause when translating exceptions with `raise ... from exc`.
6. Warn for recoverable conditions that need attention.
7. Log meaningful events at the appropriate level with enough context to act.
   Make logs concise, readable, traceable, and searchable.
8. Avoid duplicate reports, routine per-step noise, and expensive formatting
   when logging is disabled.
9. Code that runs more than once per process, such as plugin entry points and
   platform hooks, logs only what changed. Test it by calling it twice.

### Test design and review evidence

1. **Write tests first for bug fixes and new behavior.** Each test must fail
   before the change and pass after it. Do not invent post-hoc tests addressing
   only symptoms.
2. A bug fix needs a regression test that exercises the failed mechanism and
   fails on the old code, or an explanation of how existing coverage already
   exercises it.
3. A behavior-preserving refactor may use retained coverage. Do not
   manufacture tests solely to validate a move or rename.
4. Documentation changes need applicable link, example, and consistency checks.
5. Place tests by what they touch. Keep unaffected legacy tests in place. See
   the [testing map](tests/README.md) for commands and fixture boundaries.
   - `tests/unit/test_<module>.py`: one plugin module, reading or mutating no
     process-global vLLM, Transformers, or `TTPlatform` state.
   - `tests/integration/`: tests that touch such state, such as registries,
     the platform, or entry points, or that combine plugin components,
     including hardware-free ones.
   - `tests/tt/`: device tests.
6. Test behavior and the mechanism that guarantees it. Test private helpers
   only when they own the relevant mechanism.
7. Avoid tests that merely repeat implementation steps or freeze an incidental
   call shape or full error string.
8. Group related guarantees in focused test files.
9. Keep setup compact, and fixtures and helpers close to the cases they serve.
10. Parameterize equivalent cases with meaningful IDs; keep distinct behaviors
    readable.
11. Test classes are optional, not a required mirror of production classes.
    Prefer them for local fixtures and specific, focused scenarios or helpers.
12. Give reused or non-obvious fixture and case structures typed, named fields,
    so readers can identify each value without tracing tuple positions.
13. Give every test module, class, function, and fixture a docstring: a
    one-liner stating the guarantee or setup it provides, then details only
    for non-obvious intent.
14. Add an assertion message only when the assertion alone does not show what
    failed, such as a bare truth check; include the offending values.
15. Follow the reference tests in
    [design direction and reference examples](#design-direction-and-reference-examples)
    for layout, fixtures, and docstrings.
16. Keep inputs deterministic unless randomness is under test. Restore mutable
    global state.
17. Share builders through test support modules or fixtures, never imports
    from neighboring test files.
18. Unit setup avoids unrelated engine, platform, or device initialization;
    inspect inherited fixtures as well. Keep engine-reset fixtures scoped to
    the integration tests that need them; see the
    [unit fixture override](tests/unit/conftest.py).
19. Verify isolation both when running unit tests alone and through normal
    host collection.
20. Make fakes and stubs cover every attribute the code under test reads.
    Prefer copies of real objects, such as vLLM registries, over partial
    stand-ins.
21. Review findings must identify a concrete violated requirement or reachable
    incorrect behavior, with evidence from the affected code or documentation.
22. Separate optional suggestions from defects; a review with no findings is
    valid. Do not demand speculative guards, configuration, or abstractions.

### State and fixture isolation

Resolved TT state lives in two places. Pick the one that matches the value's
lifetime:

- **`VllmConfig.additional_config`** via `store_tt_*` / `get_tt_*` in
  `src/vllm_tt_plugin/config.py`, for values a scheduler or worker must read
  after copy or pickle, such as `output_tokens_per_step` and lane count.
- **`TTPlatform` class attributes**, which are process-global: one test that
  calls `check_and_update_config` configures every later test.

Fixture rules; [fixture boundaries](tests/README.md#fixture-boundaries)
explains the mechanics:

- Add each new `TTPlatform` class attribute to `_TT_PLATFORM_CONFIG_ATTRS` in
  `tests/conftest.py`, or it leaks into unrelated tests.
- When adding an `_install_*_patch`, extend the restore set of the autouse
  `reset_tt_platform_class_state` fixture for every modified target and
  marker. Restoring class attributes alone does not undo installed wrappers.
- Neutralize a new autouse fixture that imports the plugin in
  `tests/tt/conftest.py`, under the same name.
- Defer plugin imports in a conftest into the fixture body; a module-scope
  import is circular.
- Put host-only tests under `tests/`, not `tests/tt/`. CI runs
  `tests/ --ignore=tests/tt`.

### Model interface and capabilities

Before changing model registration, construction, KV allocation, forward calls,
or lifecycle hooks, read [docs/MODEL_INTERFACE.md](docs/MODEL_INTERFACE.md)
and the relevant linked references. Update the affected interface pages in the
same PR when changing model-facing arguments, return values, capability
consumers, or state ownership. Keep API reference details in `docs/`; keep
contribution rules in this file.

New behaviour is gated on capabilities a model class declares, not on a new
model-type allowlist. `TTPlatform.check_and_update_config` reads a
`model_capabilities` dictionary off the model class at config time, before an
instance exists. The authoritative key inventory, absent-value defaults,
validation rules, and `SpecPlan` fields are in
[docs/MODEL_CAPABILITIES.md](docs/MODEL_CAPABILITIES.md). Update that reference
when changing a capability consumer or a model declaration. It also lists the
runtime consumers that read `model_capabilities` directly and the
[hooks that are not capability keys](docs/MODEL_CAPABILITIES.md#hooks-that-are-not-capability-keys).
Keep class and instance declarations consistent.

Absent keys default via `.get`. That is the live contract. Do not add
fail-on-missing for a new key unless the matching tt-metal generators will
declare it in the same change. Raise when a *present* value contradicts
another resolved property (block-output plus prefix caching; DiffusionGemma
without `output_tokens_per_step > 1`) or when an operator request is
unsupported. Use the existing validation conventions and include the
contradictory values in the error.

Leftover identity gates still exist. Do not copy them for new work, and do
not remove them in an unrelated pull request:

- lane-DP folding: GPT-OSS identity check
- GPT-OSS top-K logprobs: `hf_config.model_type == "gpt_oss"`

The model classes and their capability declarations live in **tt-metal**, under
`models.ttt_compat.tt.generator_vllm` and the per-demo generators such as
`models.demos.llama3_70b_galaxy.tt.generator_vllm`. However, `ttt_compat` is a
legacy subpackage and accepts only bug fixes; the new **tenstorrent/tt-transformers**
repository re-implements model building blocks and we should strive to adapt to
it as much as possible. tt-metal's `models/tt_transformers` is deprecated.

Consequence: a plugin change that consumes a new capability needs a matching
tt-metal change that declares it. Those two land as a pair. Say so in both pull
request bodies and cross-link them. A plugin pull request that reads a
capability no tt-metal model declares is incomplete.

### Linting, formatting and pre-commit

- Run `pre-commit run` (staged files) or `pre-commit run --all-files`, and
  resolve failures before committing. Record the command and result in
  Validation.
- [`.pre-commit-config.yaml`](.pre-commit-config.yaml) lists the hooks;
  `[tool.ruff.lint]` in `pyproject.toml` holds the rules, aligned to upstream
  vLLM.
- `ruff` is pinned to `0.14.0` in both `.pre-commit-config.yaml` and the `dev`
  extra. Keep the two pins in step.
- Every Python source file carries an SPDX header. Markdown files do not.

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
```

## Submitting Pull Requests

Pull requests are reviewed on a **weekly basis**.

### Pull Request Guidelines

- Fill in the [pull request template](.github/pull_request_template.md) and link
  the corresponding issue.
- Keep the pull request focused on one logical change.
- Follow the [engineering standards](#engineering-standards) and
  [validation instructions](#linting-formatting-and-pre-commit).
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
  `vllm-model-tests`; that workflow is dispatched manually, and its plugin ref
  defaults to `main`. Device-affecting changes need a pasted host, model, and
  mesh result in Validation, or a named tt-metal `vllm-model-tests` run with
  `vllm-tt-plugin-ref` set to the branch.
- [close-stale.yaml](.github/workflows/close-stale.yaml) and
  [remove-stale-branches.yaml](.github/workflows/remove-stale-branches.yaml)
  define inactivity automation: timers, exemptions, and whether deletion is
  enabled.

### Responding to Change Requests

Address feedback with focused commits. If you rewrite commits with
`git rebase -i`, coordinate with collaborators and use `git push --force-with-lease`
when updating the remote branch. Re-run checks affected by the revisions and
update Validation before requesting another review.

### AI-assisted contributions

- A human submitter must understand and defend the change end to end. Pure
  agent-authored pull requests are not acceptable.
- The submitter reviews every changed line and runs the relevant tests.
- State in the pull request body that AI assistance was used, and record the
  test commands and their results.
- Add accurate attribution trailers to commits. Use the actual assistant and
  human signer's identity; do not copy placeholder identities. Example:

```text
Co-authored-by: <assistant used>
Signed-off-by: Your Name <your.email@example.com>
```

Agents also load `AGENTS.md`, which adds agent-only rules to this file.

## Code of Conduct

This project adheres to the
[Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By participating,
you are expected to uphold this code. Please report unacceptable behavior to
ospo@tenstorrent.com.
