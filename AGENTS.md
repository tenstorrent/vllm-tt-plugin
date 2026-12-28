# Agent Instructions for `vllm-tt-plugin`

These instructions apply to all AI-assisted contributions to
`tenstorrent/vllm-tt-plugin`. They add agent-only rules to
[CONTRIBUTING.md](CONTRIBUTING.md), which holds the rules shared by humans and
agents. Read both before changing anything in the repository.
Repository-owned agent instructions, skills, and prompts must follow these
rules too.

## Before making a change

1. Read [CONTRIBUTING.md](CONTRIBUTING.md) and the task-specific references
   below. Follow their links as needed to understand the affected contract.
2. Inspect the implementation, callers, and existing tests. Establish the
   current behavior from code; do not treat nearby code as a design standard.
3. Identify the responsibility being changed, the behavior to preserve or
   correct, and the validation that will demonstrate it. Keep the change small
   enough for a human to follow from its entry point to its result.
4. Update the implementation, docstrings, examples, and affected reference
   documentation together. Report the checks actually run and any gaps.

| Task | Required reference |
|---|---|
| Model registration, construction, KV storage, execution, lifecycle | [Model interface](docs/MODEL_INTERFACE.md) and its relevant linked contracts |
| Capability declarations or consumers | [Model capabilities](docs/MODEL_CAPABILITIES.md), [capability rules](CONTRIBUTING.md#model-interface-and-capabilities), and section 3 below |
| Device grammar bring-up | [Device grammar prompt](.github/prompts/device-grammar.prompt.md) and [contract](docs/DEVICE_GRAMMAR_CONTRACT.md) |
| Scheduling or execution modes | [Scheduling](docs/SCHEDULING.md) |
| Installation or dependency changes | [Dependency ownership](docs/INSTALLATION.md#dependency-ownership), [install script](docs/install-vllm-tt.sh), and [dependency overrides](docs/vllm-overrides.txt) |
| vLLM version bump | [Upgrading vLLM](CONTRIBUTING.md#upgrading-vllm) and the [upgrade assessment prompt](.github/prompts/vllm-upgrade-assessment.prompt.md) |
| Tests or test setup | [Test design](CONTRIBUTING.md#test-design-and-review-evidence), [state and fixture isolation](CONTRIBUTING.md#state-and-fixture-isolation), the [testing guide](tests/README.md), and the applicable `conftest.py` |
| CI workflows or required checks | [Continuous integration](CONTRIBUTING.md#continuous-integration) |
| Issues, commits, and pull requests | [Pull request guidelines](CONTRIBUTING.md#pull-request-guidelines) and section 4 below |

### Recommended skills for Claude and Codex

Installing [`tt-buddy`](https://github.com/tenstorrent/skills/tree/main/plugins/tt-buddy)
is **strongly recommended** for sustained plugin work, but is optional. Follow
the upstream installation instructions for
[Claude Code](https://github.com/tenstorrent/skills#claude-code) or
[Codex](https://github.com/tenstorrent/skills#codex).

When available, use its plugin recipes for setup, serving, tests, and benchmarks;
`learn` for source-based research and reuse of current notes; and `note` for
meaningful findings, decisions, attempts, and results across sessions. These
instructions and the current repository contracts take precedence over skills.

The upstream [host-test recipe](https://github.com/tenstorrent/skills/blob/fb21b80/plugins/tt-buddy/recipes/vllm-tt-plugin/test.md#L9)
references `ci/host-stubs`; use this repository's `tests/host-stubs` path and
the [test commands](tests/README.md#run-tests).

## Before committing

Check each item. The linked section holds the rule.

- [ ] `pre-commit run` passes ([linting](CONTRIBUTING.md#linting-formatting-and-pre-commit)).
- [ ] Relevant host tests pass, and the command is recorded ([test commands](tests/README.md#run-tests)).
- [ ] Bug fixes and new behavior have tests written first ([test design](CONTRIBUTING.md#test-design-and-review-evidence)).
- [ ] New and changed code, including tests, has types and numpydoc docstrings ([docstrings](CONTRIBUTING.md#types-docstrings-and-examples), [test design](CONTRIBUTING.md#test-design-and-review-evidence)).
- [ ] New runtime invariants raise with the offending values, not `assert` ([validation](CONTRIBUTING.md#validation-exceptions-and-diagnostics)).
- [ ] Every hunk serves the stated change; no unrelated edits ([responsibilities](CONTRIBUTING.md#responsibilities-state-and-dependencies)).
- [ ] No new capability, environment variable, or config option without approval ([section 3](#3-model-capabilities-and-plugin-configuration-require-human-authorization)).
- [ ] Test fixtures restore new `TTPlatform` attributes and patches ([fixture isolation](CONTRIBUTING.md#state-and-fixture-isolation)).
- [ ] Affected docstrings and reference docs change with the code ([before making a change](#before-making-a-change)).
- [ ] Only intended files are staged ([section 5](#5-ai-assisted-contributions)), and trailers are accurate ([trailers](CONTRIBUTING.md#ai-assisted-contributions)).

## 1. Hard rules

Violating any of these means the change is wrong, not merely imperfect.

1. **Do not land TT features in vLLM core.** Do not open TT-feature pull
   requests against `vllm-project/vllm` or `tenstorrent/vllm`. Extend this
   plugin: add a hook if one exists, otherwise add a runtime monkeypatch next
   to the `_install_*` functions in `src/vllm_tt_plugin/platform.py`. An
   upstream-general bug may still be fixed in vLLM core; see the TODO on
   `_install_tt_harmony_truncation_patch` for an example.
2. **Never use system `python3` or bare `pip`.** Use the prepared
   environment's interpreter: tt-metal `python_env`, a tt-transformers
   environment, or the host-only `.venv`. Use `uv` when creating a fresh one.
   Invoke tests as `$VIRTUAL_ENV/bin/python -m pytest`, not a `pytest` on
   `PATH`.
3. **Never gate new behaviour on a model type allowlist.** See
   [model interface and capabilities](CONTRIBUTING.md#model-interface-and-capabilities).
4. **Never use `assert` to enforce a new runtime invariant.** See
   [validation and exceptions](CONTRIBUTING.md#validation-exceptions-and-diagnostics).
5. **Run `pre-commit run` before every commit.** Agent shells often have no
   git hooks, even when a human has run `pre-commit install`. Do not skip the
   explicit run. See [linting](CONTRIBUTING.md#linting-formatting-and-pre-commit).
6. **Do not commit review documents, plans, or analysis notes to `docs/`.**
   `docs/` holds runtime and model-contract documentation. Keep working notes
   untracked, or in a personal notes directory outside this repository.

## 2. Environment and installation

- Set up a host-only environment with the
  [host-only setup](tests/README.md#host-only-setup). On a Tenstorrent host,
  follow the [environment setup](docs/INSTALLATION.md#environment-setup).
- Source `docs/install-vllm-tt.sh` from the repository root; never execute it.
  It uses `return` on failure because it runs in the caller's shell.
- Install pytest through the `dev` extra, which pins `pytest>=8,<9`. Do not
  install an unpinned pytest over it.
- Run tests with the [test commands](tests/README.md#run-tests).

## 3. Model capabilities and plugin configuration require human authorization

Model capabilities describe supported model behavior so shared code can choose
compatible execution paths. Environment variables read by the plugin and
options accepted through `--additional-config` also affect plugin behavior.
Each capability, environment variable, and `--additional-config` option adds
interface, branching, testing, and maintenance costs. Keep these interfaces
small and extend them only for demonstrated requirements.

These requirements apply to new model capabilities, environment variables that
the plugin starts reading, and new user-facing JSON keys accepted through
`--additional-config`, including keys nested under `tt`. An environment variable
already used outside the plugin still requires authorization before the plugin
starts reading that environment variable.

1. **Require a specific human request.** An agent must not introduce a model
   capability, start reading another environment variable in the plugin, or
   expose a new `--additional-config` option on its own initiative. A human must
   explicitly request or approve the specific model capability, environment
   variable, or `--additional-config` option before implementation. A general
   request to add a model, support a feature, or fix a failure does not authorize
   a new model capability, environment variable, or `--additional-config` option.

2. **Verify necessity before implementation.** The agent must inspect the
   existing model interface, capability declarations, environment variables read
   by the plugin, `--additional-config` options, and affected callers. The agent
   must explain the required behavior, why existing mechanisms cannot express
   the required behavior, and why a change inside the model or plugin
   implementation is insufficient. Human authorization does not replace this
   check.

3. **Do not hide bugs or missing features.** An agent must not introduce a model
   capability, environment-variable read, or `--additional-config` option to
   bypass a model or plugin bug, exempt a model from required interface behavior,
   suppress a failing test, or present an incomplete implementation as an
   intentional limitation. The agent must fix the model or plugin implementation
   or report the missing implementation directly. A model capability must
   describe a justified support boundary.

4. **Keep the addition minimal.** The agent must use existing mechanisms when
   existing mechanisms satisfy the requirement. The agent must not add
   speculative model capabilities, environment-variable reads, or
   `--additional-config` options for hypothetical future needs. These requirements
   also apply to new capability values and equivalent support checks implemented
   through model-name conditions, attributes, configuration options, or
   environment variables.

5. **Expect additional code-review scrutiny.** Every PR that introduces a
   model capability, starts reading another environment variable in the plugin,
   or exposes a new `--additional-config` option must identify the human request
   or approval and provide the necessity assessment, precise semantics, affected
   models and callers, default behavior, and relevant validation. Reviewers must
   challenge whether the model capability, environment variable, or
   `--additional-config` option belongs in the shared interface and whether the
   added complexity is justified. Missing authorization or an unsupported
   necessity claim blocks acceptance.

## 4. Pull request conventions

- Follow the [pull request guidelines](CONTRIBUTING.md#pull-request-guidelines)
  for the title prefix, template, Validation, branch name, and commit messages.

### Before opening a pull request

Check that the work is not already being done:

```bash
gh discussion list --repo tenstorrent/vllm-tt-plugin --state all --search "<area keywords>"
gh issue view <issue_number> --repo tenstorrent/vllm-tt-plugin --comments
gh pr list --repo tenstorrent/vllm-tt-plugin --state open --search "<area keywords>"
```

If an open pull request already addresses the same thing, do not open another.
Explain a materially different approach to the human submitter so they can
coordinate on the existing pull request. Posting comments requires authorization.

## 5. AI-assisted contributions

Follow the [AI-assisted contribution rules](CONTRIBUTING.md#ai-assisted-contributions).
In addition:

- Edit source as reviewable hunks. Use scripted search-and-replace only for
  simple, repeated edits such as renames.
- Before committing, check `git status` for changes you did not make, and ask
  the human whether to include them. Stage files by path, not with `git add -A`.

### Fail-closed

If the requested work is a duplicate, is trivial busywork, or is a TT-feature
change against `vllm-project/vllm` or `tenstorrent/vllm`, do not proceed.
Return a short statement of what is blocking and why. A new runtime monkeypatch
in this plugin is in bounds; see hard rule 1.

## 6. Editing these instructions

This file is the repository's agent source of truth. It takes precedence over
conflicting repository prompts, skills, review instructions, and
`CONTRIBUTING.md`. Human instructions for the task still apply.

- Keep `CLAUDE.md` as an adapter importing `@AGENTS.md` and
  `@CONTRIBUTING.md`; do not put independent contribution rules there.
- Put rules shared by humans and agents in `CONTRIBUTING.md`, and only
  agent-specific rules here. Agent files (this file, `CLAUDE.md`, prompts,
  review instructions) may link to `CONTRIBUTING.md`; `CONTRIBUTING.md`,
  `tests/README.md`, and `docs/` never link back to agent files.
- Give each rule one canonical home. Link to shared rules from agent adapters,
  prompts, and skills instead of copying them. Keep operator instructions in
  `README.md`, runtime and model contracts in `docs/`, test setup and
  commands in `tests/README.md`, and shared contributor guidance, including CI
  and release procedures, in `CONTRIBUTING.md`. Before removing guidance from
  this file, ensure its destination contains the full procedure and link to it.
- Give each repository-owned prompt or skill a clear purpose and scope,
  required inputs, expected output, action boundaries, and applicable validation.
  Refer to the shared design, docstring, example, and test rules. Task-specific
  procedures may add necessary detail without weakening or duplicating them.
- Check that referenced files, commands, tools, and skills exist. State required
  setup and working directories. Do not make optional skills an undeclared
  prerequisite or invent commands, results, or tool availability.
- When changing a rule, check agent adapters, review instructions, prompts, and
  generated instructions for contradictory copies. Reconcile affected copies
  within the agreed scope; report remaining conflicts explicitly.
- Keep rules concise and tied to demonstrated failure modes. Remove obsolete
  rules and review anecdotes rather than accumulating them. Verify changed
  concrete claims against the current code and check documentation links.
