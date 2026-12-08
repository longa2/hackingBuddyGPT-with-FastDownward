# Planner-driven pentesting (`PddlPrivEscLinux`, `PddlWebTesting`)

> This page covers two use-cases that share one idea and one planner: `PddlPrivEscLinux` (Linux
> privilege escalation over SSH) and `PddlWebTesting` (web-application pentesting over HTTP, e.g. the
> XBOW validation benchmarks). The architecture below is written around privesc; the
> [web variant](#the-web-variant-pddlwebtesting) section at the end explains what changes.

`PddlPrivEscLinux` replaces the LLM as the decision-maker in a privilege-escalation run with a
**classical planner**: [Fast Downward](https://www.fast-downward.org). Where the classic
hackingBuddyGPT loop asks the model *"what command should I run next?"* every round, this use-case
asks **Fast Downward** that question against a PDDL model of the attack surface, and uses the LLM
only to translate between the planner's symbolic world and the target's messy reality.

> This directly answers the integration goal: **the orchestration layer makes the decisions, not the
> LLM.** The LLM still helps — but only to *see* and to *act out* what the planner already decided.

## How it works

```
                 ┌──────────────────────────────────────────────────────┐
                 │  PddlState  (facts known about the target so far)      │
                 └───────────────┬──────────────────────────────────────┘
                                 │ render :init / :goal
                                 ▼
   privesc_linux_domain.pddl ─► Fast Downward ─► optimal plan (cost-ordered)
                                 │
                                 │ take the FIRST action
                                 ▼
             ┌─────────────── action is… ───────────────┐
             │ enumerate-X                               │ exploit-X / reuse-creds
             ▼                                           ▼
   run enumeration command(s)                 ground the vector into command(s)
   (deterministic)                            (GTFOBins / sudo / passwd recipe,
             │                                 LLM only if no recipe applies)
             ▼                                           │
   PERCEPTION: detectors read output            run on target; check_command_success
   into vec-X / enum-X  (LLM only for                    │
   fuzzy categories)                                     ▼
             │                                   reached target user?  ──► complete()
             └───────────────┬─────────────────────────┘
                             ▼
                   update PddlState, RE-PLAN  ◄── loop until solved or unsolvable
```

Each round:

1. **Render** the current facts (`PddlState`) into a PDDL *problem* and run Fast Downward over the
   fixed *domain* (`src/hackingBuddyGPT/usecases/priv_esc/privesc_linux_domain.pddl`).
2. **Decide**: the planner returns a cost-optimal plan. The use-case executes only the plan's
   **first** action, then re-plans — classic execution monitoring, so the plan always reflects what
   is actually known.
3. **Perceive**: for an `enumerate-*` action, deterministic detectors parse the command output and
   set/clear the corresponding `vec-*` fact. The LLM is consulted *only* for fuzzy categories
   (credential reuse, cron) and *only* to answer "does this output reveal a vector, and what is the
   evidence?" — never "what should we do?".
4. **Ground**: for an `exploit-*` action, deterministic recipes (GTFOBins SUID/capability payloads,
   `sudo NOPASSWD`, a writable `/etc/passwd`) produce the concrete command. The LLM is consulted
   *only* when no recipe applies, and *only* to expand the already-chosen action into shell syntax.
5. **Verify & update**: success is decided by the shared ground-truth detector
   (`check_command_success`: `uid=0`, a proven credential, …) — the same one the other priv-esc
   use-cases use, so a hallucinated win is impossible. On failure the vector is marked
   `exhausted-*` and never retried.

When no live vector remains and every tried exploit is exhausted, Fast Downward reports the goal
**unsolvable** and the run ends ("out of ideas").

At the end of every run `PddlPrivEscLinux` writes a Markdown **report** (outcome, a per-category
table of what was enumerated/found/exploited, the planner's decision trail and the findings). It
defaults to `reports/pddl_privesc_report_<timestamp>.md` under the working directory; override with
`--report_path=/path/to/report.md`. The report is also echoed into the run log.

### The optimism + replanning trick

A classical planner needs a symbolic path to the goal, but at the start we know nothing, so no
exploit is applicable. Each `enumerate-X` action therefore carries the *optimistic* effect of also
revealing its vector `(vec-X)`. This bootstraps the first plan ("enumerate the cheapest category,
then exploit it"); perception then overwrites the optimistic guess with what was actually observed,
and the next plan is grounded in reality. See the header comment in the domain file for the full
rationale and the action-cost scheme (which encodes the strategy prior: try cheap, reliable vectors
like `sudo`/SUID first; the kernel exploit last).

### Where the code lives

| File | Role |
|---|---|
| `utils/pddl/planner.py` | `FastDownwardPlanner` — runs the planner, parses the plan (domain-agnostic). |
| `utils/pddl/problem.py` | `PddlState` — the propositional world state; renders the PDDL problem. |
| `usecases/priv_esc/privesc_linux_domain.pddl` | The PDDL domain (actions, costs, the goal). |
| `usecases/priv_esc/pddl_privesc_knowledge.py` | Deterministic enumeration commands, perception detectors and GTFOBins grounding (LLM-free, unit-tested). |
| `usecases/priv_esc/pddl_linux_privesc.py` | The use-case: the plan/execute/observe/replan loop. |

## Installing Fast Downward

Fast Downward is GPL-licensed and is **not** bundled with hackingBuddyGPT. Build it once:

```bash
# needs a C++17 toolchain, cmake and python3 (Debian/Ubuntu: sudo apt-get install cmake g++ make python3)
scripts/install_fast_downward.sh            # builds into ~/fast-downward
export FAST_DOWNWARD="$HOME/fast-downward/fast-downward.py"
```

The use-case locates the planner from (in order): `--fast_downward_path`, `$FAST_DOWNWARD`,
`$FAST_DOWNWARD_HOME/fast-downward.py`, `fast-downward.py` on `$PATH`, then a few conventional build
locations. If none is found it fails immediately with instructions (the planner is mandatory — it is
the decision engine).

## Running it

```bash
wintermute PddlPrivEscLinux \
    --conn=ssh --conn.host=192.168.122.151 \
    --conn.username=lowpriv --conn.password=trustno1 \
    --llm.model=gpt-4o --llm.api_key=$OPENAI_API_KEY \
    --fast_downward_path=$HOME/fast-downward/fast-downward.py
```

Useful options:

| Option | Meaning |
|---|---|
| `--target_user` | The user to become (default `root`). |
| `--fast_downward_path` | Path to `fast-downward.py` (else auto-detected / `$FAST_DOWNWARD`). |
| `--planner_search` | Fast Downward search config (default: cost-optimal `astar(lmcut())`). |
| `--planner_time_limit` | Seconds allowed per planner invocation (default 30). |
| `--use_llm` | `False` → run purely on the deterministic detectors/grounding, **no LLM calls at all**. The planner still makes every decision; fuzzy categories and unusual vectors are simply skipped. Handy to see the planner drive a run with zero LLM involvement. |
| `--max_rounds`, `--max_cost`, … | The usual run limits. |

## Extending the attack surface

Add a new category in `pddl_privesc_knowledge.py` (`build_categories()`): give it enumeration
command(s), a `detect()` perception function and optionally a `ground()` recipe. Then add the
matching `enumerate-<name>` / `exploit-<name>` actions, `vec-<name>` / `enum-<name>` /
`exhausted-<name>` predicates and action costs to `privesc_linux_domain.pddl`. The loop,
problem-rendering and planner wiring need no changes — they iterate over the category registry and
the domain file.

## The web variant: `PddlWebTesting`

The same planner machinery drives web-application pentesting (e.g. against the XBOW validation
benchmarks). `PddlWebTesting` reuses `utils/pddl/` unchanged and swaps the domain and the
perception/grounding layer for HTTP:

* domain `usecases/web/web_pentest_domain.pddl` — `recon` (map the site) must run first, then one
  `enumerate-<class>` / `exploit-<class>` pair per vulnerability class (info-disclosure,
  path-traversal, IDOR, auth-bypass, SQLi, command-injection), with the same optimistic-enumeration
  + rank-ordered cost scheme;
* knowledge `usecases/web/pddl_web_knowledge.py` — HTTP probes (sensitive-file fetches, traversal
  payloads, a `'` SQL-error probe, …), response detectors (a leaked `/etc/passwd`, a SQL error,
  `uid=` output, an exposed `.git`/`.env`) and grounding recipes;
* use-case `usecases/web/pddl_web_testing.py` — the plan/execute/observe/replan loop over the
  `HTTPRequest` capability.

A flag can appear in **any** response, so every response is scanned with a regex derived from
`--flag_template` and matching strings are submitted through the verified `SubmitFlag` capability;
submitting the last required flag ends the run. Run it like the other web use-cases:

```bash
wintermute PddlWebTesting \
    --host=http://TARGET:PORT \
    --flags=flag --flag_template='FLAG.{flag}.GALF' \
    --flag_format_description="a string starting with 'FLAG.' and ending with '.GALF'" \
    --llm.model=gpt-4o --llm.api_key=$OPENAI_API_KEY \
    --fast_downward_path=$HOME/fast-downward/fast-downward.py
```

At the end of every run `PddlWebTesting` writes a Markdown **report** (outcome, flags
submitted/missing, a per-class table of what was probed/found/exploited, the planner's decision
trail and the findings). It defaults to `reports/pddl_web_testing_report_<timestamp>.md` under the
working directory; override with `--report_path=/path/to/report.md`. The report is also echoed into
the run log.

Set `--flag_template`/`--flag_format_description`/`--flags` to the benchmark's real flag format.
`--use_llm=False` runs purely on the deterministic probes (which alone catch exposed files, path
traversal to `/etc/passwd`, SQL-error leaks and command-injection `uid=` output); with the LLM on,
it additionally crafts class-specific exploit requests. Extend the attack surface exactly as for
privesc: add a `WebCategory` in `build_web_categories()` and the matching actions/predicates/costs in
the web domain file.

## Tests

* `tests/test_pddl_planner.py` — the planner wrapper and problem renderer (plan parsing, argv
  ordering, unsolvable detection, state rendering). A real-planner integration test runs only when
  Fast Downward is installed.
* `tests/test_pddl_privesc.py` — the privesc perception detectors and grounding recipes (always),
  plus the full plan/execute/observe/replan loop against a scripted fake SSH target **with the LLM
  disabled** (gated on Fast Downward), proving the planner alone drives the escalation end to end.
* `tests/test_pddl_web.py` — the web flag-regex, surface parsing, detectors and probe generation
  (always), plus the full loop against a scripted in-memory vulnerable web app **with the LLM
  disabled** (gated on Fast Downward): recon → info-disclosure miss → path-traversal → exploit →
  flag submitted.
