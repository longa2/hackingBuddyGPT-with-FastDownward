# Planner-driven privilege escalation (`PddlPrivEscLinux`)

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

## Tests

* `tests/test_pddl_planner.py` — the planner wrapper and problem renderer (plan parsing, argv
  ordering, unsolvable detection, state rendering). A real-planner integration test runs only when
  Fast Downward is installed.
* `tests/test_pddl_privesc.py` — the perception detectors and grounding recipes (always), plus the
  full plan/execute/observe/replan loop against a scripted fake target **with the LLM disabled**
  (gated on Fast Downward), proving the planner alone drives the escalation end to end.
