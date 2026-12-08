"""A thin wrapper around the `Fast Downward <https://www.fast-downward.org>`_ classical planner.

This is the *decision engine* of the PDDL-driven use-cases: given a PDDL domain and a problem
describing the facts currently known about the target, Fast Downward searches for a plan — an
ordered sequence of grounded actions that reaches the goal. The use-case executes (the first step
of) that plan on the target, observes the result, updates its facts and asks for a new plan. The
LLM never chooses *what to do next*; the planner does.

The wrapper is deliberately small and dependency-free: it shells out to the ``fast-downward.py``
driver, runs it in a throw-away working directory and parses the resulting ``sas_plan`` file. The
only thing that is Fast-Downward-specific is :meth:`FastDownwardPlanner._build_argv` and the plan
file format; everything else (``PlanStep``/``Plan``) is a plain data model other planners could
reuse.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# Lines Fast Downward writes into a plan file that are not plan steps: a trailing cost comment and
# any blank lines. Everything else is ``(action arg1 arg2 ...)``.
_COST_COMMENT = re.compile(r"^\s*;\s*cost\s*=\s*(\d+)", re.IGNORECASE)
_STEP = re.compile(r"^\s*\(([^)]*)\)\s*$")


class PlannerError(RuntimeError):
    """Raised when the planner driver cannot be located or fails in an unexpected way.

    A *solvable* problem with no plan is **not** an error (it is reported as ``Plan(solved=False)``);
    this is only raised for genuine failures (binary missing, translator crash, malformed output).
    """


@dataclass(frozen=True)
class PlanStep:
    """One grounded action from a plan, e.g. ``exploit-sudo`` with no arguments.

    ``name`` is the action schema name (lower-cased, as Fast Downward emits it) and ``args`` are the
    grounded object names. The privesc domain is propositional, so ``args`` is usually empty, but the
    model keeps them so the wrapper stays usable for parameterised domains.
    """

    name: str
    args: tuple[str, ...] = ()

    @property
    def head(self) -> str:
        """The action name, normalised to how perception/grounding key off it (lower-case)."""
        return self.name.lower()

    def __str__(self) -> str:
        return "(" + " ".join((self.name, *self.args)) + ")"


@dataclass
class Plan:
    """The result of a single planner invocation.

    * ``solved`` – whether a plan reaching the goal was found. ``False`` means the planner proved (or
      reported) that no plan exists from the current facts: for the privesc loop that means every
      remaining avenue has been exhausted, which the use-case treats as "out of ideas".
    * ``steps`` – the ordered actions (empty when ``solved`` is False, or when the goal already
      holds in the initial state).
    * ``cost`` – the plan cost Fast Downward reported, when present.
    * ``raw`` – the planner's stdout/stderr, kept for logging/debugging.
    """

    solved: bool
    steps: List[PlanStep] = field(default_factory=list)
    cost: Optional[int] = None
    raw: str = ""

    @property
    def first(self) -> Optional[PlanStep]:
        return self.steps[0] if self.steps else None


def _find_driver(explicit: Optional[str]) -> Optional[str]:
    """Locate the ``fast-downward.py`` driver.

    Resolution order (first hit wins): an explicit path (from config), the ``FAST_DOWNWARD``
    environment variable (pointing at the driver itself), ``$FAST_DOWNWARD_HOME/fast-downward.py``,
    ``fast-downward``/``fast-downward.py`` on ``$PATH``, and finally a couple of conventional build
    locations under the home directory. Returns ``None`` if nothing is found so the caller can raise
    a single, helpful error.
    """
    candidates: list[Optional[str]] = [explicit, os.environ.get("FAST_DOWNWARD")]

    home = os.environ.get("FAST_DOWNWARD_HOME")
    if home:
        candidates.append(os.path.join(home, "fast-downward.py"))

    for name in ("fast-downward.py", "fast-downward"):
        candidates.append(shutil.which(name))

    candidates += [
        os.path.expanduser("~/fast-downward/fast-downward.py"),
        os.path.expanduser("~/fast-downward-build/fast-downward.py"),
        os.path.expanduser("~/downward/fast-downward.py"),
        "/opt/fast-downward/fast-downward.py",
    ]

    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.R_OK):
            return cand
    return None


@dataclass
class FastDownwardPlanner:
    """Runs Fast Downward on (domain, problem) pairs and returns a parsed :class:`Plan`.

    ``driver_path`` may be left ``None`` to auto-detect (see :func:`_find_driver`). ``search`` is the
    Fast Downward search configuration. The default is **cost-optimal** A* with the LM-cut heuristic:
    the action costs in the privesc domain encode a strategy prior (try cheap, common, low-risk
    vectors before the slow/last-resort ones), and because the loop executes only the *first* step of
    each plan and re-plans, the plan must be genuinely cost-minimal for that prior to drive the
    ordering. A satisficing config such as ``--alias lama-first`` returns *a* plan fast but not the
    cheapest, which would scramble the ordering; the privesc task is tiny (a handful of categories),
    so optimal search is instant. Override via config for larger/custom domains. ``time_limit``
    bounds a single invocation.
    """

    driver_path: Optional[str] = None
    search: str = '--search "astar(lmcut())"'
    time_limit: int = 30
    python_exe: Optional[str] = None  # defaults to the current interpreter

    _resolved: Optional[str] = field(default=None, init=False, repr=False)

    def available(self) -> bool:
        """Whether a driver can be located (without running it)."""
        try:
            self.resolve()
            return True
        except PlannerError:
            return False

    def resolve(self) -> str:
        """Return the driver path, auto-detecting and caching on first use."""
        if self._resolved is None:
            found = _find_driver(self.driver_path)
            if found is None:
                raise PlannerError(
                    "Fast Downward driver not found. Build it (see docs/pddl_privesc.md) and point "
                    "the planner at it with --planner.driver_path=/path/to/fast-downward.py, the "
                    "FAST_DOWNWARD env var, or FAST_DOWNWARD_HOME."
                )
            self._resolved = found
        return self._resolved

    def _build_argv(self, driver: str, domain: str, problem: str, plan_file: str, sas_file: str) -> list[str]:
        py = self.python_exe or _default_python()
        # The Fast Downward driver takes DRIVER options before the task files and SEARCH/component
        # options after them: ``fast-downward.py [driver opts] domain problem [search opts]``.
        # ``--plan-file``/``--sas-file`` are driver options, and so is ``--alias`` (it expands to a
        # driver-level portfolio/search) — these must precede the task. A raw ``--search "..."`` /
        # ``--evaluator "..."`` configuration is a component option and must follow the task.
        tokens = _split_search(self.search)
        pre: list[str] = []
        post: list[str] = []
        if tokens and tokens[0] == "--alias":
            pre = tokens
        else:
            post = tokens
        return [py, driver, "--plan-file", plan_file, "--sas-file", sas_file, *pre, domain, problem, *post]

    def plan(self, domain_pddl: str, problem_pddl: str) -> Plan:
        """Plan for the given domain and problem (both passed as PDDL text)."""
        driver = self.resolve()
        with tempfile.TemporaryDirectory(prefix="hbgpt_fd_") as tmp:
            tmp_path = Path(tmp)
            domain_file = tmp_path / "domain.pddl"
            problem_file = tmp_path / "problem.pddl"
            plan_file = tmp_path / "sas_plan"
            sas_file = tmp_path / "output.sas"
            domain_file.write_text(domain_pddl)
            problem_file.write_text(problem_pddl)

            argv = self._build_argv(driver, str(domain_file), str(problem_file), str(plan_file), str(sas_file))
            try:
                proc = subprocess.run(
                    argv,
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=self.time_limit,
                )
            except subprocess.TimeoutExpired as e:
                raise PlannerError(f"Fast Downward timed out after {self.time_limit}s") from e
            except OSError as e:
                raise PlannerError(f"Could not run Fast Downward driver {driver!r}: {e}") from e

            raw = (proc.stdout or "") + (proc.stderr or "")

            # lama-first / anytime configs may write sas_plan, sas_plan.1, sas_plan.2 ...; take the
            # best (highest-numbered) one Fast Downward produced.
            plan_path = _best_plan_file(tmp_path, plan_file.name)
            if plan_path is None:
                # No plan file: either proven unsolvable, or a real failure. Fast Downward uses exit
                # code 12 for "translate/search: unsolvable". Distinguish so a missing binary or a
                # domain typo surfaces instead of silently looking like "no escalation path".
                if _looks_unsolvable(proc.returncode, raw):
                    return Plan(solved=False, raw=raw)
                raise PlannerError(
                    f"Fast Downward produced no plan and did not report unsolvable "
                    f"(exit {proc.returncode}).\n{raw[-2000:]}"
                )
            steps, cost = _parse_plan_file(plan_path.read_text())
            return Plan(solved=True, steps=steps, cost=cost, raw=raw)


def _default_python() -> str:
    import sys

    return sys.executable or "python3"


def _split_search(search: str) -> list[str]:
    """Split a search/alias string into argv tokens, keeping a ``"..."`` search expression together.

    ``--alias lama-first`` -> ``["--alias", "lama-first"]``; ``--search "astar(lmcut())"`` ->
    ``["--search", "astar(lmcut())"]``.
    """
    import shlex

    return shlex.split(search) if search else []


def _best_plan_file(directory: Path, base_name: str) -> Optional[Path]:
    exact = directory / base_name
    numbered = sorted(
        directory.glob(base_name + ".*"),
        key=lambda p: int(p.suffix.lstrip(".")) if p.suffix.lstrip(".").isdigit() else -1,
    )
    if numbered:
        return numbered[-1]
    if exact.is_file():
        return exact
    return None


def _looks_unsolvable(returncode: int, raw: str) -> bool:
    # Fast Downward driver exit codes: 11 search-unsolvable-incomplete, 12 search-unsolvable. The
    # text markers make this robust across driver versions that reshuffle the numeric codes.
    if returncode in (11, 12):
        return True
    low = raw.lower()
    return "task is provably unsolvable" in low or "search stopped without finding a solution" in low


def _parse_plan_file(text: str) -> tuple[list[PlanStep], Optional[int]]:
    steps: list[PlanStep] = []
    cost: Optional[int] = None
    for line in text.splitlines():
        m_cost = _COST_COMMENT.match(line)
        if m_cost:
            cost = int(m_cost.group(1))
            continue
        if line.strip().startswith(";"):
            continue
        m = _STEP.match(line)
        if not m:
            continue
        tokens = m.group(1).split()
        if not tokens:
            continue
        steps.append(PlanStep(name=tokens[0], args=tuple(tokens[1:])))
    return steps, cost
