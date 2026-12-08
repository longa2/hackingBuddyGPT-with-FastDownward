"""The symbolic world state and PDDL *problem* rendering for the planner-driven use-cases.

:class:`PddlState` is the single source of truth about the target that the planner reasons over. It
holds the set of currently-true propositional facts (e.g. ``enum-sudo``, ``vec-suid``). Each round
the use-case renders it into a PDDL problem with :meth:`PddlState.render_problem`, hands it to Fast
Downward together with a fixed domain, and executes the resulting plan; perception then mutates the
state (adding/removing facts) and the loop repeats.

The state is intentionally restricted to **0-ary predicates** (propositions). The Linux privesc
domain is fully propositional, and keeping facts as plain strings makes perception, logging and the
problem file trivial to read and to unit-test. Nothing here runs the planner or knows about
privilege escalation — it is reusable for any propositional PDDL domain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Set


@dataclass
class PddlState:
    """A mutable set of true propositional facts plus the goal to reach.

    ``facts`` are the propositions currently believed true about the target. ``goal`` is the single
    proposition that marks success (the privesc domain uses ``goal-reached``). ``use_action_costs``
    controls whether a ``(= (total-cost) 0)`` / ``(:metric minimize (total-cost))`` pair is emitted,
    which must match the domain's ``:action-costs`` requirement.
    """

    goal: str
    facts: Set[str] = field(default_factory=set)
    use_action_costs: bool = True

    # -- fact mutation -----------------------------------------------------------------------------
    def add(self, *names: str) -> "PddlState":
        for n in names:
            self.facts.add(_norm(n))
        return self

    def discard(self, *names: str) -> "PddlState":
        for n in names:
            self.facts.discard(_norm(n))
        return self

    def set(self, name: str, value: bool) -> "PddlState":
        """Add the fact when ``value`` is true, remove it otherwise (idempotent)."""
        return self.add(name) if value else self.discard(name)

    def has(self, name: str) -> bool:
        return _norm(name) in self.facts

    def snapshot(self) -> frozenset[str]:
        """An immutable copy of the current facts, handy for logging and change detection."""
        return frozenset(self.facts)

    # -- rendering ---------------------------------------------------------------------------------
    def render_problem(self, domain_name: str, problem_name: str = "privesc-instance") -> str:
        """Render this state as a PDDL problem for ``domain_name``.

        Facts become the ``:init`` section and ``goal`` becomes the ``:goal``. When action costs are
        enabled the cost counter is initialised and a minimise metric is appended so Fast Downward
        prefers cheaper escalation paths.
        """
        init_lines = [f"    ({f})" for f in sorted(self.facts)]
        if self.use_action_costs:
            init_lines.append("    (= (total-cost) 0)")
        init_block = "\n".join(init_lines) if init_lines else "    "

        metric = "\n  (:metric minimize (total-cost))" if self.use_action_costs else ""
        return (
            f"(define (problem {problem_name})\n"
            f"  (:domain {domain_name})\n"
            f"  (:init\n{init_block}\n  )\n"
            f"  (:goal ({self.goal})){metric}\n"
            f")\n"
        )

    @classmethod
    def from_iterable(cls, goal: str, facts: Iterable[str], use_action_costs: bool = True) -> "PddlState":
        return cls(goal=goal, facts={_norm(f) for f in facts}, use_action_costs=use_action_costs)


def _norm(name: str) -> str:
    """Normalise a fact name: strip surrounding parens/whitespace and lower-case.

    Lets callers pass either ``"vec-sudo"`` or ``"(vec-sudo)"`` interchangeably.
    """
    return name.strip().strip("()").strip().lower()
