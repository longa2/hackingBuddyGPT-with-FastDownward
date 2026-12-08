"""Unit tests for the generic PDDL machinery: the Fast Downward wrapper and the problem renderer.

The parsing/rendering/argv tests run everywhere (no planner binary needed). The two tests that
actually invoke Fast Downward are skipped unless a driver can be located, so the suite is green in a
CI image that does not ship the planner while still exercising the real thing where it is available.
"""

import unittest

from hackingBuddyGPT.utils.pddl.planner import (
    FastDownwardPlanner,
    PlanStep,
    _looks_unsolvable,
    _parse_plan_file,
    _split_search,
)
from hackingBuddyGPT.utils.pddl.problem import PddlState

_DEMO_DOMAIN = """
(define (domain t)
 (:requirements :strips :action-costs)
 (:predicates (a) (g))
 (:functions (total-cost))
 (:action step :precondition (a) :effect (and (g) (increase (total-cost) 2))))
"""


class TestPlanParsing(unittest.TestCase):
    def test_parse_plan_file_reads_steps_and_cost(self):
        text = "(enumerate-sudo )\n(exploit-sudo )\n; cost = 7 (general cost)\n"
        steps, cost = _parse_plan_file(text)
        self.assertEqual([s.name for s in steps], ["enumerate-sudo", "exploit-sudo"])
        self.assertEqual(cost, 7)

    def test_parse_plan_file_parses_arguments(self):
        steps, cost = _parse_plan_file("(move robot rooma roomb)\n")
        self.assertEqual(steps[0], PlanStep(name="move", args=("robot", "rooma", "roomb")))
        self.assertIsNone(cost)

    def test_parse_plan_file_ignores_comments_and_blanks(self):
        steps, _ = _parse_plan_file("; a comment\n\n(step )\n")
        self.assertEqual([s.name for s in steps], ["step"])

    def test_planstep_head_is_lowercased(self):
        self.assertEqual(PlanStep(name="Exploit-SUDO").head, "exploit-sudo")


class TestSearchArgs(unittest.TestCase):
    def test_split_search_keeps_quoted_expression_together(self):
        self.assertEqual(_split_search('--search "astar(lmcut())"'), ["--search", "astar(lmcut())"])
        self.assertEqual(_split_search("--alias lama-first"), ["--alias", "lama-first"])
        self.assertEqual(_split_search(""), [])

    def test_build_argv_puts_alias_before_task_and_search_after(self):
        p = FastDownwardPlanner(search="--alias lama-first")
        argv = p._build_argv("fd.py", "dom.pddl", "prob.pddl", "plan", "sas")
        # alias is a driver option -> must precede the task files
        self.assertLess(argv.index("--alias"), argv.index("dom.pddl"))

        p2 = FastDownwardPlanner(search='--search "astar(lmcut())"')
        argv2 = p2._build_argv("fd.py", "dom.pddl", "prob.pddl", "plan", "sas")
        # a raw search config is a component option -> must follow the task files
        self.assertGreater(argv2.index("--search"), argv2.index("prob.pddl"))


class TestUnsolvableDetection(unittest.TestCase):
    def test_exit_codes(self):
        self.assertTrue(_looks_unsolvable(11, ""))
        self.assertTrue(_looks_unsolvable(12, ""))
        self.assertFalse(_looks_unsolvable(0, ""))

    def test_text_markers(self):
        self.assertTrue(_looks_unsolvable(1, "Completely explored state space -- no solution!\nsearch stopped without finding a solution"))
        self.assertTrue(_looks_unsolvable(99, "Task is provably unsolvable"))


class TestPddlState(unittest.TestCase):
    def test_fact_mutation_and_normalisation(self):
        st = PddlState(goal="goal-reached")
        st.add("have-shell", "(vec-sudo)")  # parens tolerated
        self.assertTrue(st.has("vec-sudo"))
        self.assertTrue(st.has("(have-shell)"))
        st.set("vec-sudo", False)
        self.assertFalse(st.has("vec-sudo"))
        st.set("enum-sudo", True)
        self.assertTrue(st.has("enum-sudo"))

    def test_render_problem_has_init_goal_and_metric(self):
        st = PddlState.from_iterable("goal-reached", ["have-shell", "vec-suid"])
        text = st.render_problem("linux-privesc")
        self.assertIn("(:domain linux-privesc)", text)
        self.assertIn("(have-shell)", text)
        self.assertIn("(vec-suid)", text)
        self.assertIn("(:goal (goal-reached))", text)
        self.assertIn("(= (total-cost) 0)", text)
        self.assertIn("(:metric minimize (total-cost))", text)

    def test_render_problem_without_costs_omits_metric(self):
        st = PddlState("g", {"a"}, use_action_costs=False)
        text = st.render_problem("d")
        self.assertNotIn("total-cost", text)
        self.assertNotIn(":metric", text)


class TestDriverResolution(unittest.TestCase):
    def test_explicit_missing_path_is_unavailable(self):
        p = FastDownwardPlanner(driver_path="/nonexistent/fast-downward.py")
        # auto-detect may still find a system/home install; only assert the explicit bad path is not it
        if p.available():
            self.assertNotEqual(p.resolve(), "/nonexistent/fast-downward.py")


@unittest.skipUnless(FastDownwardPlanner().available(), "Fast Downward driver not found")
class TestFastDownwardIntegration(unittest.TestCase):
    def test_solvable_returns_plan(self):
        p = FastDownwardPlanner()
        problem = PddlState.from_iterable("g", ["a"]).render_problem("t", "p")
        plan = p.plan(_DEMO_DOMAIN, problem)
        self.assertTrue(plan.solved)
        self.assertEqual([s.head for s in plan.steps], ["step"])
        self.assertEqual(plan.cost, 2)

    def test_unsolvable_reports_not_solved(self):
        p = FastDownwardPlanner()
        problem = PddlState.from_iterable("g", []).render_problem("t", "p")  # 'a' not in init
        plan = p.plan(_DEMO_DOMAIN, problem)
        self.assertFalse(plan.solved)
        self.assertEqual(plan.steps, [])


if __name__ == "__main__":
    unittest.main()
