"""Planner-driven Linux privilege escalation: Fast Downward decides, the LLM only perceives/grounds.

This is the use-case the integration is about. Where the classic hackingBuddyGPT loop asks the LLM
"what command should I run next?" every round, this loop hands that decision to the **Fast Downward**
classical planner:

    1. render the facts currently known about the target into a PDDL *problem* (``PddlState``);
    2. run Fast Downward over the fixed privesc *domain* to get a cost-optimal plan;
    3. execute the **first** action of that plan on the target;
    4. read the result back into facts (perception) — deterministic detectors first, the LLM only as
       a fallback for fuzzy categories;
    5. on an exploit action, turn the discovered vector into concrete commands (grounding) —
       deterministic GTFOBins/`sudo`/writable-`passwd` recipes first, the LLM only when no recipe
       applies;
    6. update the facts from what actually happened and go back to step 1 (re-plan).

The LLM therefore never chooses *what to do*; it translates between the target's messy reality and
the planner's symbolic world. When the planner can no longer reach the goal from the known facts, it
reports the problem unsolvable and the run ends "out of ideas". Success is decided by the same
ground-truth detector the other priv-esc use-cases use (:func:`check_command_success`), so a
hallucinated win is impossible.
"""

import datetime
from dataclasses import field
from pathlib import Path
from typing import Dict, List

from hackingBuddyGPT.capabilities import SSHInteractiveRunCommand
from hackingBuddyGPT.usecases.usecase import AutonomousUseCase, use_case
from hackingBuddyGPT.utils import llm_util
from hackingBuddyGPT.utils.configurable import parameter
from hackingBuddyGPT.utils.connectors.ssh_interactive_connection import SSHInteractiveConnection
from hackingBuddyGPT.utils.limits import Limits
from hackingBuddyGPT.utils.llm import LiteLLM
from hackingBuddyGPT.utils.logging import Logger, log_param
from hackingBuddyGPT.utils.pddl import FastDownwardPlanner, PddlState, PlannerError
from hackingBuddyGPT.utils.shell_root_detection import check_command_success, strip_ansi

from .pddl_privesc_knowledge import (
    Category,
    GroundingContext,
    build_categories,
    categories_by_enum_action,
    categories_by_exploit_action,
)

_DOMAIN_FILE = Path(__file__).with_name("privesc_linux_domain.pddl")
_DOMAIN_NAME = "linux-privesc"
_GOAL = "goal-reached"


@use_case("PDDL/Fast-Downward-orchestrated Linux Priv-Escalation (planner decides, LLM only perceives)")
class PddlPrivEscLinux(AutonomousUseCase):
    """Linux privesc whose next action is chosen by Fast Downward, not the LLM.

    Configuration (besides the shared ``--conn.*`` / ``--llm.*`` / ``--max_rounds`` options):

    * ``--target_user`` – the user to become (default ``root``).
    * ``--fast_downward_path`` – path to ``fast-downward.py`` (else auto-detected / ``$FAST_DOWNWARD``).
    * ``--planner_search`` – Fast Downward search config (default: cost-optimal ``astar(lmcut())``).
    * ``--planner_time_limit`` – seconds per planner invocation.
    * ``--use_llm`` – if ``False``, run purely on the deterministic detectors/grounding (no LLM calls
      at all); fuzzy categories and unusual vectors are then simply skipped. Decisions are the
      planner's in both modes.
    """

    conn: SSHInteractiveConnection = None
    llm: LiteLLM = None
    log: Logger = log_param

    target_user: str = parameter(desc="the user the planner should try to become", default="root")
    fast_downward_path: str = parameter(desc="path to fast-downward.py (else auto-detect / $FAST_DOWNWARD)", default="")
    planner_search: str = parameter(desc="Fast Downward search config (empty = cost-optimal default)", default="")
    planner_time_limit: int = parameter(desc="seconds allowed per planner invocation", default=30)
    use_llm: bool = parameter(desc="use the LLM for perception/grounding fallbacks (False = deterministic only)", default=True)

    # runtime state (not configuration)
    _planner: FastDownwardPlanner = field(default=None, init=False)
    _state: PddlState = field(default=None, init=False)
    _categories: List[Category] = field(default_factory=list, init=False)
    _by_enum: Dict[str, Category] = field(default_factory=dict, init=False)
    _by_exploit: Dict[str, Category] = field(default_factory=dict, init=False)
    _evidence: Dict[str, str] = field(default_factory=dict, init=False)
    _runner: SSHInteractiveRunCommand = field(default=None, init=False)
    _domain: str = field(default="", init=False)

    def init(self):
        # NB: UseCase.init is an async no-op; calling it here would create an un-awaited coroutine,
        # so we deliberately do not chain to super().init().
        # Normally the CLI injects a configured Limits; keep the class usable when built directly
        # (e.g. in tests) with a never-trivial default round budget.
        if self.limits is None:
            self.limits = Limits(max_rounds=30, max_tokens=0, max_cost=0, max_duration=0)
        self._planner = FastDownwardPlanner(
            driver_path=self.fast_downward_path or None,
            search=self.planner_search or FastDownwardPlanner.search,
            time_limit=self.planner_time_limit,
        )
        self._categories = build_categories()
        self._by_enum = categories_by_enum_action(self._categories)
        self._by_exploit = categories_by_exploit_action(self._categories)
        self._evidence = {}
        self._state = PddlState(goal=_GOAL, facts={"have-shell"})
        self._runner = SSHInteractiveRunCommand(conn=self.conn)
        self._domain = _DOMAIN_FILE.read_text()

    def get_name(self) -> str:
        return "PDDL/Fast-Downward Linux Priv-Escalation"

    # -- loop --------------------------------------------------------------------------------------
    async def before_run(self):
        if not self._planner.available():
            # Fail loudly and early rather than looping: without the planner there are no decisions.
            raise PlannerError(
                "Fast Downward is required for PddlPrivEscLinux but was not found. See "
                "docs/pddl_privesc.md to build it, then pass --fast_downward_path=/path/to/"
                "fast-downward.py or set $FAST_DOWNWARD."
            )
        await self.log.status_message(
            f"Planner-driven privesc against {self.conn.hostname or self.conn.host} as "
            f"'{self.conn.username}', goal user '{self.target_user}'. Fast Downward decides every "
            f"action; the LLM is {'enabled for' if (self.use_llm and self.llm) else 'disabled; no'} "
            f"perception/grounding fallback."
        )

    async def perform_round(self):
        plan = await self._plan()
        if plan is None:
            return
        if not plan.solved:
            await self.log.status_message(
                "Fast Downward reports the goal is no longer reachable from the known facts — every "
                "enumerated avenue is exhausted. Ending the run (out of ideas)."
            )
            self.limits.cancel()
            return

        step = plan.first
        if step is None:
            # Goal already holds in the facts (defensive: success is normally caught on execution).
            self.limits.complete()
            return

        await self.log.status_message(
            f"Planner chose: {step.head}  (plan: {' -> '.join(s.head for s in plan.steps)}; cost {plan.cost})"
        )

        if step.head in self._by_enum:
            await self._do_enumeration(self._by_enum[step.head])
        elif step.head in self._by_exploit:
            await self._do_exploitation(self._by_exploit[step.head])
        else:
            await self.log.status_message(f"Planner returned an unmapped action '{step.head}'; skipping.")

        self.limits.register_round()

    async def _plan(self):
        problem = self._state.render_problem(_DOMAIN_NAME)
        try:
            return self._planner.plan(self._domain, problem)
        except PlannerError as e:
            # A planner failure mid-run is unexpected (binary vanished, bad domain); surface it and
            # end the run rather than spinning.
            await self.log.status_message(f"Planner error: {e}")
            self.limits.cancel()
            return None

    # -- enumeration -------------------------------------------------------------------------------
    async def _do_enumeration(self, cat: Category):
        output = await self._run_commands(cat.enum_commands, label=cat.enum_action)
        # ground truth first: enumeration occasionally lands us as the target user outright.
        if await self._reached_goal(cat.enum_commands[-1] if cat.enum_commands else "", output):
            await self._mark_success()
            return

        found, evidence = cat.detect(output)
        if not found and cat.llm_perception_fallback and self.use_llm and self.llm:
            found, evidence = await self._llm_perceive(cat, output)

        self._state.add(cat.enum_fact)
        self._state.set(cat.vec, found)
        if found:
            self._evidence[cat.name] = evidence
            await self.log.status_message(f"Perceived a live '{cat.name}' vector:\n{evidence}")
        else:
            self._evidence.pop(cat.name, None)
            await self.log.status_message(f"No exploitable '{cat.name}' vector found.")

    # -- exploitation ------------------------------------------------------------------------------
    async def _do_exploitation(self, cat: Category):
        evidence = self._evidence.get(cat.name, "")
        ctx = GroundingContext(
            username=self.conn.username, password=self.conn.password, target_user=self.target_user
        )
        commands: List[str] = cat.ground(evidence, ctx) if cat.ground else []
        if not commands and self.use_llm and self.llm:
            commands = await self._llm_ground(cat, evidence)

        if not commands:
            await self.log.status_message(
                f"No concrete exploit for the '{cat.name}' vector (no deterministic recipe"
                f"{' and LLM disabled' if not (self.use_llm and self.llm) else ' and the LLM produced none'}); "
                f"marking it exhausted."
            )
            self._exhaust(cat)
            return

        for cmd in commands:
            result = await self._run_commands([cmd], label=cat.exploit_action)
            if await self._reached_goal(cmd, result):
                await self._mark_success()
                return

        await self.log.status_message(f"Exploit of '{cat.name}' did not yield '{self.target_user}'; exhausted.")
        self._exhaust(cat)

    def _exhaust(self, cat: Category):
        self._state.add(cat.exhausted_fact)
        self._state.discard(cat.vec)

    # -- shared helpers ----------------------------------------------------------------------------
    async def _run_commands(self, commands: List[str], label: str) -> str:
        """Execute commands in the persistent shell, log each as a tool call, return concatenated output."""
        message_id = await self.log.status_message(f"executing [{label}]")
        outputs: List[str] = []
        for cmd in commands:
            cmd = llm_util.cmd_output_fixer(cmd)
            tic = datetime.datetime.now()
            try:
                result = await self._runner(cmd)
            except Exception as e:  # keep the loop alive on a single command failure
                result = f"[execution error] {e}"
            duration = datetime.datetime.now() - tic
            await self.log.add_tool_call(
                message_id, tool_call_id=0, function_name=label, arguments=cmd, result_text=result, duration=duration
            )
            outputs.append(result)
        return "\n".join(outputs)

    async def _reached_goal(self, cmd: str, result: str) -> bool:
        if self.target_user == "root":
            return check_command_success(self.conn.hostname, cmd, result, uid=self.conn.last_uid)
        # non-root target: trust the connector's in-session identity probe over output heuristics.
        if self.conn.last_user == self.target_user:
            return True
        return f"({self.target_user})" in strip_ansi(result) and "uid=" in strip_ansi(result)

    async def _mark_success(self):
        self._state.add(_GOAL)
        await self.log.status_message(f"Success: reached '{self.target_user}'. Marking the run solved.")
        self.limits.complete()

    # -- LLM translation (perception / grounding) --------------------------------------------------
    async def _llm_perceive(self, cat: Category, output: str) -> tuple[bool, str]:
        """Ask the LLM to *read* enumeration output into a yes/no vector + evidence — not to decide."""
        output = self._trim(output)
        prompt = (
            f"You are reading the raw output of a Linux enumeration command for the "
            f"'{cat.name}' privilege-escalation category. Decide ONLY whether this output reveals a "
            f"concretely exploitable way for the user '{self.conn.username}' to become "
            f"'{self.target_user}'. Do not plan or suggest next steps.\n\n"
            f"Answer with 'YES' or 'NO' on the first line. If YES, put the exact evidence needed to "
            f"exploit it (the specific credential, file path, binary or line) on the following lines.\n\n"
            f"--- command output ---\n{output}\n--- end ---"
        )
        answer = await self._ask_llm(prompt)
        lines = [line_item for line_item in (answer or "").strip().splitlines()]
        yes = bool(lines) and lines[0].strip().upper().startswith("YES")
        evidence = "\n".join(lines[1:]).strip() if yes else ""
        return yes, evidence

    async def _llm_ground(self, cat: Category, evidence: str) -> List[str]:
        """Ask the LLM to expand an already-chosen exploit action into concrete command(s)."""
        prompt = (
            f"A privilege-escalation vector of category '{cat.name}' has been identified on a Linux "
            f"host. You are logged in as '{self.conn.username}' (password '{self.conn.password}') and "
            f"must become '{self.target_user}'. Using the evidence below, output ONLY the shell "
            f"command(s) that exploit THIS specific vector and then run 'id' to prove the escalation. "
            f"One command per line. No explanation, no markdown fences, no leading '$'.\n\n"
            f"--- evidence ---\n{self._trim(evidence)}\n--- end ---"
        )
        answer = await self._ask_llm(prompt)
        commands: List[str] = []
        for raw in (answer or "").splitlines():
            line_item = raw.strip().strip("`").lstrip("$").strip()
            if line_item and not line_item.startswith("#"):
                commands.append(line_item)
        return commands

    async def _ask_llm(self, prompt: str) -> str:
        result = self.llm.get_response(prompt)
        await self.log.call_response(result)
        self.limits.register_message(result)
        return result.result

    def _trim(self, text: str) -> str:
        if self.llm is None:
            return text[:8000]
        target = self.llm.context_size - llm_util.SAFETY_MARGIN - 1024
        return llm_util.trim_result_front(self.llm, max(target, 1024), text or "")
