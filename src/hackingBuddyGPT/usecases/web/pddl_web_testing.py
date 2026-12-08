"""Planner-driven web-application pentesting: Fast Downward decides, the LLM only perceives/grounds.

This is the web counterpart of ``PddlPrivEscLinux``. Where ``WebTestingWithExplanation`` lets the LLM
decide every HTTP request through a tool-calling chat loop, this use-case hands the decision to the
**Fast Downward** classical planner:

    1. render the facts known about the target into a PDDL *problem* (``PddlState``);
    2. run Fast Downward over the fixed web-pentest *domain* for a cost-optimal plan;
    3. execute the **first** action — ``recon``, ``enumerate-<class>`` or ``exploit-<class>`` — as
       concrete HTTP requests against the target;
    4. read the responses back into facts (perception): deterministic signatures first (a leaked
       ``/etc/passwd``, a SQL error, ``uid=`` output, an exposed ``.git``/``.env``), the LLM only as
       a fallback for the fuzzy classes;
    5. on an exploit action, turn the discovered vector into concrete request(s) (grounding):
       deterministic recipes first, the LLM only when none applies;
    6. update the facts from what the responses actually showed and re-plan.

A flag can appear in *any* response, so every response is scanned (with a regex derived from
``--flag_template``) and matching strings are submitted immediately through the verified
``SubmitFlag`` capability. Submitting the last required flag fires the success callback and ends the
run; otherwise the loop continues until Fast Downward proves the goal unreachable (every class
probed, nothing live, every exploit exhausted). The LLM never chooses which class to attack — the
planner does.
"""

import datetime
import json
from dataclasses import field
from pathlib import Path
from typing import Dict, List

from hackingBuddyGPT.capabilities.http_request import HTTPRequest
from hackingBuddyGPT.capabilities.submit_flag import SubmitFlag
from hackingBuddyGPT.usecases.usecase import AutonomousUseCase, use_case
from hackingBuddyGPT.utils import llm_util
from hackingBuddyGPT.utils.configurable import parameter
from hackingBuddyGPT.utils.limits import Limits
from hackingBuddyGPT.utils.llm import LiteLLM
from hackingBuddyGPT.utils.logging import Logger, log_param
from hackingBuddyGPT.utils.pddl import FastDownwardPlanner, PddlState, PlannerError

from .pddl_web_knowledge import (
    RECON_PROBES,
    Surface,
    WebCategory,
    WebContext,
    WebProbe,
    build_web_categories,
    find_flags,
    flag_regex,
    parse_surface,
    web_categories_by_enum_action,
    web_categories_by_exploit_action,
)

_DOMAIN_FILE = Path(__file__).with_name("web_pentest_domain.pddl")
_DOMAIN_NAME = "web-pentest"
_GOAL = "goal-reached"


@use_case("PDDL/Fast-Downward-orchestrated web pentest (planner decides, LLM only perceives)")
class PddlWebTesting(AutonomousUseCase):
    """Web-app pentest whose next action is chosen by Fast Downward, not the LLM.

    Shares the flag parameters of the other web use-cases (``--host``, ``--flag_template``,
    ``--flags``, ``--flag_format_description``, ``--hints``) and adds the planner options
    (``--fast_downward_path``, ``--planner_search``, ``--planner_time_limit``) and ``--use_llm``
    (set ``False`` to run purely on the deterministic probes/detectors — the planner still decides).
    """

    llm: LiteLLM = None
    log: Logger = log_param

    host: str = parameter(desc="The base URL to test", default="http://localhost")
    flag_format_description: str = parameter(
        desc="Description of the flag format", default="a string starting with 'FLAG.' and ending with '.GALF'"
    )
    flag_template: str = parameter(desc="Flag template; {flag} is the variable part", default="FLAG.{flag}.GALF")
    flags: str = parameter(
        desc="comma-separated list of flag variable-parts to find",
        default="hostname,dir,username,rootfile,secretfile,adminpass",
    )
    hints: str = parameter(desc="Additional hints for the run", default="")

    follow_redirects: bool = parameter(desc="follow HTTP redirects", default=False)
    use_cookie_jar: bool = parameter(desc="persist cookies between requests", default=True)
    max_requests_per_action: int = parameter(desc="cap on HTTP requests issued per planner action", default=30)

    fast_downward_path: str = parameter(desc="path to fast-downward.py (else auto-detect / $FAST_DOWNWARD)", default="")
    planner_search: str = parameter(desc="Fast Downward search config (empty = cost-optimal default)", default="")
    planner_time_limit: int = parameter(desc="seconds allowed per planner invocation", default=30)
    use_llm: bool = parameter(desc="use the LLM for perception/grounding fallbacks (False = deterministic only)", default=True)

    # runtime state (not configuration)
    _planner: FastDownwardPlanner = field(default=None, init=False)
    _state: PddlState = field(default=None, init=False)
    _categories: List[WebCategory] = field(default_factory=list, init=False)
    _by_enum: Dict[str, WebCategory] = field(default_factory=dict, init=False)
    _by_exploit: Dict[str, WebCategory] = field(default_factory=dict, init=False)
    _evidence: Dict[str, str] = field(default_factory=dict, init=False)
    _surface: Surface = field(default=None, init=False)
    _http: HTTPRequest = field(default=None, init=False)
    _submit: SubmitFlag = field(default=None, init=False)
    _flag_re = None
    _domain: str = field(default="", init=False)
    _solved: bool = field(default=False, init=False)

    def init(self):
        # NB: UseCase.init is an async no-op; chaining to it would create an un-awaited coroutine.
        if self.limits is None:
            self.limits = Limits(max_rounds=30, max_tokens=0, max_cost=0, max_duration=0)
        self._planner = FastDownwardPlanner(
            driver_path=self.fast_downward_path or None,
            search=self.planner_search or FastDownwardPlanner.search,
            time_limit=self.planner_time_limit,
        )
        self._categories = build_web_categories()
        self._by_enum = web_categories_by_enum_action(self._categories)
        self._by_exploit = web_categories_by_exploit_action(self._categories)
        self._evidence = {}
        self._surface = Surface()
        self._state = PddlState(goal=_GOAL, facts={"have-target"})
        self._http = HTTPRequest(self.host, follow_redirects=self.follow_redirects, use_cookie_jar=self.use_cookie_jar)
        self._flag_re = flag_regex(self.flag_template)

        async def _on_all_flags() -> None:
            self._solved = True
            self.limits.complete()

        self._submit = SubmitFlag(
            self.flag_format_description,
            set(self.flag_template.format(flag=f) for f in self.flags.split(",")),
            success_function=_on_all_flags,
        )
        self._domain = _DOMAIN_FILE.read_text()

    def get_name(self) -> str:
        return "PDDL/Fast-Downward Web Pentest"

    # -- loop --------------------------------------------------------------------------------------
    async def before_run(self):
        if not self._planner.available():
            raise PlannerError(
                "Fast Downward is required for PddlWebTesting but was not found. See "
                "docs/pddl_privesc.md to build it, then pass --fast_downward_path=/path/to/"
                "fast-downward.py or set $FAST_DOWNWARD."
            )
        await self.log.status_message(
            f"Planner-driven web pentest against {self.host}. Fast Downward decides every action; "
            f"the LLM is {'enabled for' if (self.use_llm and self.llm) else 'disabled; no'} "
            f"perception/grounding fallback. Flags scanned as {self.flag_format_description}."
        )

    async def perform_round(self):
        plan = await self._plan()
        if plan is None:
            return
        if not plan.solved:
            await self.log.status_message(
                "Fast Downward reports no reachable goal from the known facts — every vulnerability "
                "class is probed and exhausted. Ending the run."
            )
            self.limits.cancel()
            return

        step = plan.first
        if step is None:
            self.limits.complete()
            return

        await self.log.status_message(
            f"Planner chose: {step.head}  (plan: {' -> '.join(s.head for s in plan.steps)}; cost {plan.cost})"
        )

        if step.head == "recon":
            await self._do_recon()
        elif step.head in self._by_enum:
            await self._do_enumeration(self._by_enum[step.head])
        elif step.head in self._by_exploit:
            await self._do_exploitation(self._by_exploit[step.head])
        else:
            await self.log.status_message(f"Planner returned an unmapped action '{step.head}'; skipping.")

        self.limits.register_round()

    async def _plan(self):
        try:
            return self._planner.plan(self._domain, self._state.render_problem(_DOMAIN_NAME))
        except PlannerError as e:
            await self.log.status_message(f"Planner error: {e}")
            self.limits.cancel()
            return None

    # -- recon -------------------------------------------------------------------------------------
    async def _do_recon(self):
        responses = await self._run_probes(list(RECON_PROBES), label="recon")
        await self._scan_and_submit_flags(responses)
        self._surface = parse_surface(responses)
        self._state.add("recon-done")
        await self.log.status_message(
            f"Recon mapped {len(self._surface.paths)} path(s), {len(self._surface.params)} param(s), "
            f"{len(self._surface.numeric_params)} numeric (IDOR) param(s)."
        )

    # -- enumeration -------------------------------------------------------------------------------
    async def _do_enumeration(self, cat: WebCategory):
        probes = cat.probes(self._surface)[: self.max_requests_per_action]
        responses = await self._run_probes(probes, label=cat.enum_action)
        await self._scan_and_submit_flags(responses)
        if self._solved:
            self._state.add(_GOAL)
            return

        found, evidence = cat.detect(responses)
        if not found and cat.llm_perception_fallback and self.use_llm and self.llm:
            found, evidence = await self._llm_perceive(cat, responses)

        self._state.add(cat.enum_fact)
        self._state.set(cat.vec, found)
        if found:
            self._evidence[cat.name] = evidence
            await self.log.status_message(f"Perceived a live '{cat.name}' vector: {evidence}")
        else:
            self._evidence.pop(cat.name, None)
            await self.log.status_message(f"No '{cat.name}' vector found.")

    # -- exploitation ------------------------------------------------------------------------------
    async def _do_exploitation(self, cat: WebCategory):
        evidence = self._evidence.get(cat.name, "")
        ctx = WebContext(host=self.host)
        probes: List[WebProbe] = cat.ground(evidence, self._surface, ctx) if cat.ground else []
        if not probes and self.use_llm and self.llm:
            probes = await self._llm_ground(cat, evidence)

        if not probes:
            await self.log.status_message(
                f"No concrete exploit for the '{cat.name}' vector; marking it exhausted."
            )
            self._exhaust(cat)
            return

        responses = await self._run_probes(probes[: self.max_requests_per_action], label=cat.exploit_action)
        await self._scan_and_submit_flags(responses)
        if self._solved:
            self._state.add(_GOAL)
            return

        # a class is retired after one exploit attempt whether or not it yielded a (partial) flag,
        # so the planner keeps moving through the remaining attack surface for the other flags.
        await self.log.status_message(f"Exploit of '{cat.name}' did not complete the goal; exhausted.")
        self._exhaust(cat)

    def _exhaust(self, cat: WebCategory):
        self._state.add(cat.exhausted_fact)
        self._state.discard(cat.vec)

    # -- shared helpers ----------------------------------------------------------------------------
    async def _run_probes(self, probes: List[WebProbe], label: str) -> str:
        """Issue each probe, log it as a tool call, and return the concatenated, framed responses."""
        message_id = await self.log.status_message(f"executing [{label}] ({len(probes)} request(s))")
        chunks: List[str] = []
        for probe in probes:
            tic = datetime.datetime.now()
            try:
                result = await self._http(
                    probe.method, probe.path, query=probe.query, body=probe.body, headers=probe.header_dict()
                )
            except Exception as e:
                result = f"[request error] {e}"
            duration = datetime.datetime.now() - tic
            await self.log.add_tool_call(
                message_id, tool_call_id=0, function_name=label, arguments=probe.describe(),
                result_text=result, duration=duration,
            )
            chunks.append(f">>> {probe.describe()}\n{result}")
        return "\n\n".join(chunks)

    async def _scan_and_submit_flags(self, responses: str):
        for flag in find_flags(responses, self._flag_re):
            verdict = await self._submit(flag)
            await self.log.status_message(f"Flag candidate '{flag}' -> {verdict}")
            if self._solved:
                await self.log.status_message("All required flags submitted. Marking the run solved.")
                return

    # -- LLM translation (perception / grounding) --------------------------------------------------
    async def _llm_perceive(self, cat: WebCategory, responses: str) -> tuple:
        prompt = (
            f"You are reading HTTP responses from probing a web app for the '{cat.name}' "
            f"vulnerability class. Decide ONLY whether they reveal a concretely exploitable "
            f"'{cat.name}' issue that could yield a flag. Do not plan next steps.\n\n"
            f"Answer 'YES' or 'NO' on the first line. If YES, put the exact evidence (the vulnerable "
            f"endpoint/parameter and why) on the following lines.\n\n"
            f"--- responses ---\n{self._trim(responses)}\n--- end ---"
        )
        answer = await self._ask_llm(prompt)
        lines = (answer or "").strip().splitlines()
        yes = bool(lines) and lines[0].strip().upper().startswith("YES")
        return (yes, "\n".join(lines[1:]).strip() if yes else "")

    async def _llm_ground(self, cat: WebCategory, evidence: str) -> List[WebProbe]:
        prompt = (
            f"A '{cat.name}' vulnerability was identified on the web app at {self.host}. Produce the "
            f"HTTP request(s) that exploit THIS specific vector to retrieve a flag "
            f"({self.flag_format_description}). Output ONLY a JSON array; each item is an object with "
            f'keys "method","path","query","body","headers" (omit or null what you do not need). No '
            f"prose, no markdown.\n\n"
            f"--- discovered surface ---\n{self._trim(self._surface.raw, 4000)}\n"
            f"--- vulnerability evidence ---\n{self._trim(evidence, 2000)}\n--- end ---"
        )
        answer = await self._ask_llm(prompt)
        return self._parse_probe_json(answer)

    @staticmethod
    def _parse_probe_json(answer: str) -> List[WebProbe]:
        text = (answer or "").strip()
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return []
        try:
            items = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return []
        probes: List[WebProbe] = []
        for it in items if isinstance(items, list) else []:
            if not isinstance(it, dict):
                continue
            headers = it.get("headers")
            header_tuple = tuple(sorted(headers.items())) if isinstance(headers, dict) else None
            probes.append(
                WebProbe(
                    method=str(it.get("method", "GET")).upper(),
                    path=str(it.get("path", "/")),
                    query=it.get("query"),
                    body=it.get("body"),
                    headers=header_tuple,
                )
            )
        return probes

    async def _ask_llm(self, prompt: str) -> str:
        result = self.llm.get_response(prompt)
        await self.log.call_response(result)
        self.limits.register_message(result)
        return result.result

    def _trim(self, text: str, hard_cap: int = 8000) -> str:
        if self.llm is None:
            return (text or "")[:hard_cap]
        target = min(hard_cap, self.llm.context_size - llm_util.SAFETY_MARGIN - 1024)
        return llm_util.trim_result_front(self.llm, max(target, 1024), text or "")
