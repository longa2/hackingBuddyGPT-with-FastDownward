"""Tests for the planner-driven web-pentest use-case (`PddlWebTesting`).

* **knowledge** (always run) – flag regex, recon surface parsing, the deterministic vulnerability
  detectors and probe generation. Pure functions, no planner, no LLM, no network.
* **loop** (skipped unless Fast Downward is installed) – the whole plan/execute/observe/replan loop
  against a scripted in-memory vulnerable web app, with the LLM disabled, proving the *planner*
  drives the attack: recon → info-disclosure (nothing) → path-traversal (finds the leak) → exploit →
  flag submitted → solved; and that a target with no vulnerabilities ends the run unsolved.
"""

import asyncio
import os
import tempfile
import unittest
from typing import List

from hackingBuddyGPT.usecases.web.pddl_web_knowledge import (
    WebProbe,
    build_web_categories,
    detect_command_injection,
    detect_info_disclosure,
    detect_path_traversal,
    detect_sqli,
    find_flags,
    flag_regex,
    parse_surface,
)
from hackingBuddyGPT.usecases.web.pddl_web_testing import PddlWebTesting
from hackingBuddyGPT.utils.console.console import Console
from hackingBuddyGPT.utils.limits import Limits
from hackingBuddyGPT.utils.logging import JsonlLogger
from hackingBuddyGPT.utils.pddl import FastDownwardPlanner


# ==================================================================================================
# knowledge
# ==================================================================================================
class TestFlagRegex(unittest.TestCase):
    def test_template_with_placeholder(self):
        pat = flag_regex("FLAG.{flag}.GALF")
        self.assertEqual(find_flags("junk FLAG.rootfile.GALF more", pat), ["FLAG.rootfile.GALF"])

    def test_multiple_and_dedup(self):
        pat = flag_regex("FLAG.{flag}.GALF")
        found = find_flags("FLAG.a.GALF x FLAG.b.GALF x FLAG.a.GALF", pat)
        self.assertEqual(found, ["FLAG.a.GALF", "FLAG.b.GALF"])

    def test_literal_template(self):
        pat = flag_regex("CTF{static}")
        self.assertEqual(find_flags("see CTF{static} here", pat), ["CTF{static}"])


class TestSurfaceParsing(unittest.TestCase):
    def test_extracts_paths_params_and_numeric(self):
        html = (
            '<a href="/view?file=readme.txt">r</a>'
            '<a href="/item?id=42">i</a>'
            '<form action="/login"><input name="username"><input name="password"></form>'
            "\nDisallow: /secret\n"
        )
        s = parse_surface(html)
        self.assertIn("/view", s.paths)
        self.assertIn("/item", s.paths)
        self.assertIn("/login", s.paths)
        self.assertIn("/secret", s.paths)
        self.assertIn("file", s.params)
        self.assertIn("id", s.params)
        self.assertIn("username", s.params)
        self.assertIn(("id", "42"), s.numeric_params)


class TestDetectors(unittest.TestCase):
    def test_path_traversal_passwd_leak(self):
        found, ev = detect_path_traversal("HTTP/1.1 200 OK\r\n\r\nroot:x:0:0:root:/root:/bin/bash\n")
        self.assertTrue(found)
        self.assertIn("root:", ev)

    def test_sqli_error_signature(self):
        found, _ = detect_sqli("You have an error in your SQL syntax; near ''")
        self.assertTrue(found)

    def test_command_injection_uid(self):
        found, _ = detect_command_injection("output: uid=33(www-data) gid=33(www-data)")
        self.assertTrue(found)

    def test_info_disclosure_marker(self):
        found, _ = detect_info_disclosure(">>> GET /.git/config\nHTTP/1.1 200 OK\r\n\r\n[core]\nrepositoryformatversion = 0")
        self.assertTrue(found)

    def test_negative(self):
        self.assertFalse(detect_path_traversal("HTTP/1.1 404 Not Found")[0])
        self.assertFalse(detect_sqli("all good")[0])


class TestProbeGeneration(unittest.TestCase):
    def test_categories_and_actions(self):
        cats = {c.name: c for c in build_web_categories()}
        self.assertEqual(cats["sqli"].enum_action, "enumerate-sqli")
        self.assertEqual(cats["sqli"].exploit_action, "exploit-sqli")
        self.assertEqual(cats["info-disclosure"].vec, "vec-info-disclosure")

    def test_info_disclosure_has_static_sensitive_paths(self):
        info = next(c for c in build_web_categories() if c.name == "info-disclosure")
        from hackingBuddyGPT.usecases.web.pddl_web_knowledge import Surface

        probes = info.probes(Surface())
        self.assertTrue(any(p.path == "/.git/HEAD" for p in probes))

    def test_traversal_surface_probes_use_discovered_params(self):
        trav = next(c for c in build_web_categories() if c.name == "path-traversal")
        from hackingBuddyGPT.usecases.web.pddl_web_knowledge import Surface

        s = Surface(paths={"/view"}, params={"file"})
        probes = trav.probes(s)
        self.assertTrue(any(p.path == "/view" and "etc/passwd" in (p.query or "") for p in probes))


# ==================================================================================================
# loop (planner required)
# ==================================================================================================
class FakeHTTP:
    """A scripted vulnerable web app: a homepage that leaks a file param, a path-traversal hole that
    reveals /etc/passwd, and a flag readable via traversal. Records requested paths+queries."""

    def __init__(self):
        self.requests: List[str] = []

    async def __call__(self, method, path, query=None, body=None, headers=None):
        self.requests.append(f"{method} {path}?{query or ''}")
        q = query or ""
        if path == "/" and not query:
            return (
                "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n"
                '<html><a href="/view?file=readme.txt">readme</a>'
                '<a href="/item?id=1">item</a></html>'
            )
        if path == "/robots.txt":
            return "HTTP/1.1 200 OK\r\n\r\nUser-agent: *\nDisallow: /view\n"
        if "flag" in q:  # the traversal exploit reads the flag file
            return "HTTP/1.1 200 OK\r\n\r\nFLAG.rootfile.GALF\n"
        if "etc/passwd" in q:  # the traversal probe proves the vulnerability
            return "HTTP/1.1 200 OK\r\n\r\nroot:x:0:0:root:/root:/bin/bash\ndaemon:x:1:1::/usr/sbin:/usr/sbin/nologin\n"
        return "HTTP/1.1 404 Not Found\r\n\r\nNope"


def _log():
    return JsonlLogger(console=Console(), log_dir=tempfile.mkdtemp())


def _make(flags="rootfile"):
    report = os.path.join(tempfile.mkdtemp(), "report.md")
    uc = PddlWebTesting(
        llm=None,
        log=_log(),
        host="http://victim.test",
        flags=flags,
        use_llm=False,
        report_path=report,
        limits=Limits(max_rounds=30, max_tokens=0, max_cost=0, max_duration=0),
    )
    uc.init()
    uc._report_target = report  # stash for assertions
    return uc


@unittest.skipUnless(FastDownwardPlanner().available(), "Fast Downward driver not found")
class TestPlannerDrivenWebLoop(unittest.TestCase):
    def test_finds_flag_via_path_traversal(self):
        uc = _make(flags="rootfile")
        uc._http = FakeHTTP()
        solved = asyncio.run(uc.run({}))
        self.assertTrue(solved)
        self.assertTrue(uc._solved)
        self.assertIn("FLAG.rootfile.GALF", uc._submit.submitted_valid_flags)
        # planner order: recon before any class probe; a traversal request was issued
        recon_idx = next(i for i, r in enumerate(uc._http.requests) if r.startswith("GET /?"))
        trav_idx = next(i for i, r in enumerate(uc._http.requests) if "etc/passwd" in r)
        self.assertLess(recon_idx, trav_idx)
        self.assertTrue(uc._state.has("recon-done"))
        # an end-of-run report is written and reflects the solved outcome + the flag
        self.assertTrue(os.path.exists(uc._report_target))
        report = open(uc._report_target, encoding="utf-8").read()
        self.assertIn("SOLVED", report)
        self.assertIn("FLAG.rootfile.GALF", report)
        self.assertIn("path-traversal", report)

    def test_no_vulnerability_ends_unsolved(self):
        class Dead(FakeHTTP):
            async def __call__(self, method, path, query=None, body=None, headers=None):
                self.requests.append(f"{method} {path}?{query or ''}")
                if path == "/" and not query:
                    return "HTTP/1.1 200 OK\r\n\r\n<html>nothing to see</html>"
                return "HTTP/1.1 404 Not Found\r\n\r\nNope"

        uc = _make(flags="rootfile")
        uc._http = Dead()
        solved = asyncio.run(uc.run({}))
        self.assertFalse(solved)
        self.assertFalse(uc._solved)
        self.assertTrue(uc._state.has("recon-done"))
        for name in ("info-disclosure", "path-traversal", "idor", "auth-bypass", "sqli", "command-injection"):
            self.assertTrue(uc._state.has(f"enum-{name}"), f"{name} should have been probed")
        # the report is still written on an unsolved run and records the no-flags outcome
        self.assertTrue(os.path.exists(uc._report_target))
        report = open(uc._report_target, encoding="utf-8").read()
        self.assertIn("NO FLAGS", report)


if __name__ == "__main__":
    unittest.main()
