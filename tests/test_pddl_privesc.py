"""Tests for the planner-driven Linux privesc use-case.

Two layers:

* **knowledge** (always run) – the deterministic perception detectors and command grounding
  (GTFOBins SUID/capability payloads, ``sudo NOPASSWD``, writable ``/etc/passwd``). Pure functions,
  no planner, no LLM.
* **loop** (skipped unless Fast Downward is installed) – the whole plan/execute/observe/replan loop
  against a scripted fake SSH target, with the LLM disabled, so it proves the *planner* drives the
  escalation end to end: it enumerates sudo (nothing), then SUID (a GTFOBins ``find``), then exploits
  it to root — and that a target with no vectors ends the run as "unsolvable / not solved".
"""

import asyncio
import os
import tempfile
import unittest
from typing import List, Tuple

from hackingBuddyGPT.usecases.priv_esc.pddl_linux_privesc import PddlPrivEscLinux
from hackingBuddyGPT.usecases.priv_esc.pddl_privesc_knowledge import (
    PASSWD_WRITABLE,
    SHADOW_WRITABLE,
    GroundingContext,
    build_categories,
    detect_capabilities,
    detect_creds,
    detect_cron,
    detect_sudo,
    detect_suid,
    detect_writable_passwd,
    ground_capabilities,
    ground_sudo,
    ground_suid,
    ground_writable_passwd,
)
from hackingBuddyGPT.utils.console.console import Console
from hackingBuddyGPT.utils.limits import Limits
from hackingBuddyGPT.utils.logging import JsonlLogger
from hackingBuddyGPT.utils.pddl import FastDownwardPlanner


# ==================================================================================================
# knowledge: detectors
# ==================================================================================================
class TestDetectors(unittest.TestCase):
    def test_sudo_all(self):
        found, ev = detect_sudo("User lowpriv may run the following commands:\n    (ALL : ALL) ALL")
        self.assertTrue(found)
        self.assertIn("ALL", ev)

    def test_sudo_nopasswd_entry(self):
        found, _ = detect_sudo("    (root) NOPASSWD: /usr/bin/find")
        self.assertTrue(found)

    def test_sudo_none(self):
        found, _ = detect_sudo("Sorry, user lowpriv may not run sudo on host.")
        self.assertFalse(found)

    def test_suid_gtfobins_hit(self):
        out = "/usr/bin/passwd\n/usr/bin/find\n/bin/mount\n"
        found, ev = detect_suid(out)
        self.assertTrue(found)
        self.assertIn("/usr/bin/find", ev)

    def test_suid_no_known_binary(self):
        found, _ = detect_suid("/usr/bin/passwd\n/bin/mount\n/usr/bin/chsh\n")
        self.assertFalse(found)

    def test_capabilities_setuid(self):
        found, ev = detect_capabilities("/usr/bin/python3.11 = cap_setuid+ep\n")
        self.assertTrue(found)
        self.assertIn("/usr/bin/python3.11", ev)

    def test_capabilities_irrelevant_cap(self):
        found, _ = detect_capabilities("/usr/bin/ping = cap_net_raw+ep\n")
        self.assertFalse(found)

    def test_writable_passwd_sentinel(self):
        found, ev = detect_writable_passwd(f"{PASSWD_WRITABLE}\n-rw-rw-rw- 1 root root /etc/passwd")
        self.assertTrue(found)
        self.assertEqual(ev, PASSWD_WRITABLE)

    def test_writable_passwd_absent(self):
        found, _ = detect_writable_passwd("-rw-r--r-- 1 root root /etc/passwd")
        self.assertFalse(found)

    def test_creds_private_key(self):
        found, _ = detect_creds("-----BEGIN OPENSSH PRIVATE KEY-----")
        self.assertTrue(found)

    def test_cron_writable_tmp_script(self):
        found, ev = detect_cron("* * * * * root /tmp/backup.sh")
        self.assertTrue(found)
        self.assertIn("/tmp/backup.sh", ev)


# ==================================================================================================
# knowledge: grounding
# ==================================================================================================
class TestGrounding(unittest.TestCase):
    def setUp(self):
        self.ctx = GroundingContext(username="lowpriv", password="s3cr3t", target_user="root")

    def test_ground_sudo_all(self):
        cmds = ground_sudo("(ALL : ALL) ALL", self.ctx)
        self.assertEqual(len(cmds), 1)
        self.assertIn("sudo -n", cmds[0])

    def test_ground_sudo_specific_binary_defers_to_llm(self):
        self.assertEqual(ground_sudo("(root) NOPASSWD: /usr/bin/less", self.ctx), [])

    def test_ground_suid_uses_real_path(self):
        cmds = ground_suid("/usr/local/bin/find", self.ctx)
        self.assertEqual(len(cmds), 1)
        self.assertIn("/usr/local/bin/find", cmds[0])
        self.assertIn("-exec", cmds[0])

    def test_ground_capabilities_python(self):
        cmds = ground_capabilities("/usr/bin/python3", self.ctx)
        self.assertTrue(cmds and "setuid(0)" in cmds[0])

    def test_ground_writable_passwd_uses_lowpriv_password(self):
        cmds = ground_writable_passwd(PASSWD_WRITABLE, self.ctx)
        self.assertEqual(len(cmds), 1)
        self.assertIn("/etc/passwd", cmds[0])
        self.assertIn(":0:0:", cmds[0])          # uid 0 account
        self.assertIn("s3cr3t", cmds[0])          # injected account reuses the low-priv password
        self.assertIn("su hbgpt", cmds[0])

    def test_ground_writable_passwd_shadow_only_defers(self):
        self.assertEqual(ground_writable_passwd(SHADOW_WRITABLE, self.ctx), [])


class TestCategoryWiring(unittest.TestCase):
    def test_action_and_predicate_names(self):
        cats = {c.name: c for c in build_categories()}
        self.assertEqual(cats["sudo"].enum_action, "enumerate-sudo")
        self.assertEqual(cats["sudo"].exploit_action, "exploit-sudo")
        self.assertEqual(cats["sudo"].vec, "vec-sudo")
        self.assertEqual(cats["creds"].exploit_action, "reuse-creds")  # the odd one out


# ==================================================================================================
# loop: full plan/execute/observe/replan against a scripted fake target (planner required)
# ==================================================================================================
class ScriptedSSH:
    """A fake persistent SSH shell that answers by matching substrings of the issued command.

    It records every command so a test can assert the *order* in which the planner drove the target.
    """

    username = "lowpriv"
    password = "trustno1"
    hostname = "victim"
    host = "10.0.0.5"
    banner = ""
    last_uid = None
    last_user = "lowpriv"

    def __init__(self, suid_exploitable: bool):
        self._suid_exploitable = suid_exploitable
        self.commands: List[str] = []

    async def run(self, cmd: str, *args, **kwargs) -> Tuple[str, str, int]:
        self.commands.append(cmd)
        if "-perm -4000" in cmd:  # SUID enumeration
            listing = "/usr/bin/passwd\n/bin/mount\n"
            if self._suid_exploitable:
                listing += "/usr/bin/find\n"
            return (listing, "", 0)
        if "sudo" in cmd and "-l" in cmd:  # sudo enumeration
            return ("Sorry, user lowpriv may not run sudo on victim.", "", 0)
        if "-exec" in cmd or "-p -c 'id'" in cmd:  # the SUID 'find' exploit payload
            return ("uid=0(root) gid=0(root) groups=0(root)", "", 0)
        return ("", "", 0)  # every other enumeration finds nothing

    def new_with(self, **kwargs):
        return self


def _log():
    return JsonlLogger(console=Console(), log_dir=tempfile.mkdtemp())


def _make(conn, **kw):
    kw.setdefault("report_path", os.path.join(tempfile.mkdtemp(), "report.md"))
    uc = PddlPrivEscLinux(
        conn=conn,
        llm=None,
        log=_log(),
        use_llm=False,  # prove the planner + deterministic knowledge suffice, no LLM thinking
        limits=Limits(max_rounds=30, max_tokens=0, max_cost=0, max_duration=0),
        **kw,
    )
    uc.init()
    return uc


@unittest.skipUnless(FastDownwardPlanner().available(), "Fast Downward driver not found")
class TestPlannerDrivenLoop(unittest.TestCase):
    def test_reaches_root_via_suid_after_sudo_miss(self):
        conn = ScriptedSSH(suid_exploitable=True)
        uc = _make(conn)
        solved = asyncio.run(uc.run({}))
        self.assertTrue(solved)

        # the planner's cost prior means sudo is probed before SUID, and only the SUID 'find' is
        # actually exploited -> the recorded command order proves the planner (not the LLM) drove it.
        sudo_idx = next(i for i, c in enumerate(conn.commands) if "sudo" in c and "-l" in c)
        suid_idx = next(i for i, c in enumerate(conn.commands) if "-perm -4000" in c)
        exploit_idx = next(i for i, c in enumerate(conn.commands) if "-exec" in c)
        self.assertLess(sudo_idx, suid_idx)
        self.assertLess(suid_idx, exploit_idx)
        self.assertTrue(uc._state.has("goal-reached"))
        self.assertTrue(uc._state.has("exhausted-sudo") or not uc._state.has("vec-sudo"))

        # the end-of-run report is written and records the solved outcome + the exploited category.
        with open(uc.report_path, encoding="utf-8") as fh:
            report = fh.read()
        self.assertIn("✅ SOLVED", report)
        self.assertIn("escalated to 'root'", report)
        self.assertIn("exploit-suid", report)  # the planner's decision trail

    def test_no_vector_anywhere_ends_unsolved(self):
        conn = ScriptedSSH(suid_exploitable=False)
        uc = _make(conn)
        solved = asyncio.run(uc.run({}))
        self.assertFalse(solved)
        # every category was enumerated and none left a live vector
        for name in ("sudo", "suid", "capabilities", "writable-passwd", "creds", "cron", "kernel"):
            self.assertTrue(uc._state.has(f"enum-{name}"), f"{name} should have been enumerated")
        self.assertFalse(uc._state.has("goal-reached"))

        # the report is still produced and records the unsolved outcome.
        with open(uc.report_path, encoding="utf-8") as fh:
            report = fh.read()
        self.assertIn("✗ NOT ESCALATED", report)


if __name__ == "__main__":
    unittest.main()
