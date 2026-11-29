# ABOUTME: Unit tests for durable_job.sh argument parsing and state-file logic (no launchd needed).
# ABOUTME: Uses the script's _state and _llama-port hooks plus a temp POKER_JOBS_DIR.
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("durable_job.sh")


def run(*args, jobs_dir):
    root = Path(jobs_dir)
    env = dict(
        os.environ,
        POKER_JOBS_DIR=str(root / "jobs"),
        POKER_JOB_RUNTIME_DIR=str(root / "runtime"),
        PATH="/usr/bin:/bin:/usr/sbin:/sbin",
    )
    return subprocess.run(["/bin/bash", str(SCRIPT), *args], capture_output=True, text=True, env=env)


class ArgParsing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_missing_name_rejected(self):
        self.assertEqual(run("start", jobs_dir=self.tmp.name).returncode, 2)

    def test_bad_name_rejected(self):
        r = run("start", "bad/name", "--", "true", jobs_dir=self.tmp.name)
        self.assertEqual(r.returncode, 2)

    def test_missing_separator_rejected(self):
        r = run("start", "j1", "true", jobs_dir=self.tmp.name)
        self.assertEqual(r.returncode, 2)
        self.assertIn("unexpected argument", r.stderr)

    def test_empty_command_rejected(self):
        r = run("start", "j1", "--", jobs_dir=self.tmp.name)
        self.assertEqual(r.returncode, 2)
        self.assertIn("empty command", r.stderr)

    def test_unknown_subcommand(self):
        self.assertEqual(run("bogus", jobs_dir=self.tmp.name).returncode, 2)

    def test_status_unknown_job_is_3(self):
        self.assertEqual(run("status", "nope", jobs_dir=self.tmp.name).returncode, 3)

    def test_llama_port_detection(self):
        t = self.tmp.name
        self.assertEqual(run("_llama-port", "llama-server", "-m", "x", jobs_dir=t).stdout.strip(), "9935")
        self.assertEqual(run("_llama-port", "/opt/bin/llama-server", "--port", "8080", jobs_dir=t).stdout.strip(), "8080")
        self.assertEqual(run("_llama-port", "llama-server", "--port=7000", jobs_dir=t).stdout.strip(), "7000")
        self.assertEqual(run("_llama-port", "python3", "x.py", jobs_dir=t).stdout.strip(), "")


class StateFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "job"
        self.dir.mkdir()

    def state(self):
        return run("_state", str(self.dir), jobs_dir=self.tmp.name).stdout.split()

    def test_missing_dir_unknown(self):
        self.dir.rmdir()
        self.assertEqual(self.state()[0], "unknown")

    def test_exit_zero_is_done(self):
        (self.dir / "exit_code").write_text("0\n")
        self.assertEqual(self.state()[:2], ["done", "0"])

    def test_exit_nonzero_is_failed(self):
        (self.dir / "exit_code").write_text("7\n")
        self.assertEqual(self.state()[:2], ["failed", "7"])

    def test_live_pid_is_running(self):
        (self.dir / "pid").write_text(f"{os.getpid()}\n")
        self.assertEqual(self.state()[0], "running")

    def test_dead_pid_without_exit_is_lost(self):
        p = subprocess.Popen(["true"]); p.wait()
        (self.dir / "pid").write_text(f"{p.pid}\n")
        self.assertEqual(self.state()[:2], ["failed", "lost"])

    def test_stopped_marker(self):
        (self.dir / "exit_code").write_text("143\n")
        (self.dir / "stopped").write_text("")
        self.assertEqual(self.state()[0], "stopped")

    def test_fresh_submit_without_pid_is_running(self):
        (self.dir / "submitted").write_text(f"{int(time.time())}\n")
        self.assertEqual(self.state()[0], "running")

    def test_stale_submit_without_pid_is_failed(self):
        (self.dir / "submitted").write_text(f"{int(time.time()) - 600}\n")
        self.assertEqual(self.state()[:2], ["failed", "lost"])


class LaunchAgentIsolation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.worktree = Path(self.tmp.name) / "worktree"
        self.worktree.mkdir()

    def test_service_target_is_exact_label(self):
        short = run("_service-target", "selftest-pre", jobs_dir=self.tmp.name)
        longer = run("_service-target", "selftest-pre-extra", jobs_dir=self.tmp.name)
        self.assertEqual(short.returncode, 0, short.stderr)
        self.assertEqual(short.stdout.strip().rsplit("/", 1)[-1], "com.poker.job.selftest-pre")
        self.assertEqual(longer.stdout.strip().rsplit("/", 1)[-1], "com.poker.job.selftest-pre-extra")
        self.assertNotEqual(short.stdout.strip(), longer.stdout.strip())

    def test_plist_detaches_from_worktree_and_session(self):
        name = "selftest-plist"
        rendered = run(
            "_plist", name, "--cwd", str(self.worktree), "--", "true",
            jobs_dir=self.tmp.name,
        )
        self.assertEqual(rendered.returncode, 0, rendered.stderr)
        plist = rendered.stdout
        self.assertIn("<key>AbandonProcessGroup</key><true/>", plist)
        self.assertIn("<key>KeepAlive</key><false/>", plist)
        self.assertIn("<key>RunAtLoad</key><true/>", plist)
        self.assertIn("<key>StandardInPath</key><string>/dev/null</string>", plist)
        self.assertIn("<string>com.poker.job.selftest-plist</string>", plist)
        self.assertNotIn("-lc", plist)
        self.assertNotIn("bash -l", plist)
        self.assertNotIn(str(self.worktree), plist)
        runtime = Path(self.tmp.name) / "runtime" / name
        program = str(runtime / "run.sh")
        self.assertIn(program, plist)
        self.assertIn(f"<key>WorkingDirectory</key>\n  <string>{runtime}</string>", plist)
        cmd = (runtime / "cmd.sh").read_text()
        self.assertIn(str(self.worktree), cmd)
        wrapper = (runtime / "run.sh").read_text()
        self.assertNotIn("bash -l", wrapper)
        self.assertNotIn("-lc", wrapper)
        self.assertIn("setsid", wrapper)
        self.assertIn("com.poker.job.selftest-plist", wrapper)
        # Rendering must not bootstrap a job.
        listed = subprocess.run(
            ["launchctl", "print", f"gui/{os.getuid()}/com.poker.job.selftest-plist"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(listed.returncode, 0)

    def test_no_broad_kill_helpers(self):
        text = SCRIPT.read_text()
        self.assertNotIn("killall", text)
        self.assertNotIn("pkill -f", text)
        self.assertNotIn("bash -lc", text)
        self.assertNotIn("launchctl submit", text)


if __name__ == "__main__":
    unittest.main()
