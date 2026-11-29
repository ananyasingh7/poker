# ABOUTME: Unit tests for durable_job.sh argument parsing and state-file logic (no launchd needed).
# ABOUTME: Uses the script's _state and _llama-port hooks plus a temp POKER_JOBS_DIR.
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("durable_job.sh")


def run(*args, jobs_dir=None, extra_env=None, home=None):
    env = dict(os.environ, PATH="/usr/bin:/bin:/usr/sbin:/sbin")
    if jobs_dir is not None:
        root = Path(jobs_dir)
        env["POKER_JOBS_DIR"] = str(root / "jobs")
        env["POKER_JOB_RUNTIME_DIR"] = str(root / "runtime")
    else:
        env.pop("POKER_JOBS_DIR", None)
        env.pop("POKER_JOB_RUNTIME_DIR", None)
    if home is not None:
        env["HOME"] = str(home)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(["/bin/bash", str(SCRIPT), *args], capture_output=True, text=True, env=env)


def parse_defaults(stdout):
    rows = {}
    for line in stdout.splitlines():
        key, _, value = line.partition("=")
        rows[key] = value
    return rows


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
        self.assertNotIn("set -e", wrapper)
        self.assertNotIn("set +e", wrapper)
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
        self.assertNotIn("launchctl disable", text)

    def test_default_cwd_and_state_are_outside_task_worktree(self):
        home = Path(self.tmp.name) / "home"
        home.mkdir()
        rendered = run("_defaults", home=home)
        self.assertEqual(rendered.returncode, 0, rendered.stderr)
        rows = parse_defaults(rendered.stdout)
        for key in ("cwd", "jobs", "runtime"):
            self.assertNotIn("/swarm-data/worktrees", rows[key], rows)
        self.assertEqual(rows["jobs"], str(home / ".poker-durable-jobs" / "jobs"))
        self.assertEqual(rows["runtime"], str(home / ".poker-durable-jobs" / "runtime"))
        self.assertTrue(Path(rows["cwd"]).is_dir(), rows["cwd"])
        repo = SCRIPT.resolve().parents[1]
        self.assertNotEqual(Path(rows["cwd"]).resolve(), repo)

    def test_default_plist_does_not_embed_task_worktree(self):
        name = "selftest-defaultcwd"
        rendered = run("_plist", name, "--", "true", jobs_dir=self.tmp.name)
        self.assertEqual(rendered.returncode, 0, rendered.stderr)
        repo = str(SCRIPT.resolve().parents[1])
        self.assertNotIn("/swarm-data/worktrees/", rendered.stdout)
        self.assertNotIn(repo, rendered.stdout)
        runtime = Path(self.tmp.name) / "runtime" / name
        jobs = Path(self.tmp.name) / "jobs" / name
        cmd = (runtime / "cmd.sh").read_text()
        self.assertNotIn("/swarm-data/worktrees/", cmd)
        self.assertNotIn(repo, cmd)
        cwd = (jobs / "cwd").read_text().strip()
        self.assertNotIn("/swarm-data/worktrees", cwd)
        self.assertNotEqual(cwd, repo)
        self.assertTrue(Path(cwd).is_dir())

    def test_worktree_cwd_is_refused(self):
        repo = str(SCRIPT.resolve().parents[1])
        rendered = run(
            "_plist", "selftest-badcwd", "--cwd", repo, "--", "true",
            jobs_dir=self.tmp.name,
        )
        self.assertEqual(rendered.returncode, 2)
        self.assertIn("worktree", rendered.stderr)
        self.assertIn("Reap", rendered.stderr)

    def test_worktree_cwd_allowed_only_with_explicit_override(self):
        repo = str(SCRIPT.resolve().parents[1])
        rendered = run(
            "_plist", "selftest-allowcwd", "--cwd", repo, "--", "true",
            jobs_dir=self.tmp.name,
            extra_env={"POKER_JOB_ALLOW_WORKTREE_CWD": "1"},
        )
        self.assertEqual(rendered.returncode, 0, rendered.stderr)
        cmd = (Path(self.tmp.name) / "runtime" / "selftest-allowcwd" / "cmd.sh").read_text()
        self.assertIn(repo, cmd)

    def test_state_dir_under_worktree_is_refused(self):
        rendered = run(
            "_plist", "selftest-badstate", "--", "true",
            extra_env={
                "POKER_JOBS_DIR": str(SCRIPT.resolve().parents[1] / "runs" / "jobs"),
                "POKER_JOB_RUNTIME_DIR": str(Path(self.tmp.name) / "runtime"),
            },
        )
        self.assertEqual(rendered.returncode, 2)
        self.assertIn("POKER_JOBS_DIR", rendered.stderr)
        self.assertIn("swarm-data/worktrees", rendered.stderr)


class ReapedArgv(unittest.TestCase):
    """The child's argv and lsof cwd must never contain a task worktree path."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_command_path_inside_a_worktree_is_refused(self):
        script = str(SCRIPT.resolve())  # lives in this task worktree
        if "/swarm-data/worktrees" not in script:
            self.skipTest("test checkout is not under swarm-data/worktrees")
        for command in ([script, "x"], ["/bin/echo", script], ["/bin/echo", "--flag=" + script]):
            r = run("_plist", "selftest-badarg", "--", *command, jobs_dir=self.tmp.name)
            self.assertEqual(r.returncode, 2, command)
            self.assertIn("swarm task worktree", r.stderr)
        self.assertFalse((Path(self.tmp.name) / "runtime" / "selftest-badarg").exists())

    def test_relative_command_resolving_into_a_worktree_is_refused(self):
        repo = SCRIPT.resolve().parents[1]
        if "/swarm-data/worktrees" not in str(repo):
            self.skipTest("test checkout is not under swarm-data/worktrees")
        link = Path(self.tmp.name) / "linked"
        link.symlink_to(repo)
        r = run("_plist", "selftest-linkarg", "--cwd", self.tmp.name, "--",
                "/bin/echo", "linked/experiments/durable_job.sh", jobs_dir=self.tmp.name)
        self.assertEqual(r.returncode, 2)
        self.assertIn("resolves under a swarm task worktree", r.stderr)

    def test_live_process_has_no_worktree_in_argv_or_cwd(self):
        if subprocess.run(["launchctl", "print", f"gui/{os.getuid()}"],
                          capture_output=True).returncode != 0:
            self.skipTest("no launchd gui domain")
        name = f"selftest-live-{os.getpid()}"
        cwd = Path(self.tmp.name) / "cwd"
        cwd.mkdir()
        started = run("start", name, "--cwd", str(cwd), "--", "/bin/sleep", "30",
                      jobs_dir=self.tmp.name)
        try:
            self.assertEqual(started.returncode, 0, started.stderr)
            pid = None
            for _ in range(40):
                state = run("status", name, jobs_dir=self.tmp.name).stdout
                if "running pid=" in state:
                    candidate = state.split("pid=")[1].split()[0]
                    if candidate.isdigit():  # "-" until the wrapper records its pid
                        pid = candidate
                        break
                time.sleep(0.25)
            self.assertIsNotNone(pid, "job never reported running")
            time.sleep(0.5)
            pids = [pid] + subprocess.run(
                ["pgrep", "-P", pid], capture_output=True, text=True).stdout.split()
            argv = subprocess.run(["ps", "-o", "command=", "-p", ",".join(pids)],
                                  capture_output=True, text=True).stdout
            lsof = subprocess.run(["lsof", "-a", "-d", "cwd", "-Fn", "-p", ",".join(pids)],
                                  capture_output=True, text=True).stdout
            self.assertIn("sleep", argv)
            self.assertNotIn("/swarm-data/worktrees", argv)
            self.assertIn(os.path.realpath(cwd), lsof)
            self.assertNotIn("/swarm-data/worktrees", lsof)
        finally:
            run("stop", name, jobs_dir=self.tmp.name)


if __name__ == "__main__":
    unittest.main()
