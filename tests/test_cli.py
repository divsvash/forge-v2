"""
test_cli.py — Phase 05: config.py and forge_cli.py.

No live Ollama is needed: doctor probes are injected, run_task is stubbed,
and the subprocess tests only use commands that never call the model.
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import config
import forge_cli

SRC = Path(__file__).resolve().parent


class TestConfig(unittest.TestCase):
    def test_defaults_without_env(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(config.data_dir(), SRC)
            self.assertEqual(config.workspace_dir(), SRC.parent / "workspace")
            self.assertEqual(config.model_name(), "qwen2.5-coder:3b")
            self.assertEqual(config.ollama_url(), "http://localhost:11434")

    def test_forge_home_is_created(self):
        with TemporaryDirectory() as t:
            target = Path(t) / "a" / "b"
            with patch.dict(os.environ, {"FORGE_HOME": str(target)}):
                self.assertEqual(config.data_dir(), target.resolve())
            self.assertTrue(target.is_dir())

    def test_workspace_and_model_overrides(self):
        with patch.dict(os.environ, {"FORGE_WORKSPACE": "/tmp/ws", "FORGE_MODEL": "x:1b"}):
            self.assertEqual(config.workspace_dir(), Path("/tmp/ws").resolve())
            self.assertEqual(config.model_name(), "x:1b")

    def test_blank_env_values_fall_back_to_defaults(self):
        with patch.dict(os.environ, {"FORGE_MODEL": "  ", "OLLAMA_HOST": ""}):
            self.assertEqual(config.model_name(), "qwen2.5-coder:3b")
            self.assertEqual(config.ollama_url(), "http://localhost:11434")

    def test_ollama_host_bare_host_port_gets_scheme(self):
        with patch.dict(os.environ, {"OLLAMA_HOST": "10.0.0.5:11434/"}):
            self.assertEqual(config.ollama_url(), "http://10.0.0.5:11434")

    def test_ollama_host_with_scheme_kept(self):
        with patch.dict(os.environ, {"OLLAMA_HOST": "https://ollama.example.com"}):
            self.assertEqual(config.ollama_url(), "https://ollama.example.com")


class TestApplyEnvironment(unittest.TestCase):
    def test_flags_override_existing_env(self):
        env = {"FORGE_HOME": "/old", "FORGE_WORKSPACE": "/oldws"}
        out = forge_cli.apply_environment("/h", "/w", "m:1", env)
        self.assertEqual(env["FORGE_HOME"], "/h")
        self.assertEqual(env["FORGE_WORKSPACE"], "/w")
        self.assertEqual(env["FORGE_MODEL"], "m:1")
        self.assertEqual(out["workspace"], "/w")

    def test_existing_env_beats_cli_defaults(self):
        env = {"FORGE_HOME": "/keep", "FORGE_WORKSPACE": "/keepws"}
        forge_cli.apply_environment(None, None, None, env)
        self.assertEqual(env["FORGE_HOME"], "/keep")
        self.assertEqual(env["FORGE_WORKSPACE"], "/keepws")

    def test_cli_defaults_are_home_dot_forge_and_cwd_workspace(self):
        env = {}
        forge_cli.apply_environment(None, None, None, env)
        self.assertEqual(env["FORGE_HOME"], str(Path.home() / ".forge"))
        self.assertEqual(env["FORGE_WORKSPACE"], str(Path.cwd() / "workspace"))
        self.assertNotIn("FORGE_MODEL", env)


def _doctor(tmp, **over):
    kw = dict(
        workspace=Path(tmp) / "ws", home=Path(tmp) / "home",
        model="qwen2.5-coder:3b", ollama_url="http://x",
        probe_ollama=lambda url: (True, ["qwen2.5-coder:3b"], ""),
        probe_docker=lambda: True,
        python_version=(3, 12, 1),
        have_module=lambda n: True,
    )
    kw.update(over)
    return {c["name"]: c for c in forge_cli.run_doctor(**kw)}


class TestDoctor(unittest.TestCase):
    def setUp(self):
        self._t = TemporaryDirectory()
        self.tmp = self._t.name

    def tearDown(self):
        self._t.cleanup()

    def test_all_good(self):
        res = _doctor(self.tmp)
        for name in ("python", "requests", "ollama", "model", "workspace",
                     "data dir", "sandbox", "croniter"):
            self.assertEqual(res[name]["status"], "ok", name)

    def test_ollama_down_fails_and_skips_model_check(self):
        res = _doctor(self.tmp, probe_ollama=lambda u: (False, [], "ConnectionError: refused"))
        self.assertEqual(res["ollama"]["status"], "fail")
        self.assertIn("ollama serve", res["ollama"]["detail"])
        self.assertNotIn("model", res)

    def test_model_not_pulled_fails_with_pull_command(self):
        res = _doctor(self.tmp, probe_ollama=lambda u: (True, ["llama3:8b"], ""))
        self.assertEqual(res["model"]["status"], "fail")
        self.assertIn("ollama pull qwen2.5-coder:3b", res["model"]["detail"])

    def test_untagged_model_matches_latest(self):
        res = _doctor(self.tmp, model="mymodel",
                      probe_ollama=lambda u: (True, ["mymodel:latest"], ""))
        self.assertEqual(res["model"]["status"], "ok")

    def test_no_docker_is_warning_and_says_not_isolation(self):
        res = _doctor(self.tmp, probe_docker=lambda: False)
        self.assertEqual(res["sandbox"]["status"], "warn")
        self.assertIn("NOT", res["sandbox"]["detail"])

    def test_web_search_backend_is_reported(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FORGE_SEARXNG_URL", None)
            res = _doctor(self.tmp)
            self.assertEqual(res["web search"]["status"], "warn")
            self.assertIn("FORGE_SEARXNG_URL", res["web search"]["detail"])
            os.environ["FORGE_SEARXNG_URL"] = "http://localhost:8080"
            res = _doctor(self.tmp)
            self.assertEqual(res["web search"]["status"], "ok")
            self.assertIn("localhost:8080", res["web search"]["detail"])

    def test_old_python_fails(self):
        res = _doctor(self.tmp, python_version=(3, 9, 7))
        self.assertEqual(res["python"]["status"], "fail")

    def test_missing_requests_fails_missing_croniter_warns(self):
        res = _doctor(self.tmp, have_module=lambda n: n not in ("requests", "croniter"))
        self.assertEqual(res["requests"]["status"], "fail")
        self.assertEqual(res["croniter"]["status"], "warn")

    def test_unwritable_workspace_fails(self):
        blocker = Path(self.tmp) / "file"
        blocker.write_text("x")
        res = _doctor(self.tmp, workspace=blocker / "ws")   # parent is a file
        self.assertEqual(res["workspace"]["status"], "fail")

    def test_format_reports_failures_and_warnings(self):
        res = forge_cli.run_doctor(
            workspace=Path(self.tmp) / "ws", home=Path(self.tmp) / "h",
            model="m", ollama_url="http://x",
            probe_ollama=lambda u: (False, [], "down"),
            probe_docker=lambda: False, python_version=(3, 12, 0),
            have_module=lambda n: True)
        text = forge_cli.format_doctor(res)
        self.assertIn("[FAIL] ollama", text)
        self.assertIn("[warn] sandbox", text)
        self.assertIn("required check(s) failed", text)

    def test_format_all_passed(self):
        text = forge_cli.format_doctor([{"name": "a", "status": "ok", "detail": "d"}])
        self.assertIn("All required checks passed.", text)


class TestRunExitCodes(unittest.TestCase):
    """cmd_run with a stubbed forge: exit codes are the CLI's contract."""

    def _args(self, **kw):
        base = dict(task="t", mode=None, max_steps=None,
                    home=None, workspace=None, model=None)
        base.update(kw)
        return SimpleNamespace(**base)

    def _stub(self, success=True, raises=None, mode_error=False):
        def run_task(prompt, max_steps=None):
            if raises:
                raise raises
            return {"completion": {"success": success}, "run_id": "abc"}

        def set_mode_tool(mode_id):
            if mode_error:
                raise ValueError("Unknown mode")
            return {"mode": mode_id, "tool_access": "all tools"}

        return SimpleNamespace(run_task=run_task, set_mode_tool=set_mode_tool)

    def test_verified_completion_exits_zero(self):
        with patch.object(forge_cli, "_load_forge", return_value=self._stub(True)):
            self.assertEqual(forge_cli.cmd_run(self._args()), forge_cli.EXIT_OK)

    def test_unverified_completion_exits_one(self):
        with patch.object(forge_cli, "_load_forge", return_value=self._stub(False)):
            self.assertEqual(forge_cli.cmd_run(self._args()), forge_cli.EXIT_INCOMPLETE)

    def test_model_unreachable_exits_env_error_not_traceback(self):
        stub = self._stub(raises=ConnectionError("refused"))
        with patch.object(forge_cli, "_load_forge", return_value=stub):
            self.assertEqual(forge_cli.cmd_run(self._args()), forge_cli.EXIT_ENV)

    def test_unknown_mode_exits_usage(self):
        with patch.object(forge_cli, "_load_forge", return_value=self._stub(mode_error=True)):
            self.assertEqual(forge_cli.cmd_run(self._args(mode="wizard")), forge_cli.EXIT_USAGE)


class TestParser(unittest.TestCase):
    def test_no_command_prints_help_and_exits_usage(self):
        with patch("sys.stdout"):
            self.assertEqual(forge_cli.main([]), forge_cli.EXIT_USAGE)

    def test_run_parses_task_mode_and_steps(self):
        a = forge_cli.build_parser().parse_args(
            ["run", "fix it", "--mode", "planner", "--max-steps", "7", "--workspace", "/w"])
        self.assertEqual((a.task, a.mode, a.max_steps, a.workspace), ("fix it", "planner", 7, "/w"))

    def test_version_command(self):
        self.assertEqual(forge_cli.main(["version"]), forge_cli.EXIT_OK)

    def test_modes_lists_github_operator(self):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = forge_cli.main(["modes"])
        self.assertEqual(code, forge_cli.EXIT_OK)
        self.assertIn("github_operator", buf.getvalue())


class TestReportCommand(unittest.TestCase):
    """forge report / --learn, against a real temp memory db and a stubbed forge."""

    def setUp(self):
        import memory
        self._t = TemporaryDirectory()
        self.db = Path(self._t.name) / "m.db"
        self._ws = TemporaryDirectory()
        self.memory = memory
        self._patch = patch.object(memory, "DB_PATH", self.db)
        self._patch.start()
        self.pid = memory.get_or_create_project(Path(self._ws.name))
        self.stub = SimpleNamespace(get_project_id=lambda: self.pid)

    def tearDown(self):
        self._patch.stop()
        self._t.cleanup()
        self._ws.cleanup()

    def _save_bad_runs(self, n=8):
        for i in range(n):
            self.memory.save_run(self.pid, {
                "run_id": f"r{i}", "task": "t", "model": "m", "started_at": float(i),
                "ended_at": i + 1.0, "tool_calls": [], "completion": {"success": False},
                "final_status": "incomplete", "final_answer": "a", "steps_taken": 3,
                "stalled": False, "error": None})

    def _run(self, learn=False):
        import io
        from contextlib import redirect_stdout
        args = SimpleNamespace(n=50, learn=learn, home=None, workspace=None, model=None)
        buf = io.StringIO()
        with patch.object(forge_cli, "_load_forge", return_value=self.stub), redirect_stdout(buf):
            code = forge_cli.cmd_report(args)
        return code, buf.getvalue()

    def test_empty_history(self):
        code, out = self._run()
        self.assertEqual(code, 0)
        self.assertIn("nothing to evaluate", out)

    def test_report_without_learn_does_not_write_memory(self):
        self._save_bad_runs()
        code, out = self._run()
        self.assertEqual(code, 0)
        self.assertIn("Verified:        0%", out)
        self.assertIn("--learn", out)
        self.assertEqual(self.memory.recall(self.pid), [])

    def test_learn_stores_lesson_as_assumption(self):
        self._save_bad_runs()
        _, out = self._run(learn=True)
        self.assertIn("Memory updated: 1 added", out)
        [e] = self.memory.recall(self.pid)
        self.assertEqual(e.kind, "assumption")
        self.assertIn("LESSON[unverified]", e.content)

    def test_learn_twice_reports_nothing_to_change(self):
        self._save_bad_runs()
        self._run(learn=True)
        _, out = self._run(learn=True)
        self.assertIn("Memory updated: 1 unchanged", out)


class TestMissingDependency(unittest.TestCase):
    """Regression: with `requests` absent, the CLI (doctor included) crashed with a traceback."""

    def test_probe_ollama_reports_missing_requests_as_unreachable(self):
        with patch.dict(sys.modules, {"requests": None}):   # makes `import requests` raise
            ok, tags, err = forge_cli._probe_ollama("http://x")
        self.assertFalse(ok)
        self.assertEqual(tags, [])
        self.assertIn("requests", err)

    def test_missing_module_gives_clean_error_and_env_exit_code(self):
        import io
        from contextlib import redirect_stderr
        err = ModuleNotFoundError("No module named 'requests'", name="requests")
        buf = io.StringIO()
        with patch.object(forge_cli, "_load_forge", side_effect=err), redirect_stderr(buf):
            code = forge_cli.main(["mode", "researcher"])
        self.assertEqual(code, forge_cli.EXIT_ENV)
        self.assertIn("missing dependency 'requests'", buf.getvalue())
        self.assertNotIn("Traceback", buf.getvalue())


class TestCliSubprocess(unittest.TestCase):
    """The real entrypoint, in a clean process, with no model needed."""

    def _run(self, *argv, env_extra=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("FORGE_")}
        env.update(env_extra or {})
        return subprocess.run([sys.executable, str(SRC / "forge_cli.py"), *argv],
                              capture_output=True, text=True, env=env, timeout=60, cwd=SRC)

    def test_version(self):
        r = self._run("version")
        self.assertEqual(r.returncode, 0)
        self.assertIn("forge ", r.stdout)

    def test_init_creates_workspace_and_home(self):
        with TemporaryDirectory() as t:
            r = self._run("init", "--home", f"{t}/h", "--workspace", f"{t}/w")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((Path(t) / "h").is_dir())
            self.assertTrue((Path(t) / "w").is_dir())

    def test_state_goes_to_forge_home_not_source_dir(self):
        """The core Phase 05 guarantee: an installed forge never writes into its own package dir."""
        db_in_src = SRC / "forge_memory.db"
        existed = db_in_src.exists()
        with TemporaryDirectory() as t:
            r = self._run("mode", "researcher", "--home", f"{t}/h", "--workspace", f"{t}/w")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("active mode: researcher", r.stdout)
            self.assertTrue((Path(t) / "h" / "forge_memory.db").exists())
        if not existed:
            self.assertFalse(db_in_src.exists(), "wrote memory db into the source dir")

    def test_mode_persists_across_processes(self):
        with TemporaryDirectory() as t:
            flags = ("--home", f"{t}/h", "--workspace", f"{t}/w")
            self.assertEqual(self._run("mode", "intern", *flags).returncode, 0)
            r = self._run("runs", *flags)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("no runs recorded yet", r.stdout)

    def test_selftest_runs_builtin_cases_without_a_model(self):
        with TemporaryDirectory() as t:
            r = self._run("selftest", "--home", f"{t}/h", "--workspace", f"{t}/w")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("[PASS] inspect_single_file", r.stdout)
            self.assertIn("3/3 cases passed", r.stdout)

    def test_report_on_fresh_install(self):
        with TemporaryDirectory() as t:
            r = self._run("report", "--home", f"{t}/h", "--workspace", f"{t}/w")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("nothing to evaluate", r.stdout)

    def test_unknown_mode_exit_code_2(self):
        with TemporaryDirectory() as t:
            r = self._run("mode", "wizard", "--home", f"{t}/h", "--workspace", f"{t}/w")
            self.assertEqual(r.returncode, 2)
            self.assertIn("Unknown mode", r.stderr)

    def test_doctor_without_ollama_exits_3_and_says_why(self):
        with TemporaryDirectory() as t:
            r = self._run("doctor", "--home", f"{t}/h", "--workspace", f"{t}/w",
                          env_extra={"OLLAMA_HOST": "127.0.0.1:1"})   # nothing listens on port 1
            self.assertEqual(r.returncode, 3)
            self.assertIn("[FAIL] ollama", r.stdout)


if __name__ == "__main__":
    unittest.main()
