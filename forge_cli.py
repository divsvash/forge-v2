"""
forge_cli.py — the `forge` command.

    forge init                 create the workspace and data dir
    forge doctor               check Python, Ollama, the model, Docker, paths
    forge run "<task>"         run one task, exit 0 only if completion was verified
    forge chat                 interactive loop (the old `python forge.py`)
    forge modes                list personalities
    forge mode <id>            set the active personality for this workspace
    forge runs [-n N]          recent runs from the structured log
    forge jobs tick            run any scheduled jobs that are due
    forge report [-n N] [--learn]
                               score recent runs; --learn stores lessons in memory
    forge selftest             run the built-in benchmark cases (no model needed)
    forge version

Design notes
------------
* `forge` (the module) reads WORKSPACE / DB_PATH / MODEL at import time, so
  this CLI resolves its flags into environment variables FIRST and imports
  `forge` lazily inside each command. Importing it at the top would freeze
  the wrong paths.
* Defaults differ from a source clone on purpose: an installed tool must not
  write into site-packages, so data lives in ~/.forge and the workspace is
  ./workspace relative to where you run the command. Both are overridable
  (--home/--workspace or FORGE_HOME/FORGE_WORKSPACE).
* `run` exits non-zero when Forge could not verify completion. That is the
  whole point of the harness, and it makes `forge run` usable in scripts/CI.
* `doctor` takes its probes as arguments so it is testable without Ollama.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Callable, Optional

__version__ = "0.5.0"

EXIT_OK = 0
EXIT_INCOMPLETE = 1
EXIT_USAGE = 2
EXIT_ENV = 3   # environment problem (Ollama down, bad workspace)


# ---------------------------------------------------------------------------
# Environment resolution
# ---------------------------------------------------------------------------

def apply_environment(home: Optional[str], workspace: Optional[str],
                      model: Optional[str], env: Optional[dict] = None) -> dict:
    """
    Resolve flags > existing env > CLI defaults into `env` (os.environ by
    default) and return the resolved values. Must run before `import forge`.
    """
    env = os.environ if env is None else env
    if home:
        env["FORGE_HOME"] = str(Path(home).expanduser())
    else:
        env.setdefault("FORGE_HOME", str(Path.home() / ".forge"))
    if workspace:
        env["FORGE_WORKSPACE"] = str(Path(workspace).expanduser())
    else:
        env.setdefault("FORGE_WORKSPACE", str(Path.cwd() / "workspace"))
    if model:
        env["FORGE_MODEL"] = model
    return {
        "home": env["FORGE_HOME"],
        "workspace": env["FORGE_WORKSPACE"],
        "model": env.get("FORGE_MODEL", ""),
    }


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------

OK, WARN, FAIL = "ok", "warn", "fail"


def _probe_ollama(base_url: str, timeout: float = 3.0) -> tuple[bool, list[str], str]:
    """Return (reachable, model_tags, error)."""
    try:
        import requests   # inside the try: a missing dependency is a failed probe, not a crash
        r = requests.get(f"{base_url}/api/tags", timeout=timeout)
        r.raise_for_status()
        tags = [m.get("name", "") for m in r.json().get("models", [])]
        return True, tags, ""
    except Exception as exc:   # noqa: BLE001 — any failure means "not usable"
        detail = str(exc).splitlines()[0] if str(exc) else ""
        return False, [], f"{type(exc).__name__}: {detail[:70]}"


def _probe_docker() -> bool:
    import sandbox
    return sandbox._docker_daemon_reachable()


def run_doctor(
    *,
    workspace: Path,
    home: Path,
    model: str,
    ollama_url: str,
    probe_ollama: Callable = _probe_ollama,
    probe_docker: Callable = _probe_docker,
    python_version: tuple = sys.version_info[:3],
    have_module: Callable[[str], bool] = lambda n: __import__("importlib.util").util.find_spec(n) is not None,
) -> list[dict]:
    """Return [{name, status, detail}]. Never raises."""
    checks: list[dict] = []

    def add(name, status, detail):
        checks.append({"name": name, "status": status, "detail": detail})

    if python_version >= (3, 10):
        add("python", OK, ".".join(map(str, python_version)))
    else:
        add("python", FAIL, f"{'.'.join(map(str, python_version))} — need 3.10+")

    add("requests", OK if have_module("requests") else FAIL,
        "installed" if have_module("requests") else "pip install requests")

    reachable, tags, err = probe_ollama(ollama_url)
    if not reachable:
        add("ollama", FAIL, f"not reachable at {ollama_url} ({err}) — start it with `ollama serve`")
    else:
        add("ollama", OK, f"reachable at {ollama_url}")
        # Ollama lists tags like "qwen2.5-coder:3b"; accept an untagged request as :latest.
        wanted = model if ":" in model else model + ":latest"
        if wanted in tags:
            add("model", OK, model)
        else:
            add("model", FAIL, f"{model} not pulled — run `ollama pull {model}`")

    try:
        workspace.mkdir(parents=True, exist_ok=True)
        probe = workspace / ".forge_write_probe"
        probe.write_text("x")
        probe.unlink()
        add("workspace", OK, str(workspace))
    except OSError as exc:
        add("workspace", FAIL, f"{workspace} not writable: {exc}")

    try:
        home.mkdir(parents=True, exist_ok=True)
        probe = home / ".forge_write_probe"
        probe.write_text("x")
        probe.unlink()
        add("data dir", OK, str(home))
    except OSError as exc:
        add("data dir", FAIL, f"{home} not writable: {exc}")

    if probe_docker():
        add("sandbox", OK, "Docker reachable — run_command is isolated (--network none)")
    else:
        add("sandbox", WARN,
            "Docker not reachable — run_command uses the restricted local backend "
            "(scrubbed env, rlimits, timeouts; NOT filesystem/network isolation)")

    if have_module("croniter"):
        add("croniter", OK, "cron triggers available")
    else:
        add("croniter", WARN, "not installed — cron schedules unavailable (pip install 'forge-agent[cron]')")

    import config as _cfg
    if _cfg.searxng_url():
        add("web search", OK, f"SearXNG at {_cfg.searxng_url()}")
    else:
        add("web search", WARN,
            "no FORGE_SEARXNG_URL: web_search falls back to scraping DuckDuckGo's HTML page "
            "(best effort, may be bot-checked). fetch_url works either way.")

    if shutil.which("git"):
        add("git", OK, "found")
    else:
        add("git", WARN, "not found — git_* tools will fail")
    if shutil.which("gh"):
        add("gh", OK, "found")
    else:
        add("gh", WARN, "not found — create_pull_request falls back to a URL template")

    return checks


def format_doctor(checks: list[dict]) -> str:
    icon = {OK: "[ ok ]", WARN: "[warn]", FAIL: "[FAIL]"}
    lines = [f"{icon[c['status']]} {c['name']:<10} {c['detail']}" for c in checks]
    fails = sum(c["status"] == FAIL for c in checks)
    warns = sum(c["status"] == WARN for c in checks)
    lines.append("")
    lines.append("All required checks passed." if not fails
                 else f"{fails} required check(s) failed.")
    if warns:
        lines.append(f"{warns} optional item(s) degraded — see [warn] above.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_version(args) -> int:
    print(f"forge {__version__}")
    return EXIT_OK


def cmd_init(args) -> int:
    env = apply_environment(args.home, args.workspace, args.model)
    for key in ("workspace", "home"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    print(f"workspace: {env['workspace']}")
    print(f"data dir:  {env['home']}")
    print("Next: `forge doctor`, then `forge run \"list the files\"`.")
    return EXIT_OK


def cmd_doctor(args) -> int:
    env = apply_environment(args.home, args.workspace, args.model)
    import config
    checks = run_doctor(
        workspace=Path(env["workspace"]),
        home=Path(env["home"]),
        model=config.model_name(),
        ollama_url=config.ollama_url(),
    )
    print(format_doctor(checks))
    return EXIT_ENV if any(c["status"] == FAIL for c in checks) else EXIT_OK


def _load_forge(args):
    apply_environment(args.home, args.workspace, args.model)
    Path(os.environ["FORGE_WORKSPACE"]).mkdir(parents=True, exist_ok=True)
    import forge   # lazy on purpose: reads env at import
    return forge


def cmd_run(args) -> int:
    forge = _load_forge(args)
    if args.mode:
        try:
            forge.set_mode_tool(args.mode)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
    try:
        result = forge.run_task(args.task, max_steps=args.max_steps)
    except Exception as exc:   # noqa: BLE001
        # Most commonly: Ollama not running. Point at doctor instead of a traceback.
        print(f"error: {type(exc).__name__}: {exc}\nRun `forge doctor` to diagnose.",
              file=sys.stderr)
        return EXIT_ENV
    verified = bool(result.get("completion", {}).get("success"))
    print(f"\n[run {result.get('run_id')}] "
          f"{'verified complete' if verified else 'INCOMPLETE — not verified'}")
    return EXIT_OK if verified else EXIT_INCOMPLETE


def cmd_chat(args) -> int:
    forge = _load_forge(args)
    forge.main()
    return EXIT_OK


def cmd_modes(args) -> int:
    import modes
    for m in modes.list_modes():
        print(f"{m['id']:<16} {m['tool_access']:<22} {m['description']}")
    return EXIT_OK


def cmd_mode(args) -> int:
    forge = _load_forge(args)
    try:
        info = forge.set_mode_tool(args.mode_id)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(f"active mode: {info['mode']} ({info['tool_access']})")
    return EXIT_OK


def cmd_runs(args) -> int:
    forge = _load_forge(args)
    rows = forge.recall_runs(limit=args.n)
    if not rows:
        print("no runs recorded yet")
        return EXIT_OK
    for r in rows:
        print(f"{r['run_id'][:8]}  {str(r['final_status']):<11} "
              f"{r['steps_taken']:>3} steps  {str(r['task'])[:60]}")
    return EXIT_OK


def cmd_report(args) -> int:
    forge = _load_forge(args)
    import selfeval
    project_id = forge.get_project_id()
    analysis = selfeval.analyze(project_id, limit=args.n)
    lessons = selfeval.derive_lessons(analysis)
    print(selfeval.format_report(analysis, lessons))
    if args.learn:
        result = selfeval.apply_lessons(project_id, lessons)
        changes = ", ".join(f"{len(v)} {k}" for k, v in result.items() if v)
        print(f"\nMemory updated: {changes or 'nothing to change'}")
    elif lessons:
        print("\nRun again with --learn to store these as project memory.")
    return EXIT_OK


def cmd_selftest(args) -> int:
    """Run the built-in benchmark cases: real tools and sandbox, scripted model."""
    _load_forge(args)
    import contextlib
    import io
    import eval_harness
    with contextlib.redirect_stdout(io.StringIO()):   # run_task is chatty
        results = eval_harness.run_suite(eval_harness.DEFAULT_CASES)
    for r in results:
        print(f"[{'PASS' if r.passed else 'FAIL'}] {r.case_id}: {r.reason}")
    summary = eval_harness.summarize(results)
    print(f"\n{summary['passed']}/{summary['total']} cases passed")
    return EXIT_OK if summary["failed"] == 0 else EXIT_INCOMPLETE


def cmd_jobs_tick(args) -> int:
    forge = _load_forge(args)
    import scheduler
    results = scheduler.tick(forge.get_project_id())
    if not results:
        print("no jobs due")
    for r in results:
        print(f"job {r.get('job_id')}: {r.get('status')}")
    return EXIT_OK


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--home", help="data dir for memory db + run records (default ~/.forge)")
    common.add_argument("--workspace", help="directory the agent may touch (default ./workspace)")
    common.add_argument("--model", help="Ollama model tag (default qwen2.5-coder:3b)")

    p = argparse.ArgumentParser(prog="forge",
                                description="Local-first coding agent that only trusts evidence.")
    sub = p.add_subparsers(dest="command")

    sub.add_parser("version", help="print version").set_defaults(func=cmd_version)
    sub.add_parser("init", parents=[common], help="create workspace and data dir").set_defaults(func=cmd_init)
    sub.add_parser("doctor", parents=[common], help="check the environment").set_defaults(func=cmd_doctor)

    r = sub.add_parser("run", parents=[common], help="run one task")
    r.add_argument("task")
    r.add_argument("--mode", help="personality for this run (also persists)")
    r.add_argument("--max-steps", type=int, default=None)
    r.set_defaults(func=cmd_run)

    sub.add_parser("chat", parents=[common], help="interactive loop").set_defaults(func=cmd_chat)
    sub.add_parser("modes", help="list personalities").set_defaults(func=cmd_modes)

    m = sub.add_parser("mode", parents=[common], help="set active personality")
    m.add_argument("mode_id")
    m.set_defaults(func=cmd_mode)

    rs = sub.add_parser("runs", parents=[common], help="recent runs")
    rs.add_argument("-n", type=int, default=10)
    rs.set_defaults(func=cmd_runs)

    rp = sub.add_parser("report", parents=[common], help="score recent runs, find patterns")
    rp.add_argument("-n", type=int, default=50, help="how many recent runs to analyse")
    rp.add_argument("--learn", action="store_true", help="store derived lessons in project memory")
    rp.set_defaults(func=cmd_report)

    sub.add_parser("selftest", parents=[common], help="run built-in benchmark cases").set_defaults(func=cmd_selftest)

    j = sub.add_parser("jobs", help="scheduled jobs").add_subparsers(dest="jobs_command")
    jt = j.add_parser("tick", parents=[common], help="run due jobs once")
    jt.set_defaults(func=cmd_jobs_tick)

    return p


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return EXIT_USAGE
    try:
        return args.func(args)
    except ModuleNotFoundError as exc:
        # e.g. `requests` absent: say what to install instead of dumping a traceback.
        print(f"error: missing dependency '{exc.name}'. "
              f"Reinstall with `pip install forge-agent` (or `pip install {exc.name}`), "
              f"then run `forge doctor`.", file=sys.stderr)
        return EXIT_ENV


if __name__ == "__main__":
    sys.exit(main())
