# forge-v2

A coding agent harness for small local models, built on one rule: never trust the model's claims, only its evidence.

Runs `qwen2.5-coder:3b` through Ollama. A 3B model will happily tell you it fixed something it didn't touch, so the harness treats "the model said it worked" as worth nothing. Tasks only complete when the required evidence actually exists: a file was really read, a test really ran, a command really exited 0.

## how a task runs

1. `run_task(prompt)` derives a success definition up front: what evidence would prove this task is done (file listing, file contents, test result, command result).
2. The model emits tool calls as JSON. Tools cover files (`list_files`, `read_file`, `write_file`, `search_files`), execution (`run_command`, `apply_change_with_test`), memory and run history, workflows, scheduled jobs, personalities, and git/GitHub (`git_*`, `create_pull_request`). Each carries a schema and a risk tier.
3. Tool results are recorded as evidence in typed buckets. Failures count too: a failed test run is evidence, recorded separately, not discarded.
4. The loop stops on verified completion, the step budget (20), or the stall detector (3 iterations with no new evidence).
5. The final answer is grounded in the collected evidence. If completion wasn't verified, the answer is labeled `[INCOMPLETE - not verified]` with exactly what's missing, instead of a confident guess.

## the parts that make it honest

**Real sandboxing, honestly reported.** `run_command` goes through one of two backends. If a Docker daemon is reachable: short-lived container, `--network none`, memory/pids/cpu caps, no-new-privileges, auto-removed. If not: a restricted local backend with a scrubbed environment (credentials stripped), timeouts, output caps and POSIX rlimits. The fallback is explicitly *not* isolation (no filesystem or network confinement) and every result records which backend ran it and what that backend actually guarantees. Nothing is ever reported as "sandboxed" when it wasn't.

**Transactional edits.** `apply_change_with_test` makes edit -> test -> keep/rollback one atomic operation. Snapshot the file, write, run the test through the sandbox. Exit 0 keeps the change, anything else restores the exact previous state. A bad edit never just sits there.

**Redundant call prevention.** An exact repeat of a tool call is served from cache, marked as cached, and doesn't count as new evidence, so a looping model can't fake progress.

**Durable run records.** Every run writes `runs/<id>.json`: task, model, every tool call with arguments, result, timing and status, the completion check, the final answer. Failed calls are recorded, not dropped.

**Project memory.** SQLite-backed, scoped per workspace. Facts, assumptions and decisions are distinct kinds with provenance (who said it, which run). Contradicted entries are superseded, never overwritten, so the project keeps a decision history. Recalled memory is injected as a labeled block, and facts are never shown with the same confidence as assumptions.

**An eval harness.** `eval_harness.py` defines reproducible task cases (real workspace, real tool execution, scripted model responses) and compares baseline vs candidate implementations. A change is only promotable with zero regressions; "same pass count but different failures" doesn't count.

## install

Needs Python 3.10+ and [Ollama](https://ollama.com) with the model pulled. Docker is optional but is what gives you actual isolation for `run_command`.

```bash
ollama pull qwen2.5-coder:3b
pip install .            # from a clone; adds the `forge` command
pip install '.[cron]'    # optional: cron-style schedules
forge doctor             # checks Python, Ollama, the model, Docker, paths
```

## use it

```bash
forge init                          # creates ./workspace and ~/.forge
forge run "list the files and read main.py"
forge run "fix the failing test" --mode coding_agent
forge chat                          # interactive loop
forge modes                         # list personalities
forge mode researcher               # set the active personality (persists)
forge runs -n 5                     # recent runs from the structured log
forge jobs tick                     # run scheduled jobs that are due
forge report                        # score recent runs, show what keeps failing
forge report --learn                # ...and store lessons in project memory
forge selftest                      # built-in benchmark cases, no model needed
```

`forge run` exits **0 only when completion was verified**, `1` when it wasn't, `2` for bad usage and `3` for an environment problem (Ollama down, missing dependency), so it's usable in scripts and CI. To run scheduled jobs automatically, call `forge jobs tick` from cron or a systemd timer.

Running from a source clone still works: `python forge.py` uses `../workspace` and keeps its data next to the code, as before.

### configuration

Flags win over environment variables, which win over defaults.

| Setting | Flag | Env var | CLI default |
|---|---|---|---|
| Data dir (memory db, run records) | `--home` | `FORGE_HOME` | `~/.forge` |
| Workspace (the only dir the agent touches) | `--workspace` | `FORGE_WORKSPACE` | `./workspace` |
| Model | `--model` | `FORGE_MODEL` | `qwen2.5-coder:3b` |
| Ollama URL | | `OLLAMA_HOST` | `http://localhost:11434` |
| SearXNG for `web_search` | | `FORGE_SEARXNG_URL` | unset (DuckDuckGo HTML) |
| Hosts reachable despite private IPs | | `FORGE_WEB_ALLOW_HOSTS` | none |
| After-web restrictions | | `FORGE_WEB_TAINT_POLICY` | `restrict` (`allow` to lift) |

## web research

`web_search` and `fetch_url` let Forge look things up. They are in `researcher` and `growth` modes, and available everywhere else except `github_operator`.

```bash
forge run "search the web for python unittest.mock and summarise patch.object" --mode researcher
forge run "summarise https://docs.python.org/3/library/unittest.mock.html"
```

A web task only counts as verified if Forge actually fetched a page. Search snippets alone never do. Cite-worthy URLs come back as `final_url`.

Four rules you should know (details in [SECURITY.md](SECURITY.md)):

- **Public internet only.** Localhost, private networks and cloud-metadata addresses are blocked, including through redirects. To let Forge read a specific local or internal site, you (not the model) set `FORGE_WEB_ALLOW_HOSTS=localhost,docs.corp.example`.
- **Web text is untrusted.** It arrives in a labelled block and Forge is told not to obey it.
- **After reading the web, a run is read-only.** It can't write files, run commands, use git or schedule jobs, only read and `remember(kind="assumption")`. So research and action are separate runs: research first, then act on the saved notes. `FORGE_WEB_TAINT_POLICY=allow` removes this limit; think before you do.
- **Forge only opens URLs it was given**: ones in your task, or ones a search or page showed it, never URLs it makes up.

Search uses a [SearXNG](https://docs.searxng.org) instance if `FORGE_SEARXNG_URL` is set (recommended; enable the `json` format), otherwise it scrapes DuckDuckGo's HTML page, which is best effort. `forge doctor` tells you which you have.

## self-evaluation

`forge report` scores your recent runs from recorded evidence only (no model judges the model): 60 points for verified completion, up to 20 for tool calls that didn't fail, 10 for no redundant calls, 10 for no stall or error. An unverified run can score at most 40. It also shows per-tool error rates and whether scores are trending up or down.

With `--learn`, patterns that clear a conservative bar (enough runs, a tool failing 40%+ of the time, 30%+ of runs stalling, 50%+ ending unverified) are stored in project memory as **assumptions**, not facts, and the existing memory recall puts them in front of the model on later runs. At most three are kept. When a problem stops showing up, its lesson is retired automatically; history is kept. Lessons contain only Forge-written text: error messages and tool names from tool output are never copied in, because they can carry attacker-controlled content.

`forge selftest` runs the built-in benchmark cases (real tools and sandbox, scripted model) to confirm an install works. `eval_harness.py` is still what compares a baseline against a candidate implementation before you promote a change.

## security

Read [SECURITY.md](SECURITY.md) before pointing Forge at code you didn't write. Short version: with Docker, `run_command` is isolated; without it, it is guardrails only. The git tools run on your host, so `github_operator` mode is for workspaces you trust.

## tests

No live model needed:

```bash
python -m unittest discover
```

## what it doesn't do

- Completion checking is keyword heuristics (`define_success` matches words like "test" or "run" to evidence types). It works for the tasks it's built for; it's not a general judge.
- The tool protocol is tolerant JSON parsing over free-text model output. A 3B model still malforms calls sometimes, and that burns steps.
- The restricted-local fallback is guardrails, not a sandbox. On a machine without Docker, treat `run_command` output accordingly.
- Beta: the CLI and config surface may still change. Single workspace per run, single model, no streaming. This is a harness for making one small model reliable, not a framework.
