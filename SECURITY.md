# Security

Forge runs a language model's output as actions on your machine. This file
says what is enforced, what was found and fixed in the Phase 05 review, and
what is **not** protected. Read the last section before pointing Forge at a
repository you don't trust.

## Threat model

Everything the model emits is untrusted input: tool names, arguments, file
paths, git refs, URLs, shell commands. The model can also be steered by
*content it reads* (a README, an issue, a comment in a file), so "the user
asked for it" is not a safe assumption about any individual tool call.

Trusted: you, your Ollama server, the Forge source, the files in
`FORGE_HOME`. Untrusted: model output, and anything in the workspace the
model did not get from you.

## What is enforced

| Layer | Guarantee |
|---|---|
| File tools (`read_file`, `write_file`, `apply_change_with_test`) | Paths are resolved (symlinks followed) and must stay inside the workspace. |
| `.git` write guard | `write_file` and `apply_change_with_test` refuse any path inside a `.git` directory, including via symlink. |
| `search_files` | Skips any file whose resolved path leaves the workspace. |
| `run_command` + Docker | `--network none`, memory/pids/cpu caps, no-new-privileges, auto-removed. |
| `run_command` without Docker | Scrubbed environment (credentials stripped), timeouts, output caps, rlimits. **Not isolation.** Every result records which backend ran. |
| Git tools | Every git call runs with `core.hooksPath=/dev/null`, `core.fsmonitor=false`, `GIT_ALLOW_PROTOCOL=https:http:ssh:git:file`, `GIT_TERMINAL_PROMPT=0`. Refs, remotes and URLs that start with `-`, contain whitespace/control characters, or use `ext::`-style transports are rejected before git sees them. |
| Modes | `researcher`, `growth` and `github_operator` expose a tool whitelist; tools outside it are not shown to the model. |
| Completion | A task is only reported complete when the required evidence exists. |
| Learned lessons (`forge report --learn`) | Lessons are injected into future prompts, so they are built only from Forge-authored templates plus a tool name that matches `[a-z][a-z0-9_]{0,39}`. Tool error text and unrecognised tool names are never written to memory, so a hostile file cannot plant persistent instructions through the learning loop. |

## Phase 05 review: findings (all fixed, each pinned by a test in `test_security.py`)

1. **`search_files` followed symlinks (high).** `run_command` could create
   `ln -s /etc/passwd x`, and `search_files` (which runs on the host, not in
   the container) would read it and return matching lines. Now skips any file
   resolving outside the workspace.
2. **Agent-planted git hooks ran on the host (high).** `write_file` could
   create `.git/hooks/pre-commit`; the next `git_commit` executed it outside
   the sandbox. Fixed twice over: hooks are disabled for all git calls, and
   writes into `.git` are refused.
3. **Agent-planted `core.fsmonitor` ran on `git status` (high).** Same class
   as above, via `.git/config`. Disabled per call; `.git` writes refused.
4. **Option injection in git arguments (high).** A model-chosen value such as
   `--receive-pack=<cmd>` (remote), `--upload-pack=<cmd>` (clone URL) or
   `--output=<path>` (log branch) is command execution or an arbitrary file
   write. `git log --output=...` was confirmed to write a file before the fix.
   All model-supplied refs/remotes/URLs are validated; `--` separators added.
5. **`ext::` transport via clone URL (high, mitigated by git defaults too).**
   Blocked by explicit rejection and by `GIT_ALLOW_PROTOCOL`.

## Residual risks (not fixed — know these)

- **Without Docker there is no isolation.** The restricted local backend
  limits time, memory and environment, but `run_command` still runs as your
  user with your filesystem and network. `forge doctor` warns when this is the
  case. Use Docker for anything beyond your own trusted code.
- **Other `.git/config` keys.** The `.git` write guard covers Forge's own file
  tools, but a `run_command` inside a bind-mounted workspace can still edit
  `.git/config`. Keys such as `core.sshCommand`, `credential.helper`,
  `url.<x>.insteadOf`, or an `alias` can then run commands when Forge later
  calls `git_push`/`git_clone` on the host. Hooks and fsmonitor are neutralised;
  these are not. Treat `github_operator` mode as **trusted-workspace only**.
- **Prompt injection through file contents.** A file the model reads can tell
  it to call tools. Mode whitelists and the evidence rules limit the damage;
  they do not eliminate it. For repositories you didn't write, use
  `researcher` mode (read-only tools).
- **`push` and `create_pull_request` use your credentials** (`gh auth`,
  `GITHUB_TOKEN`, your git credential helper). A compromised run can push to
  anything those credentials can. Use a fine-grained token scoped to one repo.
- **Data leaves your machine if `OLLAMA_HOST` points to a remote server.**
  Prompts, file contents and tool results are sent to it.
- **`forge_memory.db` and `runs/*.json` are plaintext** and contain task
  prompts, file contents and command output. They live in `FORGE_HOME`
  (default `~/.forge`); keep that directory private.
- **Scheduled jobs run unattended** with the same permissions as interactive
  runs. Review what you schedule (`list_jobs`).

## Reporting a vulnerability

Please open a private security advisory on the GitHub repository
(`divsvash/forge` → Security → Report a vulnerability) rather than a public
issue.
