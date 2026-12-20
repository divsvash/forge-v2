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
| Modes | A mode's tool whitelist (`researcher`, `growth`, `github_operator`) is enforced when a tool is about to run: a call outside it fails and is recorded as a failed tool call. (Before Piece 12 this was **not** enforced: it was only a label, and the earlier version of this row claiming otherwise was wrong. The system prompt still documents every tool, so a model may waste a step on a blocked one.) |
| Web access (`fetch_url`, `web_search`) | http/https only; hostnames must resolve to public addresses (loopback, private, link-local/cloud-metadata, CGNAT, multicast, mapped/NAT64/6to4/Teredo IPv6 refused); every redirect hop re-validated; the actual peer address re-checked at connect time (DNS rebinding) when no proxy is in use; 2 MB / 15 s limits; text content types only. Private hosts only via the human-set `FORGE_WEB_ALLOW_HOSTS`. |
| Untrusted content | All page- and search-derived text is returned in one delimited block labelled as data, not instructions. Delimiter look-alikes are neutralised; script/style/comments/hidden elements and nav/footer are dropped; zero-width, bidi and Unicode tag characters are stripped. |
| Taint | After a run reads untrusted web content it may only use read-only tools, plus `remember(kind="assumption")`. No writes, commands, git, scheduling or mode changes for the rest of that run. Default `FORGE_WEB_TAINT_POLICY=restrict`; `allow` is a deliberate human opt-in; any other value means restrict. |
| Fetch provenance | `fetch_url` can only open URLs the user typed in the task, or that a search result or an anchor link in an earlier page of the same run showed. The model cannot construct a URL, so a page or file cannot make it send data to `https://evil.example/?d=<secret>`. Always on. |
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

## Piece 12 review: findings (fixed, each pinned by tests)

6. **Mode tool whitelists were never enforced (high).** `allowed_tools` was
   only used to print "N tools (restricted)". A `researcher` run could call
   `write_file` or `run_command`. Now enforced at dispatch
   (`test_toolpolicy.py`). The Phase 05 version of this file overstated the
   protection; this corrects it.
7. **Provenance harvested from page text (high, caught in development).** The
   first design allowed any URL printed in a fetched page, so a hostile page
   could make its own exfiltration URL fetchable, and could imitate the link
   list format. Allowed URLs now come only from parsed anchors and search
   results (a harness-only field the model never sees).
8. **Substring completion rules fire on web wording.** "search" demanded
   *file*-search evidence and "latest" demanded test execution, so web tasks
   could never verify. Web requests now use word-boundary matching and need
   fetched page content; snippets alone never count.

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
- **Prompt injection is mitigated, not solved.** Fencing and cleaning web
  text helps, and a 3B model will still sometimes follow instructions it
  reads. What actually limits the damage is structural: taint (no writes or
  commands after reading the web), the mode whitelist, and fetch provenance.
  Taint is per run and does not cover `remember(kind="assumption")`, so a page
  could still plant a false assumption that later runs recall. Review
  `forge report` and project memory if you research untrusted sources.
- **A page can leak a few bits through link choice.** Provenance lets the model
  open any link a page offers (up to 25), so a hostile page could in theory
  encode data in *which* link a cooperating model picks. It cannot make the
  model send arbitrary data.
- **Search queries go to your search provider** (DuckDuckGo, or your SearXNG
  instance and whatever it queries). Don't put secrets in research tasks.
- **With an HTTP(S) proxy configured, Forge can't see the real peer address**,
  so the connect-time anti-rebinding check is off; the hostname is still
  validated before the request. The proxy is then your network boundary.
- **DuckDuckGo fallback is scraping.** It can be bot-checked or change markup;
  the parser was written against saved markup, not verified live. Use SearXNG
  (`FORGE_SEARXNG_URL`) for dependable search.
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
