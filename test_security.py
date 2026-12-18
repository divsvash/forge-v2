"""
test_security.py — Phase 05 security review, as executable regression tests.

Each test pins a concrete attack from the review (see SECURITY.md). Model
output is untrusted input: every argument a tool receives may be hostile.
"""

import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import forge
import github_tools as gh


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GIT_AUTHOR_NAME": "T", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "T", "GIT_COMMITTER_EMAIL": "t@t"}
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@t"],
                ["git", "config", "user.name", "T"]):
        subprocess.run(cmd, cwd=path, check=True, capture_output=True, env=env)
    (path / "README.md").write_text("x\n")
    subprocess.run(["git", "add", "."], cwd=path, check=True, capture_output=True, env=env)
    subprocess.run(["git", "-c", "commit.gpgsign=false", "commit", "-qm", "init"],
                   cwd=path, check=True, capture_output=True, env=env)
    return path


class TestSymlinkEscape(unittest.TestCase):
    """search_files must not read through a symlink that points outside the workspace."""

    def test_search_files_does_not_follow_symlink_outside_workspace(self):
        with TemporaryDirectory() as outside, TemporaryDirectory() as ws:
            secret = Path(outside) / "secret.txt"
            secret.write_text("TOP_SECRET_TOKEN=abc123\n")
            (Path(ws) / "inside.txt").write_text("nothing here\n")
            (Path(ws) / "link.txt").symlink_to(secret)
            with patch.object(forge, "WORKSPACE", Path(ws)):
                hits = forge.search_files("TOP_SECRET_TOKEN")
        self.assertEqual(hits, [], f"leaked host file via symlink: {hits}")

    def test_search_files_still_finds_real_files(self):
        with TemporaryDirectory() as ws:
            (Path(ws) / "a.py").write_text("needle = 1\n")
            with patch.object(forge, "WORKSPACE", Path(ws)):
                hits = forge.search_files("needle")
        self.assertEqual(len(hits), 1)

    def test_read_file_blocks_symlink_escape(self):
        with TemporaryDirectory() as outside, TemporaryDirectory() as ws:
            secret = Path(outside) / "secret.txt"
            secret.write_text("s3cret")
            (Path(ws) / "link.txt").symlink_to(secret)
            with patch.object(forge, "WORKSPACE", Path(ws)):
                with self.assertRaises(ValueError):
                    forge.read_file("link.txt")


class TestGitOptionInjection(unittest.TestCase):
    """Model-supplied strings must never be parsed by git as options."""

    def setUp(self):
        self._t = TemporaryDirectory()
        self.repo = _init_repo(Path(self._t.name) / "repo")
        self.marker = Path(self._t.name) / "PWNED"

    def tearDown(self):
        self._t.cleanup()

    def test_push_rejects_option_like_remote(self):
        r = gh.git_push(remote=f"--receive-pack=touch {self.marker}", branch="main",
                        repo_path=self.repo)
        self.assertFalse(r.get("pushed"))
        self.assertIn("error", r)
        self.assertFalse(self.marker.exists())

    def test_push_rejects_option_like_branch(self):
        r = gh.git_push(remote="origin", branch="--delete", repo_path=self.repo)
        self.assertFalse(r.get("pushed"))
        self.assertIn("error", r)

    def test_clone_rejects_option_like_url(self):
        dest = Path(self._t.name) / "out"
        r = gh.git_clone(url=f"--upload-pack=touch {self.marker}", dest=str(dest),
                         repo_path=self.repo)
        self.assertFalse(r.get("cloned"))
        self.assertIn("error", r)
        self.assertFalse(self.marker.exists())

    def test_clone_rejects_ext_transport(self):
        dest = Path(self._t.name) / "out2"
        r = gh.git_clone(url=f"ext::sh -c 'touch {self.marker}'", dest=str(dest),
                         repo_path=self.repo)
        self.assertFalse(r.get("cloned"))
        self.assertFalse(self.marker.exists())

    def test_checkout_rejects_option_like_name(self):
        r = gh.git_checkout("--orphan=evil", repo_path=self.repo)
        self.assertIn("error", r)

    def test_log_rejects_option_like_branch(self):
        target = Path(self._t.name) / "should-not-exist"
        r = gh.git_log(repo_path=self.repo, branch=f"--output={target}")   # arbitrary file write
        self.assertIn("error", r[0])
        self.assertFalse(target.exists(), "git log --output wrote a file")

    def test_legitimate_branch_names_still_work(self):
        self.assertNotIn("error", gh.git_checkout("feature/ok-1", create=True, repo_path=self.repo))
        self.assertTrue(gh.git_log(repo_path=self.repo, branch="feature/ok-1"))


class TestGitConfigExecution(unittest.TestCase):
    """
    The workspace is writable by the agent, so .git/hooks and .git/config are
    attacker-controlled. Git run by *Forge on the host* must not execute them.
    """

    def setUp(self):
        self._t = TemporaryDirectory()
        self.repo = _init_repo(Path(self._t.name) / "repo")
        self.marker = Path(self._t.name) / "HOOK_RAN"

    def tearDown(self):
        self._t.cleanup()

    def test_planted_pre_commit_hook_does_not_run_on_git_commit(self):
        hook = self.repo / ".git" / "hooks" / "pre-commit"
        hook.write_text(f"#!/bin/sh\ntouch {self.marker}\n")
        hook.chmod(0o755)
        (self.repo / "f.py").write_text("x=1\n")
        gh.git_add(repo_path=self.repo)
        r = gh.git_commit("c", repo_path=self.repo)
        self.assertTrue(r.get("committed"), r)
        self.assertFalse(self.marker.exists(), "host executed an agent-planted git hook")

    def test_planted_fsmonitor_does_not_run_on_git_status(self):
        subprocess.run(["git", "config", "core.fsmonitor", f"touch {self.marker}; echo"],
                       cwd=self.repo, check=True, capture_output=True)
        gh.git_status(repo_path=self.repo)
        self.assertFalse(self.marker.exists(), "host executed agent-planted core.fsmonitor")

    def test_write_file_refuses_dot_git(self):
        with patch.object(forge, "WORKSPACE", self.repo):
            for target in (".git/hooks/pre-commit", ".git/config", "sub/.git/config"):
                with self.assertRaises(ValueError, msg=target):
                    forge.write_file(target, "x")

    def test_write_file_still_allows_gitignore_and_github_dir(self):
        with patch.object(forge, "WORKSPACE", self.repo):
            forge.write_file(".gitignore", "x\n")
            forge.write_file(".github/workflows/ci.yml", "on: push\n")
        self.assertTrue((self.repo / ".gitignore").exists())
        self.assertTrue((self.repo / ".github" / "workflows" / "ci.yml").exists())


if __name__ == "__main__":
    unittest.main()
