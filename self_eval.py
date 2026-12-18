"""
selfeval.py — Forge evaluates its own past runs and learns from them.

Phase 05+ ("self-evaluation and learning loop"). eval_harness.py answers
"is candidate code better than baseline code?" on scripted cases. This
module answers a different question: "how is Forge actually doing on real
tasks in this project, and what keeps going wrong?"

The same rule as the rest of Forge applies: no model judges the model.
Everything here is computed from the recorded evidence of each run (its
final status, tool-call outcomes, stall flag), so a score can be
reproduced and argued with.

Pipeline
--------
  score_run      one run dict -> RunScore (0-100, with explicit flags)
  analyze        a project's recent runs -> aggregate stats, per-tool error
                 rates, most common errors, score trend
  derive_lessons stats -> a few short, rule-based Lessons (only when the
                 sample is big enough to mean something)
  apply_lessons  Lessons -> project memory as *assumptions* (never facts:
                 they are statistical inferences), superseded when the
                 wording changes and retired when the problem stops showing
                 up. Existing run_task() already injects recent memory into
                 each run, which is how a lesson actually reaches the model.

Scoring (documented so it can be disputed)
------------------------------------------
  60  verified complete (final_status == "complete")
  20  x (1 - tool error ratio)
  10  x (1 - redundant-call ratio)
  10  no stall and no run-level error
A run that did not verify can score at most 40: efficiency never makes up
for not finishing.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import memory

LESSON_SOURCE = "forge-selfeval"
LESSON_PREFIX = "LESSON["
_SAFE_TOOL_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
MAX_LESSONS = 3   # recall() injects only the most recent ~10 entries; don't crowd out real memory


# ---------------------------------------------------------------------------
# Scoring one run
# ---------------------------------------------------------------------------

@dataclass
class RunScore:
    run_id: str
    task: str
    verified: bool
    steps: int
    tool_calls: int
    failed_calls: int
    redundant_calls: int
    stalled: bool
    errored: bool
    score: int
    flags: list = field(default_factory=list)


def score_run(run: dict) -> RunScore:
    calls = run.get("tool_calls") or []
    n = len(calls)
    failed = sum(1 for c in calls if c.get("status") == "error")
    redundant = sum(1 for c in calls if c.get("redundant"))
    verified = run.get("final_status") == "complete"
    stalled = bool(run.get("stalled"))
    errored = bool(run.get("error")) or run.get("final_status") == "error"

    error_ratio = failed / n if n else 0.0
    redundant_ratio = redundant / n if n else 0.0

    score = 0.0
    score += 60 if verified else 0
    score += 20 * (1 - error_ratio)
    score += 10 * (1 - redundant_ratio)
    score += 10 if not (stalled or errored) else 0

    flags = []
    if not verified:
        flags.append("unverified")
    if stalled:
        flags.append("stalled")
    if errored:
        flags.append("run_error")
    if failed:
        flags.append(f"tool_errors:{failed}")
    if redundant:
        flags.append(f"redundant:{redundant}")

    return RunScore(
        run_id=run.get("run_id", ""), task=run.get("task", ""), verified=verified,
        steps=int(run.get("steps_taken") or 0), tool_calls=n, failed_calls=failed,
        redundant_calls=redundant, stalled=stalled, errored=errored,
        score=int(round(score)), flags=flags,
    )


# ---------------------------------------------------------------------------
# Aggregate analysis
# ---------------------------------------------------------------------------

def _normalize_error(message: str) -> str:
    """Collapse the parts of an error that vary per call so identical
    failures group together: numbers, quoted names, long paths."""
    msg = (message or "").strip().splitlines()[0] if message else ""
    msg = re.sub(r"'[^']*'|\"[^\"]*\"", "'…'", msg)
    msg = re.sub(r"(?:/[\w.\-]+){2,}", "<path>", msg)
    msg = re.sub(r"\d+", "N", msg)
    return msg[:90]


def analyze(project_id: int, limit: int = 50, db_path: Optional[Path] = None) -> dict:
    """Aggregate the project's most recent finished runs."""
    summaries = [s for s in memory.list_runs(project_id, limit=limit, db_path=db_path)
                 if s.final_status in ("complete", "incomplete", "error")]
    runs = [memory.get_run(s.run_id, db_path=db_path) for s in summaries]
    runs = [r for r in runs if r]
    runs.sort(key=lambda r: r.get("started_at") or 0)   # oldest -> newest
    scores = [score_run(r) for r in runs]

    n = len(scores)
    tool_stats: dict = {}
    errors: dict = {}
    for r in runs:
        for c in r.get("tool_calls") or []:
            t = tool_stats.setdefault(c.get("tool", "?"), {"calls": 0, "errors": 0})
            t["calls"] += 1
            if c.get("status") == "error":
                t["errors"] += 1
                errors.setdefault(c.get("tool", "?"), Counter())[_normalize_error(c.get("error"))] += 1
    for name, t in tool_stats.items():
        t["error_rate"] = t["errors"] / t["calls"] if t["calls"] else 0.0
        t["top_error"] = errors[name].most_common(1)[0][0] if name in errors else None

    trend = None
    if n >= 6:
        half = n // 2
        older = sum(s.score for s in scores[:half]) / half
        newer = sum(s.score for s in scores[half:]) / (n - half)
        trend = round(newer - older, 1)   # positive = improving

    return {
        "runs": n,
        "verified_rate": (sum(s.verified for s in scores) / n) if n else 0.0,
        "stall_rate": (sum(s.stalled for s in scores) / n) if n else 0.0,
        "avg_score": round(sum(s.score for s in scores) / n, 1) if n else 0.0,
        "avg_steps": round(sum(s.steps for s in scores) / n, 1) if n else 0.0,
        "score_trend": trend,
        "tool_stats": tool_stats,
        "scores": scores,
    }


# ---------------------------------------------------------------------------
# Lessons
# ---------------------------------------------------------------------------

@dataclass
class Lesson:
    key: str
    text: str
    severity: float   # 0..1, used to pick the few worth keeping

    @property
    def content(self) -> str:
        return f"{LESSON_PREFIX}{self.key}]: {self.text}"


def _pct(rate: float) -> str:
    """Round to the nearest 10% so a lesson's wording doesn't change on every new run."""
    return f"{int(round(rate * 10)) * 10}%"


def derive_lessons(
    analysis: dict, *, min_runs: int = 5, min_calls: int = 5,
    tool_error_threshold: float = 0.4, stall_threshold: float = 0.3,
    unverified_threshold: float = 0.5,
) -> list[Lesson]:
    """Rule-based and conservative: no lesson unless the sample is large enough."""
    if analysis["runs"] < min_runs:
        return []
    lessons: list[Lesson] = []

    for tool, t in analysis["tool_stats"].items():
        # Lessons are injected into every future prompt, so they may contain
        # ONLY Forge-authored text. Tool names are recorded from model output
        # (e.g. "Unknown tool: <anything>") and error messages can carry
        # attacker-controlled content from files/command output; neither may
        # be copied into memory. Errors stay visible to the human in the report.
        if not _SAFE_TOOL_NAME.match(tool):
            continue
        if t["calls"] >= min_calls and t["error_rate"] >= tool_error_threshold:
            lessons.append(Lesson(
                key=f"tool_errors:{tool}",
                text=(f"Calls to {tool} have failed about {_pct(t['error_rate'])} of the time "
                      "recently. Check its arguments carefully before calling it."),
                severity=t["error_rate"],
            ))

    if analysis["stall_rate"] >= stall_threshold:
        lessons.append(Lesson(
            key="stalls",
            text=(f"About {_pct(analysis['stall_rate'])} of recent runs stalled with no new "
                  "evidence. Don't repeat a tool call that already returned; try a different "
                  "tool or give the final answer."),
            severity=analysis["stall_rate"],
        ))

    unverified = 1 - analysis["verified_rate"]
    if unverified >= unverified_threshold:
        lessons.append(Lesson(
            key="unverified",
            text=(f"About {_pct(unverified)} of recent runs ended without verified completion. "
                  "Gather the required evidence (read the file, run the test) before answering."),
            severity=unverified,
        ))

    lessons.sort(key=lambda l: (-l.severity, l.key))
    return lessons


def _active_lessons(project_id: int, db_path: Optional[Path]) -> dict:
    out = {}
    for e in memory.recall(project_id, kind="assumption", db_path=db_path):
        if e.source == LESSON_SOURCE and e.content.startswith(LESSON_PREFIX):
            key = e.content[len(LESSON_PREFIX):e.content.index("]")]
            out[key] = e
    return out


def apply_lessons(project_id: int, lessons: list[Lesson],
                  db_path: Optional[Path] = None) -> dict:
    """
    Reconcile lessons with memory. Wording change -> supersede (history kept);
    problem no longer observed -> retire; unchanged -> untouched. Stored as
    'assumption': a statistic about past runs is not a verified fact.
    """
    wanted = {l.key: l for l in lessons[:MAX_LESSONS]}
    existing = _active_lessons(project_id, db_path)
    added, updated, retired, unchanged = [], [], [], []

    for key, lesson in wanted.items():
        if key not in existing:
            memory.remember(project_id, "assumption", lesson.content,
                            source=LESSON_SOURCE, db_path=db_path)
            added.append(key)
        elif existing[key].content != lesson.content:
            memory.supersede(existing[key].id, lesson.content,
                             source=LESSON_SOURCE, db_path=db_path)
            updated.append(key)
        else:
            unchanged.append(key)

    for key, entry in existing.items():
        if key not in wanted:
            memory.retire(entry.id, db_path=db_path)
            retired.append(key)

    return {"added": added, "updated": updated, "retired": retired, "unchanged": unchanged}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def format_report(analysis: dict, lessons: Optional[list] = None) -> str:
    if analysis["runs"] == 0:
        return "No finished runs yet — nothing to evaluate."
    lines = [
        f"Runs analysed:   {analysis['runs']}",
        f"Verified:        {analysis['verified_rate']:.0%}",
        f"Stalled:         {analysis['stall_rate']:.0%}",
        f"Average score:   {analysis['avg_score']}/100",
        f"Average steps:   {analysis['avg_steps']}",
    ]
    if analysis["score_trend"] is not None:
        t = analysis["score_trend"]
        word = "improving" if t > 0 else "declining" if t < 0 else "flat"
        lines.append(f"Trend:           {t:+.1f} points, newer half vs older half ({word})")

    noisy = sorted(((n, t) for n, t in analysis["tool_stats"].items() if t["errors"]),
                   key=lambda x: -x[1]["error_rate"])
    if noisy:
        lines += ["", "Tools with errors:"]
        for name, t in noisy:
            top = f"  e.g. {t['top_error']}" if t["top_error"] else ""
            lines.append(f"  {name:<24} {t['errors']}/{t['calls']} failed ({t['error_rate']:.0%}){top}")

    if lessons is not None:
        lines += ["", "Lessons derived:" if lessons else "No lessons: sample too small or nothing stands out."]
        lines += [f"  - {l.text}" for l in lessons[:MAX_LESSONS]]
    return "\n".join(lines)
