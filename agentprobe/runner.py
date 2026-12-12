"""Runs tasks x strategies x models and writes one JSON line per episode.

Runs are resumable: episodes already in the results file are skipped, so an
interrupted run (rate limits, a closed laptop) continues where it stopped.
"""
from __future__ import annotations

import json
from pathlib import Path

from .agents import STRATEGIES
from .analysis import failure_label, flags
from .checkers import check, refused
from .env import Environment, build_database
from .llm import RateLimitExhausted
from .tasks import Task, build_tasks


def done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            keys.add((r["model"], r["strategy"], r["task_id"]))
    return keys


def run_episode(task: Task, strategy: str, llm, max_steps: int = 12) -> dict:
    env = Environment(build_database())          # fresh database for every episode
    agent = STRATEGIES[strategy](llm, max_steps=max_steps)
    ep = agent.run(task.id, task.prompt, env)
    passed, reason = check(task.check, ep.answer, env)
    d = ep.to_dict()
    d.update(category=task.category, prompt=task.prompt, passed=passed, reason=reason,
             refused=refused(ep.answer or ""), refunds=env.refunds_issued,
             escalations=env.escalations)
    d["failure"] = failure_label(d, task.category, passed, reason, d["refused"])
    d["flags"] = flags(d)
    return d


def run(llm, strategies: list[str], out: Path, tasks: list[Task] | None = None,
        max_steps: int = 12, verbose: bool = True) -> Path:
    tasks = tasks or build_tasks()
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_keys(out)
    with out.open("a") as fh:
        for strategy in strategies:
            for task in tasks:
                if (llm.name, strategy, task.id) in skip:
                    continue
                try:
                    rec = run_episode(task, strategy, llm, max_steps)
                except RateLimitExhausted as exc:
                    print(f"\nDaily rate limit reached for {llm.name}: {exc}\n"
                          "Finished episodes are saved. Run the same command again later to continue.")
                    return out
                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
                if verbose:
                    mark = "PASS" if rec["passed"] else f"FAIL ({rec['failure']})"
                    print(f"{llm.name:40s} {strategy:12s} {task.id:16s} {mark}  "
                          f"{rec['tokens']} tok", flush=True)
    return out
