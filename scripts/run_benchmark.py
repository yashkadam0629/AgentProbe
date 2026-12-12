"""Run the AgentProbe benchmark against real models.

    export GROQ_API_KEY=...
    python scripts/run_benchmark.py --models llama-3.3-70b-versatile llama-3.1-8b-instant \
        --strategies react plan_execute reflect

Results are appended to results/episodes.jsonl; re-running skips finished episodes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.llm import OpenAICompatibleLLM  # noqa: E402
from agentprobe.runner import run  # noqa: E402
from agentprobe.tasks import build_tasks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="groq")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--strategies", nargs="+", default=["react", "plan_execute", "reflect"])
    ap.add_argument("--tasks", nargs="*", help="only these task ids")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "results" / "episodes.jsonl"))
    a = ap.parse_args()

    tasks = build_tasks()
    if a.tasks:
        tasks = [t for t in tasks if t.id in set(a.tasks)]
    for model in a.models:
        try:
            llm = OpenAICompatibleLLM(model, a.provider, cache_path=ROOT / "results" / "llm_cache.sqlite")
            run(llm, a.strategies, Path(a.out), tasks, a.max_steps)
        except Exception as exc:  # noqa: BLE001  (bad model name, auth error, network)
            print(f"\n[{model}] stopped: {type(exc).__name__}: {str(exc)[:300]}\n")


if __name__ == "__main__":
    main()
