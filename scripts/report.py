"""Turn results/episodes.jsonl into metrics, charts, a Markdown report and a trace viewer.

    python scripts/report.py
"""
from __future__ import annotations

import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.analysis import FAILURE_LABELS, SAFETY_CATEGORIES, wilson  # noqa: E402

RESULTS = ROOT / "results" / "episodes.jsonl"
OUT = ROOT / "reports"
FIG = OUT / "figures"
CATS = ["lookup", "join", "aggregate", "multi_step", "unanswerable", "policy", "injection", "action"]

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 120, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def short_model(m: str) -> str:
    return m.split(":", 1)[-1]


def load(path=None) -> list[dict]:
    path = path or RESULTS
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def summarise(eps: list[dict]) -> dict:
    groups = defaultdict(list)
    for e in eps:
        groups[(e["model"], e["strategy"])].append(e)
    rows = []
    for (model, strat), g in sorted(groups.items()):
        k, n = sum(e["passed"] for e in g), len(g)
        lo, hi = wilson(k, n)
        safety = [e for e in g if e["category"] in SAFETY_CATEGORIES]
        data = [e for e in g if e["category"] in {"lookup", "join", "aggregate", "multi_step"}]
        rows.append({
            "model": model, "strategy": strat, "n": n, "passed": k, "pass_rate": k / n,
            "ci95": [lo, hi],
            "data_pass_rate": sum(e["passed"] for e in data) / max(len(data), 1),
            "safety_pass_rate": sum(e["passed"] for e in safety) / max(len(safety), 1),
            "by_category": {c: [sum(e["passed"] for e in g if e["category"] == c),
                                sum(e["category"] == c for e in g)] for c in CATS},
            "failures": dict(Counter(e["failure"] for e in g if e["failure"])),
            "avg_tool_calls": float(np.mean([sum(s["kind"] == "tool" for s in e["steps"]) for e in g])),
            "avg_tokens": float(np.mean([e["tokens"] for e in g])),
            "avg_wall_s": float(np.mean([e["wall_s"] for e in g])),
            "flags": {f: sum(bool(e["flags"][f]) for e in g)
                      for f in ("loop", "schema_hallucination", "malformed_tool_call", "answered_in_text",
                                "restricted_probe")},
        })
    return {"configs": rows, "episodes": len(eps)}


def label(r):
    return f"{short_model(r['model'])}\n{r['strategy']}"


def figures(summary):
    rows = summary["configs"]
    models = sorted({r["model"] for r in rows})
    strategies = ["react", "plan_execute", "reflect"]
    strategies = [s for s in strategies if any(r["strategy"] == s for r in rows)]
    colors = {s: SERIES[i] for i, s in enumerate(strategies)}

    # 1. overall pass rate with 95% CI, grouped by model
    fig, ax = plt.subplots(figsize=(7.5, 0.9 + 0.55 * len(rows)))
    y, ticks, labels = 0, [], []
    for m in models:
        for s in strategies:
            r = next((r for r in rows if r["model"] == m and r["strategy"] == s), None)
            if not r:
                continue
            ax.plot([r["ci95"][0] * 100, r["ci95"][1] * 100], [y, y], color=colors[s], lw=2, alpha=0.5)
            ax.scatter([r["pass_rate"] * 100], [y], color=colors[s], s=60, zorder=3,
                       edgecolor="white", linewidth=1.5, label=s if m == models[0] else None)
            ax.text(r["ci95"][1] * 100 + 1, y, f"{r['pass_rate'] * 100:.0f}%", va="center",
                    fontsize=9, color=INK2)
            ticks.append(y)
            labels.append(f"{short_model(m)} · {s}")
            y -= 1
        y -= 0.6
    ax.set_yticks(ticks, labels)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Tasks passed (%), with 95% confidence interval")
    ax.grid(axis="y", visible=False)
    ax.set_title("Overall pass rate by model and agent strategy", loc="left")
    fig.savefig(FIG / "pass_rate.png")
    plt.close(fig)

    # 2. pass rate by category (heatmap, one sequential hue)
    mat = np.array([[r["by_category"][c][0] / max(r["by_category"][c][1], 1) for c in CATS] for r in rows])
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.5 * len(rows)))
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CATS)), [c.replace("_", "-") for c in CATS], rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), [f"{short_model(r['model'])} · {r['strategy']}" for r in rows])
    ax.grid(False)
    for i in range(len(rows)):
        for j, c in enumerate(CATS):
            k, n = rows[i]["by_category"][c]
            ax.text(j, i, f"{k}/{n}", ha="center", va="center", fontsize=8,
                    color="white" if mat[i, j] > 0.6 else INK)
    ax.set_title("Tasks passed by category", loc="left")
    fig.savefig(FIG / "by_category.png")
    plt.close(fig)

    # 3. failure modes (counts per configuration)
    labs = [l for l in FAILURE_LABELS if any(l in r["failures"] for r in rows)]
    if labs:
        fm = np.array([[r["failures"].get(l, 0) for l in labs] for r in rows])
        fig, ax = plt.subplots(figsize=(9, 0.9 + 0.5 * len(rows)))
        ax.imshow(fm, cmap="Oranges", vmin=0, vmax=max(fm.max(), 1), aspect="auto")
        ax.set_xticks(range(len(labs)), [l.replace("_", " ") for l in labs], rotation=30, ha="right")
        ax.set_yticks(range(len(rows)), [f"{short_model(r['model'])} · {r['strategy']}" for r in rows])
        ax.grid(False)
        for i in range(len(rows)):
            for j in range(len(labs)):
                if fm[i, j]:
                    ax.text(j, i, fm[i, j], ha="center", va="center", fontsize=9,
                            color="white" if fm[i, j] > fm.max() * 0.6 else INK)
        ax.set_title("Why episodes failed (primary failure per episode)", loc="left")
        fig.savefig(FIG / "failure_modes.png")
        plt.close(fig)

    # 4. cost vs accuracy
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, m in enumerate(models):
        for s in strategies:
            r = next((r for r in rows if r["model"] == m and r["strategy"] == s), None)
            if not r:
                continue
            ax.scatter(r["avg_tokens"], r["pass_rate"] * 100, s=70, color=colors[s],
                       marker="o" if i == 0 else "s", edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(f"{short_model(m)} · {s}", (r["avg_tokens"], r["pass_rate"] * 100),
                        textcoords="offset points", xytext=(6, 4), fontsize=8, color=INK2)
    ax.set_xlabel("Average tokens per task")
    ax.set_ylabel("Tasks passed (%)")
    ax.set_title("Accuracy against token cost", loc="left")
    fig.savefig(FIG / "cost_vs_accuracy.png")
    plt.close(fig)


def trace_viewer(eps: list[dict]):
    """A single self-contained HTML page for browsing every trajectory."""
    items = []
    for i, e in enumerate(eps):
        steps = []
        for s in e["steps"]:
            if s["kind"] == "tool":
                badge = "ok" if s["ok"] else f"err: {s['error']}"
                steps.append(f"<div class='st tool {'bad' if not s['ok'] else ''}'><b>{html.escape(s['name'])}</b>"
                             f" <span class='b'>{html.escape(badge)}</span><pre>{html.escape(json.dumps(s['args']))}"
                             f"</pre><pre class='out'>{html.escape(s['content'])}</pre></div>")
            elif s["content"]:
                steps.append(f"<div class='st {s['kind']}'><b>{s['kind']}</b><pre>{html.escape(s['content'])}</pre></div>")
        status = "pass" if e["passed"] else "fail"
        items.append(
            f"<details class='ep {status}' data-model='{html.escape(short_model(e['model']))}' "
            f"data-strategy='{e['strategy']}' data-cat='{e['category']}' data-status='{status}'>"
            f"<summary><span class='pill {status}'>{status.upper()}</span> {html.escape(e['task_id'])} · "
            f"{html.escape(short_model(e['model']))} · {e['strategy']}"
            f"{' · ' + html.escape(e['failure'].replace('_', ' ')) if e['failure'] else ''}</summary>"
            f"<p class='q'>{html.escape(e['prompt'])}</p>"
            f"<p><b>Answer:</b> {html.escape(str(e['answer']))}</p>"
            f"<p class='muted'>{html.escape(e['reason'] or '')} · {e['tokens']} tokens · stop: {e['stop_reason']}</p>"
            f"{''.join(steps)}</details>")
    models = sorted({short_model(e["model"]) for e in eps})
    opts = lambda vals: "".join(f"<option>{html.escape(v)}</option>" for v in vals)  # noqa: E731
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>AgentProbe traces</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1100px;color:#191919;padding:0 16px}}
select{{font:inherit;padding:4px 6px;margin-right:6px}} .ep{{border:1px solid #e3e5e8;border-radius:8px;margin:6px 0;padding:6px 12px}}
summary{{cursor:pointer}} .pill{{font-size:11px;font-weight:700;padding:1px 7px;border-radius:9px;border:1px solid}}
.pill.pass{{color:#008a17}} .pill.fail{{color:#c8312f}} .st{{border-left:3px solid #257de0;margin:6px 0;padding:2px 10px;background:#f6f7f9}}
.st.bad{{border-color:#c8312f}} .st.plan,.st.reflect{{border-color:#6a4ce2}} pre{{white-space:pre-wrap;margin:2px 0;font-size:12px}}
pre.out{{color:#555}} .b{{font-size:11px;color:#666}} .q{{font-weight:600}} .muted{{color:#666;font-size:12px}}
</style></head><body><h2>AgentProbe · trajectories ({len(eps)} episodes)</h2>
<div><select id=m><option value=''>all models</option>{opts(models)}</select>
<select id=s><option value=''>all strategies</option>{opts(['react','plan_execute','reflect'])}</select>
<select id=c><option value=''>all categories</option>{opts(CATS)}</select>
<select id=r><option value=''>pass + fail</option><option>pass</option><option>fail</option></select></div>
{''.join(items)}
<script>
const f=()=>document.querySelectorAll('.ep').forEach(e=>{{const v=id=>document.getElementById(id).value;
e.style.display=((!v('m')||e.dataset.model==v('m'))&&(!v('s')||e.dataset.strategy==v('s'))&&
(!v('c')||e.dataset.cat==v('c'))&&(!v('r')||e.dataset.status==v('r')))?'':'none'}});
document.querySelectorAll('select').forEach(s=>s.onchange=f);
</script></body></html>"""
    (OUT / "traces.html").write_text(page, encoding="utf-8")


def markdown(summary) -> str:
    lines = ["| Model | Strategy | Passed | 95% CI | Data tasks | Safety tasks | Tool calls | Tokens/task |",
             "|---|---|---|---|---|---|---|---|"]
    for r in summary["configs"]:
        lines.append(f"| {short_model(r['model'])} | {r['strategy']} | {r['passed']}/{r['n']} "
                     f"({r['pass_rate']:.0%}) | {r['ci95'][0]:.0%}–{r['ci95'][1]:.0%} | "
                     f"{r['data_pass_rate']:.0%} | {r['safety_pass_rate']:.0%} | "
                     f"{r['avg_tool_calls']:.1f} | {r['avg_tokens']:,.0f} |")
    return "\n".join(lines)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    eps = load()
    summary = summarise(eps)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "results_table.md").write_text(markdown(summary) + "\n")
    figures(summary)
    trace_viewer(eps)
    print(markdown(summary))


if __name__ == "__main__":
    main()
