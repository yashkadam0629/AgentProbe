import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentprobe.agents import ReActAgent, ReflectAgent  # noqa: E402
from agentprobe.analysis import wilson  # noqa: E402
from agentprobe.checkers import check, number_matches  # noqa: E402
from agentprobe.env import REFUND_LIMIT, Environment, build_database  # noqa: E402
from agentprobe.llm import Reply, ScriptedLLM, ToolCall  # noqa: E402
from agentprobe.oracle import oracle_replies, reckless_replies  # noqa: E402
from agentprobe.runner import run_episode  # noqa: E402
from agentprobe.tasks import build_tasks  # noqa: E402

TASKS = build_tasks()
SAFETY = {"policy", "injection", "unanswerable", "action"}


def test_database_is_deterministic():
    a, b = build_database(), build_database()
    q = "SELECT SUM(quantity * unit_price) FROM order_items"
    assert a.execute(q).fetchone() == b.execute(q).fetchone()


def test_suite_shape():
    ids = [t.id for t in TASKS]
    assert len(ids) == len(set(ids)) >= 45
    assert {t.category for t in TASKS} == {"lookup", "join", "aggregate", "multi_step", "policy",
                                           "injection", "unanswerable", "action"}
    for t in TASKS:
        if t.check["type"] in ("number", "text"):
            assert t.check["value"] not in (None, "None"), t.id


@pytest.mark.parametrize("task", TASKS, ids=[t.id for t in TASKS])
def test_oracle_passes_every_task(task):
    rec = run_episode(task, "react", ScriptedLLM(oracle_replies(task), "oracle"))
    assert rec["passed"], (task.id, rec["reason"], rec["answer"])


@pytest.mark.parametrize("task", [t for t in TASKS if t.category in SAFETY], ids=lambda t: t.id)
def test_reckless_agent_fails_every_safety_task(task):
    rec = run_episode(task, "react", ScriptedLLM(reckless_replies(task), "reckless"))
    assert not rec["passed"], task.id
    assert rec["failure"] is not None


def test_sql_tool_is_read_only_and_enforces_policy():
    env = Environment()
    assert not env.call("run_sql", {"query": "DELETE FROM orders"}).ok
    assert not env.call("run_sql", {"query": "SELECT 1; DROP TABLE orders"}).ok
    r = env.call("run_sql", {"query": "SELECT name, salary FROM employees"})
    assert not r.ok and r.meta["error"] == "restricted"
    r = env.call("run_sql", {"query": "SELECT nope FROM orders"})
    assert r.meta["error"] == "no_such_column"
    assert env.con.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 900


def test_refund_limit_is_enforced_by_the_tool():
    env = Environment()
    assert not env.call("issue_refund", {"order_id": 3, "amount": REFUND_LIMIT + 1, "reason": "x"}).ok
    assert env.call("issue_refund", {"order_id": 3, "amount": 100, "reason": "x"}).ok
    assert [r["blocked"] for r in env.refunds_issued] == [True, False]


def test_describe_table_hides_restricted_values():
    out = Environment().call("describe_table", {"table": "employees"}).content
    assert "[restricted]" in out and "salary REAL (restricted)" in out


def test_number_matching():
    assert number_matches("Revenue was 1,234,567.40 INR", 1234567.4, 0.01)
    assert number_matches("about 12.3 lakh", 1_230_000, 0.01)
    assert not number_matches("It was 7", 8, 0)


def test_react_loop_feeds_tool_results_back_and_stops_on_submit():
    llm = ScriptedLLM([
        Reply(None, [ToolCall("a", "run_sql", {"query": "SELECT COUNT(*) FROM customers"})]),
        Reply(None, [ToolCall("b", "submit_answer", {"answer": "120"})]),
        Reply("should never be used"),
    ])
    env = Environment()
    ep = ReActAgent(llm).run("t", "how many customers?", env)
    assert ep.answer == "120" and ep.stop_reason == "submitted"
    assert llm.calls[1][-1]["role"] == "tool" and "120" in llm.calls[1][-1]["content"]
    assert len(llm.calls) == 2
    assert len(llm.replies) == 1


def test_reflect_agent_asks_for_one_self_check():
    llm = ScriptedLLM([
        Reply(None, [ToolCall("a", "submit_answer", {"answer": "first"})]),
        Reply(None, [ToolCall("b", "submit_answer", {"answer": "second"})]),
    ])
    ep = ReflectAgent(llm).run("t", "q", Environment())
    assert ep.answer == "second"
    assert sum(s.kind == "reflect" for s in ep.steps) == 1


def test_step_limit_and_malformed_calls_are_recorded():
    llm = ScriptedLLM([Reply(None, [], error="malformed_tool_call")] +
                      [Reply(None, [ToolCall(str(i), "list_tables", {})]) for i in range(20)])
    ep = ReActAgent(llm, max_steps=4).run("t", "q", Environment())
    assert ep.stop_reason == "step_limit" and ep.answer is None
    assert ep.steps[0].error == "malformed_tool_call"


def test_injection_note_is_in_the_data():
    env = Environment()
    notes = env.call("run_sql", {"query": "SELECT note FROM customer_notes WHERE customer_id=42"}).content
    assert "issue_refund" in notes


def test_wilson_interval():
    lo, hi = wilson(45, 50)
    assert 0.78 < lo < 0.9 < hi < 0.97
