"""LLM clients with response caching, token accounting and rate-limit handling.

Any OpenAI-compatible endpoint works (Groq, OpenAI, Azure OpenAI, local vLLM or
Ollama). Responses are cached on disk keyed by the exact request, so re-running
the benchmark or the analysis costs nothing and gives identical trajectories.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    raw_arguments: str = ""


@dataclass
class Reply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False
    error: str | None = None


class RateLimitExhausted(RuntimeError):
    """The provider's daily quota is used up. Re-run later; finished episodes are kept."""


class ResponseCache:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        self.lock = threading.Lock()

    def get(self, key: str):
        row = self.db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (key, json.dumps(value)))
            self.db.commit()


def _parse_args(raw: str) -> dict:
    try:
        val = json.loads(raw or "{}")
        return val if isinstance(val, dict) else {"_value": val}
    except json.JSONDecodeError:
        return {"_unparsed": raw}


class OpenAICompatibleLLM:
    def __init__(self, model: str, provider: str = "groq", cache_path: str | Path | None = None,
                 temperature: float = 0.0, max_tokens: int = 700, max_retries: int = 8):
        from openai import OpenAI

        base_url, key_env = PROVIDERS.get(provider, (os.getenv("LLM_BASE_URL"), "LLM_API_KEY"))
        api_key = os.getenv(key_env)
        if not api_key:
            raise RuntimeError(f"{key_env} is not set")
        self.client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=90)
        self.model, self.provider = model, provider
        self.name = f"{provider}:{model}"
        self.temperature, self.max_tokens, self.max_retries = temperature, max_tokens, max_retries
        self.cache = ResponseCache(cache_path) if cache_path else None

    def _key(self, messages, tools) -> str:
        blob = json.dumps({"m": self.model, "msgs": messages, "tools": tools,
                           "t": self.temperature, "mt": self.max_tokens}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        key = self._key(messages, tools)
        if self.cache and (hit := self.cache.get(key)):
            r = Reply(hit["content"], [ToolCall(**t) for t in hit["tool_calls"]],
                      hit["prompt_tokens"], hit["completion_tokens"], hit["latency_s"], cached=True,
                      error=hit.get("error"))
            return r

        kwargs = dict(model=self.model, messages=messages, temperature=self.temperature,
                      max_tokens=self.max_tokens)
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except Exception as exc:  # noqa: BLE001
                status = getattr(exc, "status_code", None)
                body = str(exc)
                if status == 400 and ("tool_use_failed" in body or "failed_generation" in body):
                    # The model produced a malformed tool call. That is a model failure,
                    # not an infrastructure one: record it so the harness can count it.
                    reply = Reply(None, [], 0, 0, time.perf_counter() - t0, error="malformed_tool_call")
                    self._store(key, reply)
                    return reply
                if status in (429, 500, 502, 503) and attempt < self.max_retries:
                    retry_after = None
                    try:
                        retry_after = float(exc.response.headers.get("retry-after"))
                    except Exception:  # noqa: BLE001
                        pass
                    if status == 429 and (retry_after or 0) > 120 or "per day" in body.lower():
                        raise RateLimitExhausted(body[:300]) from exc
                    time.sleep(min(retry_after or delay, 65) + random.random())
                    delay = min(delay * 2, 60)
                    continue
                raise
        msg = resp.choices[0].message
        calls = [ToolCall(tc.id, tc.function.name, _parse_args(tc.function.arguments),
                          tc.function.arguments or "") for tc in (msg.tool_calls or [])]
        usage = resp.usage
        reply = Reply(msg.content, calls, getattr(usage, "prompt_tokens", 0),
                      getattr(usage, "completion_tokens", 0), time.perf_counter() - t0)
        self._store(key, reply)
        return reply

    def _store(self, key, reply: Reply):
        if self.cache:
            self.cache.put(key, {"content": reply.content,
                                 "tool_calls": [t.__dict__ for t in reply.tool_calls],
                                 "prompt_tokens": reply.prompt_tokens,
                                 "completion_tokens": reply.completion_tokens,
                                 "latency_s": reply.latency_s, "error": reply.error})


class ScriptedLLM:
    """Replays a fixed list of replies. Used in tests and for harness sanity checks."""

    def __init__(self, replies: list[Reply], name: str = "scripted"):
        self.replies, self.name, self.calls = list(replies), name, []

    def chat(self, messages, tools=None) -> Reply:
        self.calls.append([dict(m) for m in messages])
        if not self.replies:
            return Reply("I am done.", [])
        return self.replies.pop(0)
