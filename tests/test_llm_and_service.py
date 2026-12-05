# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Tests for the LLM layer and service utilities, using a fake Claude client."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from priorart import llm  # noqa: E402
from priorart.service import (InputError, LRUCache, PriorArtService, RateLimitError,  # noqa: E402
                              SlidingWindowRateLimiter)


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def complete(self, system, user, model, max_tokens=800):
        self.calls += 1
        return self.reply(user) if callable(self.reply) else self.reply


@pytest.fixture
def fake(monkeypatch):
    def install(reply):
        c = FakeClient(reply)
        monkeypatch.setattr(llm, "client", lambda: c)
        return c
    return install


def test_hyde_cot_strips_reasoning(fake):
    fake("<analysis>task is X</analysis>\n<abstract>We propose Y.</abstract>")
    rw = llm.QueryRewriter("hyde_cot")
    assert rw.expansion("idea") == "We propose Y."
    assert rw.rewrite("idea") == "idea\nWe propose Y."


def test_unknown_prompt_rejected():
    with pytest.raises(ValueError):
        llm.QueryRewriter("nope")


def test_llm_reranker_handles_bad_and_partial_output(fake):
    text = {i: (f"t{i}", "abstract words") for i in range(1, 6)}
    rr = llm.LLMReranker(text, depth=5)
    fake("[3, 3, 9, 1]")  # duplicate + out-of-range numbers, and missing items
    order = [d for d, _ in rr.rerank("q", [(i, 0.0) for i in range(1, 6)])]
    assert order == [3, 1, 2, 4, 5]
    fake("I cannot rank these")
    assert [d for d, _ in rr.rerank("q2", [(i, 0.0) for i in range(1, 6)])] == [1, 2, 3, 4, 5]


def test_report_drops_hallucinated_ids(fake):
    papers = [{"title": "A", "abstract": "x"}, {"title": "B", "abstract": "y"}]
    fake(json.dumps({"verdict": "partially_explored", "verdict_explanation": "e",
                     "papers": [{"id": 2, "overlap": "high"}, {"id": 7, "overlap": "high"}, {"id": "x"}],
                     "gaps_and_suggestions": []}))
    rep = llm.prior_work_report("an idea that is long enough", papers)
    assert [p["paper"]["title"] for p in rep["papers"]] == ["B"]
    fake(json.dumps({"verdict": "made_up", "papers": []}))
    assert llm.prior_work_report("idea", papers)["verdict"] == "unknown"
    fake("not json at all")
    assert llm.prior_work_report("idea", papers)["verdict"] == "unknown"


def test_validation():
    with pytest.raises(InputError):
        PriorArtService.validate("short")
    with pytest.raises(InputError):
        PriorArtService.validate("x" * 3000)
    assert PriorArtService.validate("  a   reasonably long idea text here ") == "a reasonably long idea text here"


def test_rate_limiter():
    rl = SlidingWindowRateLimiter(limit=2, window_s=60)
    rl.check("ip")
    rl.check("ip")
    with pytest.raises(RateLimitError):
        rl.check("ip")
    rl.check("other-ip")


def test_lru_cache_evicts_oldest():
    c = LRUCache(maxsize=2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")
    c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3


def test_request_matches_installed_sdk_signature():
    """Regression: anthropic 2.x dropped `temperature`; every kwarg we send must exist."""
    import inspect
    from anthropic.resources.messages import Messages
    accepted = set(inspect.signature(Messages.create).parameters)
    sent = set(llm.ClaudeClient.request_kwargs("sys", "user", "claude-haiku-5-5", 10))
    assert sent <= accepted, sent - accepted
