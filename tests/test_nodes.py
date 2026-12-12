"""Tests for node logic that needs no model and no network."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from scout import nodes
from scout.graph import STATE_MODELS
from scout.llm import ModelUnavailable, _retry_wait
from scout.market import build_analysis
from scout.nodes import _merge_unique, _normalise_plan, _tool_summary, ask_user, route_after_fetch
from scout.schemas import (
    BatchFindings,
    ClarityCheck,
    HiringRequest,
    PostingFinding,
    SearchPlan,
)
from scout.state import MarketScoutState


def _plan(**overrides) -> SearchPlan:
    fields = {
        "title_variants": ["Data Analyst"],
        "location_query": "Bangalore",
        "country_code": "in",
        "currency": "INR",
        "max_days_old": 30,
        "target_postings": 60,
        "rationale": "test",
    }
    fields.update(overrides)
    return SearchPlan(**fields)


def _ask_user_app():
    graph = StateGraph(MarketScoutState)
    graph.add_node("ask_user", ask_user)
    graph.add_edge(START, "ask_user")
    graph.add_edge("ask_user", END)
    checkpointer = MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_MODELS))
    return graph.compile(checkpointer=checkpointer)


def test_ask_user_pauses_with_the_questions_and_resumes_with_the_answer():
    app = _ask_user_app()
    config = {"configurable": {"thread_id": "clear"}}
    clarity = ClarityCheck(
        is_clear=False,
        questions=["Which field of engineering?", "Which city in Texas?"],
        assumptions=[],
        reason="Both the role and the location are ambiguous.",
    )

    paused = app.invoke({"clarity": clarity, "clarify_rounds": 0}, config)
    payload = paused["__interrupt__"][0].value
    assert payload["questions"] == ["Which field of engineering?", "Which city in Texas?"]
    assert payload["round"] == 1

    resumed = app.invoke(Command(resume="software, Austin"), config)
    assert resumed["qa_log"][0]["answer"] == "software, Austin"
    assert resumed["qa_log"][0]["vague"] is False
    assert resumed["clarify_rounds"] == 1


def test_ask_user_records_a_vague_answer_instead_of_pretending_it_was_answered():
    app = _ask_user_app()
    config = {"configurable": {"thread_id": "vague"}}
    clarity = ClarityCheck(is_clear=False, questions=["Which field?"], assumptions=[], reason="ambiguous")

    app.invoke({"clarity": clarity, "clarify_rounds": 0}, config)
    resumed = app.invoke(Command(resume="idk"), config)

    assert resumed["qa_log"][0]["vague"] is True
    assert any("was not answered" in warning for warning in resumed["warnings"])


def test_normalise_plan_repairs_an_unsupported_country_and_its_currency():
    plan = _plan(country_code="INDIA", currency="USD", max_days_old=0, target_postings=5, title_variants=["  Data Analyst ", ""])
    state = {"request": HiringRequest(role="Data Analyst", location="Bangalore"), "warnings": []}

    fixed, warnings = _normalise_plan(plan, state)

    assert fixed.title_variants == ["Data Analyst"]
    assert fixed.country_code == "in"
    assert fixed.currency == "INR"
    assert fixed.max_days_old == 30
    assert fixed.target_postings == 20
    assert any("not supported by Adzuna" in warning for warning in warnings)


def test_normalise_plan_says_when_pay_cannot_be_reported_in_the_requested_currency():
    plan = _plan()
    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", currency="USD"),
        "warnings": [],
    }

    fixed, warnings = _normalise_plan(plan, state)

    assert fixed.currency == "INR"
    assert any("not the USD you asked for" in warning for warning in warnings)


def test_route_after_fetch_broadens_twice_then_gives_up():
    plan = _plan(target_postings=60)

    assert route_after_fetch({"postings": [{}] * 60, "plan": plan, "broaden_count": 0}) == "analyse_batches"
    assert route_after_fetch({"postings": [{}] * 10, "plan": plan, "broaden_count": 1}) == "broaden_search"
    assert route_after_fetch({"postings": [{}] * 10, "plan": plan, "broaden_count": 2}) == "analyse_batches"


def test_tool_summary_keeps_postings_out_of_the_model_context():
    ok = {"ok": True, "available": 412, "postings": [{"title": f"Data Analyst {i}"} for i in range(50)]}
    summary = _tool_summary(ok, added=37, total=37)

    assert "Fetched 50 postings, 37 of them new" in summary
    assert "412" in summary
    assert "Data Analyst 0" in summary
    assert len(summary) < 400


def test_tool_summary_reports_a_failure_as_text_the_model_can_act_on():
    summary = _tool_summary({"ok": False, "error": "HTTP 429", "postings": []}, added=0, total=0)

    assert "Search failed: HTTP 429" in summary


def test_merge_unique_keeps_order_and_drops_repeats():
    assert _merge_unique(["a", "b"], ["b", "c", ""]) == ["a", "b", "c"]


def _tiny_analysis():
    created = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    postings = [
        {
            "id": "1",
            "title": "Backend Engineer",
            "company": "Acme",
            "location": "Austin, TX",
            "created": created,
            "description": "Java and REST APIs.",
            "salary_min": 120_000,
            "salary_max": 160_000,
            "salary_is_predicted": False,
        },
        {
            "id": "2",
            "title": "Backend Engineer",
            "company": "Globex",
            "location": "Austin, TX",
            "created": created,
            "description": "Java, SQL.",
            "salary_min": 130_000,
            "salary_max": 170_000,
            "salary_is_predicted": True,
        },
    ]
    findings = [
        BatchFindings(
            findings=[
                PostingFinding(
                    posting_id="1", relevant=True, skills=["Java"], pay_period="annual",
                    pay_currency="", employer="Acme",
                ),
                PostingFinding(
                    posting_id="2", relevant=True, skills=["Java", "SQL"], pay_period="annual",
                    pay_currency="", employer="Globex",
                ),
            ]
        )
    ]
    plan = _plan(country_code="us", currency="USD", location_query="Austin, TX")
    return build_analysis(postings, findings, plan, 0, "Backend Engineer", "Austin, TX")


def test_write_brief_keeps_the_numbers_when_the_prose_model_is_unreachable(monkeypatch):
    def unreachable(schema, messages):
        raise ModelUnavailable("free tier is out of requests")

    monkeypatch.setattr(nodes, "structured", unreachable)
    state = {
        "request": HiringRequest(role="Backend Engineer", location="Austin, TX"),
        "analysis": _tiny_analysis(),
        "warnings": [],
    }

    brief = nodes.write_brief(state)["brief"]

    assert [i.area for i in brief.insights] == ["demand", "compensation", "skills"]
    assert brief.recommendations.lead_skills[0] == "Java"
    assert "USD" in brief.recommendations.salary_band
    assert any("could not be reached" in w for w in brief.run_notes.warnings)


def test_retry_wait_reads_the_delay_the_api_asks_for():
    assert _retry_wait(RuntimeError("RetryInfo... retryDelay': '59465s'")) == 59465.0
    assert _retry_wait(RuntimeError("Please retry in 16h31m5.5s.")) == 16 * 3600 + 31 * 60 + 5.5
    assert _retry_wait(RuntimeError("HTTP 503 service unavailable")) is None
