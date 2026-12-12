"""Tests for the deterministic core: no model, no network, no API keys."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from scout.market import (
    fallback_draft,
    annualise,
    assemble_brief,
    build_analysis,
    confidence_level,
    dedupe,
    facts_block,
    flag_unverified_numbers,
    is_vague_answer,
    make_batches,
    outlook_rating,
    percentile,
)
from scout.schemas import (
    BatchFindings,
    BriefDraft,
    HiringRequest,
    InsightDraft,
    PostingFinding,
    SearchPlan,
    SkillAlias,
)

PLAN = SearchPlan(
    title_variants=["data analyst"],
    location_query="Bangalore",
    country_code="in",
    currency="INR",
    max_days_old=30,
    target_postings=60,
    rationale="test plan",
)


def _posting(posting_id, company, salary_min=None, salary_max=None, predicted=False, days_old=2, title="Data Analyst"):
    created = (datetime.now(timezone.utc) - timedelta(days=days_old)).isoformat()
    return {
        "id": posting_id,
        "title": title,
        "company": company,
        "location": "Bangalore",
        "created": created,
        "description": "test posting",
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": predicted,
    }


def _finding(posting_id, relevant=True, skills=(), period="annual", currency="", employer="Acme"):
    return PostingFinding(
        posting_id=posting_id,
        relevant=relevant,
        skills=list(skills),
        pay_period=period,
        pay_currency=currency,
        employer=employer,
    )


def _analysis_fixture():
    postings = [
        _posting("1", "Acme", 600_000, 900_000),
        _posting("2", "Globex", 700_000, 1_100_000),
        _posting("3", "Acme", 500_000, 700_000, predicted=True),
        _posting("4", "Initech", title="Sales Manager"),
    ]
    findings = BatchFindings(
        findings=[
            _finding("1", skills=["Postgres", "SQL", "Excel"], employer="Acme"),
            _finding("2", skills=["PostgreSQL", "SQL"], employer="Globex"),
            _finding("3", skills=["SQL"], employer="Acme"),
            _finding("4", relevant=False, employer="Initech"),
        ],
        skill_aliases=[SkillAlias(canonical="PostgreSQL", variants=["Postgres"])],
    )
    return postings, [findings]


def test_dedupe_drops_repeats_by_id_and_by_fingerprint():
    first = _posting("1", "Acme")
    same_id = _posting("1", "Acme")
    reposted = dict(_posting("9", "Acme"), title="Data Analyst")
    assert len(dedupe([first, same_id, reposted])) == 1


def test_make_batches_splits_without_losing_postings():
    postings = [_posting(str(i), "Acme") for i in range(95)]
    batches = make_batches(postings, size=40)
    assert [len(b) for b in batches] == [40, 40, 15]


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([10], 0.75) == 10
    assert percentile([], 0.5) is None


def test_annualise_converts_hourly_and_monthly():
    assert annualise(500, "hourly") == 500 * 2080
    assert annualise(50_000, "monthly") == 600_000
    assert annualise(800_000, "annual") == 800_000


def test_confidence_thresholds():
    assert confidence_level(30, 0.5) == "High"
    assert confidence_level(30, 0.4) == "Medium"
    assert confidence_level(10, 0.25) == "Medium"
    assert confidence_level(9, 0.9) == "Low"


def test_is_vague_answer():
    assert is_vague_answer("")
    assert is_vague_answer("idk")
    assert is_vague_answer("Not sure.")
    assert not is_vague_answer("software engineer")


def test_build_analysis_counts_only_relevant_postings():
    postings, findings = _analysis_fixture()
    analysis = build_analysis(postings, findings, PLAN, 0, "Data Analyst", "Bangalore")

    assert analysis.demand.postings_fetched == 4
    assert analysis.demand.postings_relevant == 3
    assert analysis.demand.relevance_share == 0.75
    assert analysis.demand.distinct_employers == 2
    assert analysis.demand.median_age_days == 2.0


def test_build_analysis_merges_skill_spellings_and_counts_once_per_posting():
    postings, findings = _analysis_fixture()
    analysis = build_analysis(postings, findings, PLAN, 0, "Data Analyst", "Bangalore")
    counts = {s.skill: s.postings for s in analysis.skills}

    assert counts["PostgreSQL"] == 2
    assert counts["SQL"] == 3
    assert counts["Microsoft Excel"] == 1
    assert analysis.skills_coverage == 1.0


def test_build_analysis_separates_disclosed_from_predicted_pay():
    postings, findings = _analysis_fixture()
    analysis = build_analysis(postings, findings, PLAN, 0, "Data Analyst", "Bangalore")
    pay = analysis.pay

    assert pay.postings_with_usable_pay == 3
    assert pay.disclosure_share == 0.667
    assert pay.predicted_share == 0.333
    assert pay.used_predicted_values is True
    assert pay.median == 750_000
    assert pay.p25 == 675_000
    assert pay.p75 == 825_000


def test_build_analysis_drops_pay_it_cannot_interpret():
    postings = [_posting("1", "Acme", 400, 600), _posting("2", "Globex", 800_000, 900_000)]
    findings = [
        BatchFindings(
            findings=[
                _finding("1", skills=["SQL"], period="unknown"),
                _finding("2", skills=["SQL"]),
            ]
        )
    ]
    analysis = build_analysis(postings, findings, PLAN, 0, "Data Analyst", "Bangalore")

    assert analysis.pay.postings_with_usable_pay == 1
    assert analysis.pay.excluded_unusable == 1


def test_outlook_rating_reads_the_market_shape():
    postings, findings = _analysis_fixture()
    thin = build_analysis(postings, findings, PLAN, 0, "Data Analyst", "Bangalore")
    assert outlook_rating(thin)[0] == "Hard to fill"

    crowded_postings = [_posting(str(i), f"Company {i}", 800_000, 900_000) for i in range(70)]
    crowded_findings = [
        BatchFindings(findings=[_finding(str(i), skills=["SQL"]) for i in range(70)])
    ]
    crowded = build_analysis(crowded_postings, crowded_findings, PLAN, 0, "Data Analyst", "Bangalore")
    assert outlook_rating(crowded)[0] == "Competitive"


def test_flag_unverified_numbers_catches_invented_figures():
    postings, findings = _analysis_fixture()
    analysis = build_analysis(postings, findings, PLAN, 0, "Data Analyst", "Bangalore")
    facts = facts_block(analysis)

    assert flag_unverified_numbers("Median pay is 750000.", facts) == []
    assert flag_unverified_numbers("Median pay is 9999999.", facts) == ["9999999"]


def test_assemble_brief_attaches_evidence_and_rejects_unknown_skills():
    postings, findings = _analysis_fixture()
    analysis = build_analysis(postings, findings, PLAN, 0, "Data Analyst", "Bangalore")
    draft = BriefDraft(
        summary="Three employers are hiring.",
        insights=[
            InsightDraft(area="demand", statement="Demand is thin."),
            InsightDraft(area="compensation", statement="Pay clusters around the median."),
            InsightDraft(area="skills", statement="SQL is everywhere."),
        ],
        recommended_title="Data Analyst",
        lead_skills=["Kubernetes", "SQL"],
        recommendation_rationale="Lead with the skills that appear most.",
        outlook_reason="Few postings in the window.",
    )
    brief = assemble_brief(
        request=HiringRequest(role="Data Analyst", location="Bangalore"),
        analysis=analysis,
        draft=draft,
        qa_log=[{"questions": ["Which engineering field?"], "answer": "software", "vague": False}],
        assumptions=["Assumed on-site."],
        warnings=[],
        generated_at="2026-12-12T00:00:00+00:00",
    )

    assert [i.confidence for i in brief.insights] == ["Low", "Low", "Low"]
    assert all(i.postings_behind > 0 for i in brief.insights)
    assert brief.recommendations.lead_skills == ["SQL"]
    assert "INR" in brief.recommendations.salary_band
    assert brief.run_notes.questions_asked == ["Which engineering field?"]
    assert brief.hiring_outlook.rating == "Hard to fill"


def _brief_from(draft: BriefDraft, analysis=None):
    if analysis is None:
        postings, findings = _analysis_fixture()
        analysis = build_analysis(postings, findings, PLAN, 0, "Data Analyst", "Bangalore")
    return analysis, assemble_brief(
        request=HiringRequest(role="Data Analyst", location="Bangalore"),
        analysis=analysis,
        draft=draft,
        qa_log=[],
        assumptions=[],
        warnings=[],
        generated_at="2026-12-12T00:00:00+00:00",
    )


def _draft(insights):
    return BriefDraft(
        summary="Three employers are hiring.",
        insights=insights,
        recommended_title="Data Analyst",
        lead_skills=[],
        recommendation_rationale="Lead with the skills that appear most.",
        outlook_reason="Few postings in the window.",
    )


def test_a_repeated_area_gets_a_numbered_label_so_two_headings_never_collide():
    analysis, brief = _brief_from(
        _draft(
            [
                InsightDraft(area="demand", statement="Volume is thin."),
                InsightDraft(area="demand", statement="Postings are recent."),
            ]
        )
    )

    assert [i.area for i in brief.insights] == ["demand", "demand (2)"]


def test_the_band_admits_when_most_of_it_rests_on_predicted_pay():
    analysis, brief = _brief_from(
        _draft([InsightDraft(area="compensation", statement="Pay clusters near the median.")])
    )

    assert analysis.pay.used_predicted_values is True
    assert "employer-stated pay in only 2 postings" in brief.recommendations.salary_band


def test_the_alias_table_keeps_the_industry_spelling_even_when_the_model_lower_cases_it():
    postings = [_posting("1", "Acme"), _posting("2", "Globex")]
    findings = [
        BatchFindings(
            findings=[_finding("1", skills=["powerbi"]), _finding("2", skills=["Power BI"])]
        )
    ]
    analysis = build_analysis(postings, findings, PLAN, 0, "Data Analyst", "Bangalore")

    assert [(s.skill, s.postings) for s in analysis.skills] == [("Power BI", 2)]


def test_a_single_pay_point_is_not_pretended_to_be_a_range():
    postings = [_posting("1", "Acme", 1_400_000, 1_500_000)]
    findings = [BatchFindings(findings=[_finding("1", skills=["SQL"])])]
    analysis = build_analysis(postings, findings, PLAN, 0, "Data Analyst", "Bangalore")
    _, brief = _brief_from(
        _draft([InsightDraft(area="compensation", statement="One posting carries pay.")]),
        analysis=analysis,
    )

    assert analysis.pay.p25 == analysis.pay.p75
    assert "per year from a single usable pay figure" in brief.recommendations.salary_band
    assert "1,450,000 - " not in brief.recommendations.salary_band


def test_fallback_draft_supports_every_number_it_writes():
    postings, findings = _analysis_fixture()
    analysis = build_analysis(postings, findings, PLAN, 0, "Data Analyst", "Bangalore")
    request = HiringRequest(role="Data Analyst", location="Bangalore")

    draft = fallback_draft(request, analysis, "Hard to fill", "thin market")
    text = "\n".join(
        [draft.summary, draft.recommendation_rationale, draft.outlook_reason]
        + [f"{i.area}: {i.statement}" for i in draft.insights]
    )

    assert [i.area for i in draft.insights] == ["demand", "compensation", "skills"]
    assert flag_unverified_numbers(text, facts_block(analysis)) == []
