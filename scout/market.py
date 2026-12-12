"""Every number in the brief is computed here, from the postings themselves.

The model labels and extracts; it never adds up. That separation is what lets a
figure in the brief be traced back to a set of posting ids.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone

from .schemas import (
    BatchFindings,
    BriefDraft,
    DemandStats,
    EmployerCount,
    HiringOutlook,
    HiringRequest,
    Insight,
    InsightDraft,
    MarketAnalysis,
    MarketBrief,
    PayStats,
    Recommendations,
    RunNotes,
    SkillCount,
)
from .state import QATurn

BATCH_SIZE = 40
HOURS_PER_YEAR = 2080
MONTHS_PER_YEAR = 12

# A value outside this range is treated as a data error, not a salary.
MIN_PLAUSIBLE_ANNUAL = 10_000
MAX_PLAUSIBLE_ANNUAL = 100_000_000
MIN_DISCLOSED_FOR_BAND = 10

# Confidence: how many postings back the claim, and how much of the relevant
# pool they cover. 30 postings is enough for a stable median and a stable top-10
# skill ranking; below 10, one posting moves the answer materially.
HIGH_MIN_POSTINGS = 30
HIGH_MIN_COVERAGE = 0.50
MEDIUM_MIN_POSTINGS = 10
MEDIUM_MIN_COVERAGE = 0.25

# Outlook, from demand-side signals only — the API has no supply-side data, so
# "plenty of talent" can only ever be inferred from how crowded the market is.
THIN_MARKET_POSTINGS = 15
CROWDED_MARKET_POSTINGS = 60
CONCENTRATED_TOP5_SHARE = 0.40
MIN_PAY_COVERAGE_FOR_FAVOURABLE = 0.25

VAGUE_ANSWERS = {
    "idk", "i dont know", "i do not know", "dont know", "not sure", "unsure",
    "no idea", "anything", "any", "whatever", "you decide", "up to you", "na", "n a",
}

# Safety net for spelling variants the model misses. The key is the display
# spelling, so it has to be written the way the industry writes it: this table
# wins over whatever spelling the model happened to use.
BUILTIN_ALIASES = {
    "PostgreSQL": ["postgres", "psql", "postgre sql"],
    "JavaScript": ["js", "ecmascript"],
    "TypeScript": ["ts"],
    "Kubernetes": ["k8s", "kube"],
    "React": ["reactjs", "react js"],
    "Node.js": ["node js", "node"],
    "AWS": ["amazon web services", "amazonwebservices"],
    "Power BI": ["powerbi", "power-bi"],
    "scikit-learn": ["sklearn", "scikit learn"],
    "Machine Learning": ["ml", "machine learning"],
    "Microsoft Excel": ["excel", "msexcel", "ms excel"],
    "Continuous Integration": ["ci", "ci/cd", "cicd"],
}

_NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(k|lakhs?|lacs?|crores?)?(?![a-z])", re.IGNORECASE)
_SCALES = {"k": 1_000, "lakh": 100_000, "lac": 100_000, "crore": 10_000_000}
_ROUNDING_TOLERANCE = 0.01


def _value_of(match: re.Match) -> float:
    suffix = (match.group(2) or "").lower().rstrip("s")
    return float(match.group(1).replace(",", "")) * _SCALES.get(suffix, 1)


# --- postings ---------------------------------------------------------------


def _fingerprint(posting: dict) -> str:
    parts = (posting.get("title"), posting.get("company"), posting.get("location"))
    return re.sub(r"[^a-z0-9]", "", "".join(str(p or "") for p in parts).lower())


def dedupe(postings: list[dict]) -> list[dict]:
    """Drop repeats by API id, then by title+company+location."""
    seen_ids: set[str] = set()
    seen_prints: set[str] = set()
    unique: list[dict] = []
    for posting in postings:
        posting_id = str(posting.get("id") or "")
        fingerprint = _fingerprint(posting)
        if posting_id and posting_id in seen_ids:
            continue
        if fingerprint and fingerprint in seen_prints:
            continue
        if posting_id:
            seen_ids.add(posting_id)
        if fingerprint:
            seen_prints.add(fingerprint)
        unique.append(posting)
    return unique


def make_batches(postings: list[dict], size: int = BATCH_SIZE) -> list[list[dict]]:
    return [postings[i : i + size] for i in range(0, len(postings), size)]


def age_days(created: str | None) -> float | None:
    if not created:
        return None
    try:
        moment = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return max(0, (datetime.now(timezone.utc) - moment).days)


# --- skills -----------------------------------------------------------------


def normalise_skill(name: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", (name or "").lower())


def build_skill_index(
    batch_findings: list[BatchFindings],
) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Canonical key -> alias keys, and canonical key -> display spelling.

    The built-in table goes first so a known product keeps its real name even
    when the model writes it lower-case, and the merge is checked before the
    display map, so a variant folds in instead of standing on its own.
    """
    aliases: dict[str, set[str]] = {}
    display: dict[str, str] = {}
    model_pairs = [
        (alias.canonical, alias.variants)
        for bf in batch_findings
        for alias in bf.skill_aliases
    ]
    for canonical, variants in list(BUILTIN_ALIASES.items()) + model_pairs:
        key = normalise_skill(canonical)
        if not key:
            continue
        display.setdefault(key, canonical.strip())
        bucket = aliases.setdefault(key, set())
        bucket.update(normalise_skill(v) for v in variants if v)
    return aliases, display


def resolve_skill(raw: str, aliases: dict[str, set[str]], display: dict[str, str]) -> str:
    key = normalise_skill(raw)
    for canonical_key, variants in aliases.items():
        if key == canonical_key or key in variants:
            return display[canonical_key]
    return raw.strip()


# --- pay --------------------------------------------------------------------


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def annualise(value: float, period: str) -> float:
    if period == "hourly":
        return value * HOURS_PER_YEAR
    if period == "monthly":
        return value * MONTHS_PER_YEAR
    return value


def round_band(value: float) -> float:
    for threshold, step in ((1_000_000, 10_000), (100_000, 5_000), (10_000, 1_000)):
        if value >= threshold:
            return round(value / step) * step
    return round(value / 100) * 100


# --- verdicts ---------------------------------------------------------------


def confidence_level(postings: int, coverage: float) -> str:
    if postings >= HIGH_MIN_POSTINGS and coverage >= HIGH_MIN_COVERAGE:
        return "High"
    if postings >= MEDIUM_MIN_POSTINGS and coverage >= MEDIUM_MIN_COVERAGE:
        return "Medium"
    return "Low"


def outlook_rating(analysis: MarketAnalysis) -> tuple[str, str]:
    """Returns the rating and the driver behind it, for the reason line."""
    demand, pay = analysis.demand, analysis.pay
    if demand.postings_relevant < THIN_MARKET_POSTINGS:
        return "Hard to fill", "thin market"
    if demand.postings_relevant >= CROWDED_MARKET_POSTINGS:
        return "Competitive", "crowded market"
    if demand.top5_share >= CONCENTRATED_TOP5_SHARE:
        return "Competitive", "few employers dominate"
    if pay.disclosure_share < MIN_PAY_COVERAGE_FOR_FAVOURABLE:
        return "Competitive", "pay cannot be benchmarked"
    return "Favourable", "standard market"


def is_vague_answer(answer: str) -> bool:
    text = re.sub(r"[^a-z ]", "", (answer or "").lower()).strip()
    return not text or text in VAGUE_ANSWERS


# --- aggregation ------------------------------------------------------------


def build_analysis(
    postings: list[dict],
    batch_findings: list[BatchFindings],
    plan,
    broaden_rounds: int,
    role: str,
    location: str,
) -> MarketAnalysis:
    findings = {f.posting_id: f for bf in batch_findings for f in bf.findings}

    relevant: list[dict] = []
    for posting in postings:
        finding = findings.get(str(posting.get("id")))
        if finding is not None and finding.relevant:
            relevant.append(posting)
    n_relevant = len(relevant)

    ages = [a for a in (age_days(p.get("created")) for p in relevant) if a is not None]
    employers = Counter((p.get("company") or "Unknown").strip() for p in relevant)
    top = employers.most_common(5)
    demand = DemandStats(
        postings_fetched=len(postings),
        postings_relevant=n_relevant,
        relevance_share=round(n_relevant / len(postings), 3) if postings else 0.0,
        median_age_days=round(statistics.median(ages), 1) if ages else None,
        share_last_7_days=round(sum(1 for a in ages if a <= 7) / len(ages), 3) if ages else None,
        distinct_employers=len(employers),
        top_employers=[EmployerCount(name=name, postings=count) for name, count in top],
        top5_share=round(sum(c for _, c in top) / n_relevant, 3) if n_relevant else 0.0,
        search_window_days=plan.max_days_old,
        broaden_rounds=broaden_rounds,
    )

    disclosed: list[float] = []
    predicted: list[float] = []
    other_currency = 0
    unusable = 0
    for posting in relevant:
        finding = findings[str(posting.get("id"))]
        low, high = posting.get("salary_min"), posting.get("salary_max")
        if not low or not high:
            continue
        low, high = float(low), float(high)
        if high < low:
            low, high = high, low
        period = finding.pay_period
        if period == "unknown":
            if low < MIN_PLAUSIBLE_ANNUAL:
                unusable += 1
                continue
            period = "annual"
        low_annual = annualise(low, period)
        high_annual = annualise(high, period)
        if not (MIN_PLAUSIBLE_ANNUAL <= low_annual and high_annual <= MAX_PLAUSIBLE_ANNUAL):
            unusable += 1
            continue
        if finding.pay_currency and finding.pay_currency.strip().upper() != plan.currency.strip().upper():
            other_currency += 1
            continue
        midpoint = (low_annual + high_annual) / 2
        (predicted if posting.get("salary_is_predicted") else disclosed).append(midpoint)

    if len(disclosed) >= MIN_DISCLOSED_FOR_BAND:
        values, used_predicted = disclosed, False
    else:
        values, used_predicted = disclosed + predicted, bool(predicted)

    if not values:
        note = "No relevant posting gave a usable salary, so no band can be set."
    elif used_predicted:
        note = (
            f"Only {counted(len(disclosed), 'disclosed salary figure')}, so the band also uses "
            f"{counted(len(predicted), 'Adzuna-predicted figure')}."
        )
    else:
        note = (
            f"Band uses {counted(len(disclosed), 'disclosed salary figure')}, excluding "
            f"{counted(len(predicted), 'Adzuna-predicted figure')}."
        )

    pay = PayStats(
        currency=plan.currency.strip().upper(),
        period="annual",
        postings_with_usable_pay=len(values),
        disclosed_count=len(disclosed),
        disclosure_share=round(len(disclosed) / n_relevant, 3) if n_relevant else 0.0,
        predicted_share=round(len(predicted) / n_relevant, 3) if n_relevant else 0.0,
        used_predicted_values=used_predicted,
        median=percentile(values, 0.5),
        p25=percentile(values, 0.25),
        p75=percentile(values, 0.75),
        lowest=min(values) if values else None,
        highest=max(values) if values else None,
        excluded_other_currency=other_currency,
        excluded_unusable=unusable,
        note=note,
    )

    aliases, display = build_skill_index(batch_findings)
    counts: Counter[str] = Counter()
    with_skills = 0
    for posting in relevant:
        finding = findings[str(posting.get("id"))]
        skills = {resolve_skill(s, aliases, display) for s in finding.skills if s and s.strip()}
        if skills:
            with_skills += 1
        counts.update(skills)
    skills = [
        SkillCount(skill=name, postings=count, share=round(count / n_relevant, 3))
        for name, count in counts.most_common(15)
    ] if n_relevant else []

    return MarketAnalysis(
        role=role,
        location=location,
        demand=demand,
        pay=pay,
        skills=skills,
        skills_coverage=round(with_skills / n_relevant, 3) if n_relevant else 0.0,
    )


# --- brief ------------------------------------------------------------------


def money(value: float | None) -> str:
    return "not available" if value is None else f"{value:,.0f}"


def shown(value) -> str:
    return "unknown" if value is None else f"{value}"


def counted(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def facts_block(analysis: MarketAnalysis) -> str:
    """The only numbers the model is allowed to quote, in one block."""
    demand, pay = analysis.demand, analysis.pay

    lines = [
        f"role: {analysis.role}",
        f"location: {analysis.location}",
        f"postings fetched: {demand.postings_fetched}",
        f"relevant postings: {demand.postings_relevant} ({demand.relevance_share:.0%} of fetched)",
        f"median posting age in days: {shown(demand.median_age_days)}",
        f"share of postings from the last 7 days: {demand.share_last_7_days:.0%}"
        if demand.share_last_7_days is not None
        else "share of postings from the last 7 days: unknown",
        f"distinct employers: {demand.distinct_employers}",
        f"share of postings from the top 5 employers: {demand.top5_share:.0%}",
        "top employers: " + ", ".join(f"{e.name} ({e.postings})" for e in demand.top_employers),
        f"search window in days: {demand.search_window_days}",
        f"broaden rounds used: {demand.broaden_rounds}",
        f"currency: {pay.currency}; all pay figures are {pay.period}",
        f"postings with usable pay: {pay.postings_with_usable_pay}",
        f"share of relevant postings disclosing pay: {pay.disclosure_share:.0%}",
        f"share of relevant postings with predicted pay: {pay.predicted_share:.0%}",
        f"median pay: {money(pay.median)}",
        (
            f"middle 50% pay: one value only ({money(pay.median)}), because "
            f"{counted(pay.postings_with_usable_pay, 'usable pay figure')} landed on it"
            if pay.median is not None and pay.p25 == pay.p75
            else f"middle 50% pay: {money(pay.p25)} to {money(pay.p75)}"
        ),
        (
            f"lowest and highest usable pay: {money(pay.lowest)}"
            if pay.lowest == pay.highest
            else f"lowest and highest usable pay: {money(pay.lowest)} to {money(pay.highest)}"
        ),
        f"pay note: {pay.note}",
        f"share of relevant postings with extracted skills: {analysis.skills_coverage:.0%}",
        "skills by postings mentioning them: "
        + ", ".join(f"{s.skill} ({s.postings}, {s.share:.0%})" for s in analysis.skills),
    ]
    return "\n".join(lines)


def fallback_draft(
    request: HiringRequest, analysis: MarketAnalysis, rating: str, driver: str
) -> BriefDraft:
    """Prose written from the facts alone, for when the model cannot be called.

    The numbers are still the computed ones; only the sentences are plain.
    """
    demand, pay = analysis.demand, analysis.pay
    summary = (
        f"{demand.postings_relevant} of {demand.postings_fetched} postings fetched over the last "
        f"{demand.search_window_days} days are relevant to {request.role} in {request.location}, "
        f"across {counted(demand.distinct_employers, 'distinct employer')}. "
    )
    if demand.median_age_days is not None:
        summary += f"Median posting age is {shown(demand.median_age_days)} days. "
    summary += pay.note

    if pay.median is None:
        pay_line = f"No relevant posting gave a usable salary, so no band ({pay.note})"
    else:
        pay_line = (
            f"employer-stated pay in {pay.disclosed_count} of "
            f"{counted(demand.postings_relevant, 'relevant posting')} "
            f"({pay.disclosure_share:.0%}); median {pay.currency} {money(pay.median)}, middle 50% "
            f"{money(pay.p25)} to {money(pay.p75)}"
        )
    listed = ", ".join(
        f"{s.skill} in {counted(s.postings, 'posting')}" for s in analysis.skills[:3]
    )
    skills_line = (
        f"Skills were extracted from {analysis.skills_coverage:.0%} of relevant postings; "
        f"most listed: {listed or 'none'}"
    )

    return BriefDraft(
        summary=summary,
        insights=[
            InsightDraft(
                area="demand",
                statement=(
                    f"{demand.postings_relevant} relevant postings out of "
                    f"{demand.postings_fetched} fetched; the top 5 employers account for "
                    f"{demand.top5_share:.0%} of them"
                ),
            ),
            InsightDraft(area="compensation", statement=pay_line),
            InsightDraft(area="skills", statement=skills_line),
        ],
        recommended_title=request.role,
        lead_skills=[s.skill for s in analysis.skills[:5]],
        recommendation_rationale=(
            f"Lead the job description with {', '.join(s.skill for s in analysis.skills[:3])}, "
            "which are the skills current postings ask for most often."
        ),
        outlook_reason=f"Rated {rating} on a {driver}.",
    )


def flag_unverified_numbers(text: str, facts: str) -> list[str]:
    """Numbers the model wrote that the facts do not support.

    Comparison is numeric, so 750000 and 750,000 and 7.5 lakh all match one
    figure, and a rounded restatement is accepted. Anything else is flagged.
    """
    allowed = [_value_of(m) for m in _NUMBER.finditer(facts)]
    allowed += [float(n) for n in range(1, 11)]
    allowed.append(float(datetime.now(timezone.utc).year))

    flagged = []
    for match in _NUMBER.finditer(text):
        value = _value_of(match)
        if not any(abs(value - a) <= max(1e-9, abs(a) * _ROUNDING_TOLERANCE) for a in allowed):
            flagged.append(match.group(0).strip())
    return sorted(set(flagged))


def _evidence(area: str, analysis: MarketAnalysis) -> tuple[int, float, str]:
    demand, pay = analysis.demand, analysis.pay
    if area == "compensation":
        return (
            pay.postings_with_usable_pay,
            pay.disclosure_share,
            f"{counted(pay.postings_with_usable_pay, 'posting')} with usable pay; "
            f"{pay.disclosure_share:.0%} of relevant postings disclose it",
        )
    if area == "skills":
        return (
            demand.postings_relevant,
            analysis.skills_coverage,
            f"{demand.postings_relevant} relevant postings; skills extracted from "
            f"{analysis.skills_coverage:.0%} of them",
        )
    return (
        demand.postings_relevant,
        demand.relevance_share,
        f"{demand.postings_relevant} relevant postings out of {demand.postings_fetched} fetched",
    )


def _caveat(level: str, postings: int, coverage: float) -> str:
    if level == "High":
        return ""
    if level == "Medium":
        return f"Directional: {counted(postings, 'posting')}, {coverage:.0%} coverage of the relevant pool."
    return f"Thin evidence: {counted(postings, 'posting')}, {coverage:.0%} coverage. Treat as a signal only."


def assemble_brief(
    request: HiringRequest,
    analysis: MarketAnalysis,
    draft: BriefDraft,
    qa_log: list[QATurn],
    assumptions: list[str],
    warnings: list[str],
    generated_at: str,
) -> MarketBrief:
    insights: list[Insight] = []
    seen_areas: dict[str, int] = {}
    for item in draft.insights[:6]:
        postings, coverage, evidence = _evidence(item.area, analysis)
        level = confidence_level(postings, coverage)
        area = item.area.strip() or "general"
        seen_areas[area] = seen_areas.get(area, 0) + 1
        label = area if seen_areas[area] == 1 else f"{area} ({seen_areas[area]})"
        insights.append(
            Insight(
                area=label,
                statement=item.statement.strip(),
                postings_behind=postings,
                confidence=level,
                evidence=evidence,
                caveat=_caveat(level, postings, coverage),
            )
        )

    known = {s.skill.lower(): s.skill for s in analysis.skills}
    lead_skills = [known[s.strip().lower()] for s in draft.lead_skills if s.strip().lower() in known]
    if not lead_skills:
        lead_skills = [s.skill for s in analysis.skills[:5]]

    pay = analysis.pay
    if pay.median is None:
        band = f"No band: too few postings disclose pay in {pay.currency}."
    elif pay.p25 == pay.p75:
        band = (
            f"{pay.currency} {money(round_band(pay.median))} per year from a single usable pay "
            "figure, so there is no spread to show"
        )
    else:
        band = (
            f"{pay.currency} {money(round_band(pay.p25))} - {money(round_band(pay.p75))} per year "
            f"(middle 50% of {counted(pay.postings_with_usable_pay, 'posting')} with usable pay)"
        )
    if pay.median is not None and pay.postings_with_usable_pay < MIN_DISCLOSED_FOR_BAND:
        band += (
            f" - indicative only, since fewer than {MIN_DISCLOSED_FOR_BAND} postings in this pool "
            "carry pay, so it is not a band to price a hire on"
        )
    if pay.used_predicted_values:
        band += (
            f" - employer-stated pay in only {counted(pay.disclosed_count, 'posting')} of them; "
            "the rest are Adzuna's predictions"
        )

    rating, driver = outlook_rating(analysis)
    reason = draft.outlook_reason.strip() or f"Rated {rating} on a {driver}."

    return MarketBrief(
        role=request.role,
        location=request.location,
        generated_at=generated_at,
        summary=draft.summary.strip(),
        insights=insights,
        recommendations=Recommendations(
            job_title=draft.recommended_title.strip() or request.role,
            salary_band=band,
            lead_skills=lead_skills[:5],
            rationale=draft.recommendation_rationale.strip(),
        ),
        hiring_outlook=HiringOutlook(rating=rating, reason=reason),
        run_notes=RunNotes(
            questions_asked=[q for turn in qa_log for q in turn["questions"]],
            answers_given=[turn["answer"] for turn in qa_log],
            postings_fetched=analysis.demand.postings_fetched,
            postings_analysed=analysis.demand.postings_relevant,
            assumptions=assumptions,
            warnings=warnings,
        ),
    )
