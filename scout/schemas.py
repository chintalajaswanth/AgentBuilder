"""Schemas, split by who is allowed to produce the values.

Model-filled drafts (`IntakeResult`, `SearchPlan`, `BroadenedSearch`,
`BatchFindings`, `BriefDraft`) are flat and use empty strings instead of
Optional, because Gemini's response schema rejects union types more often than
Pydantic does. Computed results (`MarketAnalysis`, `MarketBrief`) are built in
scout/market.py — the model never writes a number into them directly.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
PayPeriod = Literal["annual", "monthly", "hourly", "unknown"]
InsightArea = Literal["demand", "compensation", "skills"]


# --- model-filled drafts ---------------------------------------------------


class HiringRequest(BaseModel):
    role: str = Field(description="Job title or role family, as specific as the user allowed")
    location: str = Field(description="City, region or country to search in")
    seniority: str = Field(default="", description="e.g. junior, senior, lead; empty if not stated")
    work_mode: Literal["remote", "hybrid", "on-site", "unspecified"] = "unspecified"
    currency: str = Field(default="", description="ISO code if the user asked for one, else empty")
    extra: str = Field(default="", description="Any other detail the user gave")


class ClarityCheck(BaseModel):
    is_clear: bool
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 questions, only when the request is ambiguous",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="What you assumed, when you proceeded despite ambiguity",
    )
    reason: str = Field(description="One sentence on why the request is or is not clear")


class IntakeResult(BaseModel):
    request: HiringRequest
    clarity: ClarityCheck


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job titles an employer would post, most specific first")
    location_query: str = Field(description="The place to search, as a jobs API would read it")
    country_code: str = Field(description="Adzuna two-letter country code, e.g. in, gb, us")
    currency: str = Field(description="ISO currency code Adzuna reports salaries in for that country")
    max_days_old: int = Field(description="How many days back to search")
    target_postings: int = Field(description="How many postings to gather before analysing")
    rationale: str


class BroadenedSearch(BaseModel):
    title_variants: list[str] = Field(description="2-4 wider titles for the same role family")
    location_query: str = Field(description="A wider place to search, e.g. the region instead of the city")
    rationale: str


class PostingFinding(BaseModel):
    posting_id: str = Field(description="Copy the posting id exactly as given")
    relevant: bool = Field(description="True only if this posting is genuinely for the role being researched")
    skills: list[str] = Field(description="At most 12 concrete skills, in canonical spelling")
    pay_period: PayPeriod = Field(description="Pay period judged from the posting text")
    pay_currency: str = Field(description="Currency stated in the posting text, empty if none")
    employer: str


class SkillAlias(BaseModel):
    canonical: str = Field(description="Canonical spelling, e.g. PostgreSQL")
    variants: list[str] = Field(description="Other spellings seen in the batch, e.g. Postgres")


class BatchFindings(BaseModel):
    findings: list[PostingFinding]
    skill_aliases: list[SkillAlias] = Field(
        default_factory=list,
        description="Spelling variants to merge, one entry per canonical skill",
    )


class InsightDraft(BaseModel):
    area: InsightArea
    statement: str = Field(description="One sentence, using only numbers from the FACTS block")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[InsightDraft] = Field(
        description="3-6 findings. Use each area at most once, so no two headings repeat."
    )
    recommended_title: str
    lead_skills: list[str] = Field(description="Skills the job description should lead with, from FACTS only")
    recommendation_rationale: str
    outlook_reason: str = Field(description="One line supporting the outlook rating you were given")


# --- computed results ------------------------------------------------------


class EmployerCount(BaseModel):
    name: str
    postings: int


class DemandStats(BaseModel):
    postings_fetched: int
    postings_relevant: int
    relevance_share: float
    median_age_days: float | None
    share_last_7_days: float | None
    distinct_employers: int
    top_employers: list[EmployerCount]
    top5_share: float
    search_window_days: int
    broaden_rounds: int


class PayStats(BaseModel):
    currency: str
    period: str
    postings_with_usable_pay: int
    disclosed_count: int
    disclosure_share: float
    predicted_share: float
    used_predicted_values: bool
    median: float | None
    p25: float | None
    p75: float | None
    lowest: float | None
    highest: float | None
    excluded_other_currency: int
    excluded_unusable: int
    note: str


class SkillCount(BaseModel):
    skill: str
    postings: int
    share: float


class MarketAnalysis(BaseModel):
    role: str
    location: str
    demand: DemandStats
    pay: PayStats
    skills: list[SkillCount]
    skills_coverage: float


class Insight(BaseModel):
    # str, not InsightArea: assemble_brief numbers a repeated area so two headings
    # never collide in the Markdown.
    area: str
    statement: str
    postings_behind: int
    confidence: Confidence
    evidence: str
    caveat: str


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    lead_skills: list[str]
    rationale: str


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[str]
    answers_given: list[str]
    postings_fetched: int
    postings_analysed: int
    assumptions: list[str]
    warnings: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
