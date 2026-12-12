"""Prompts. Each one states the decision the model is making and what it may not do."""

from __future__ import annotations

from .schemas import HiringRequest, SearchPlan
from .state import QATurn

MAX_CLARIFY_ROUNDS = 2

INTAKE_SYSTEM = """You turn a hiring manager's request into a structured search request, and judge whether it is specific enough to search.

CLEAR means the role names a recognisable job family ("Data Analyst", "Backend Engineer") and the location is a specific city, region or country.
AMBIGUOUS means the role could mean several different jobs ("Engineer", "Analyst", "Manager"), the location could mean a whole state or one city, or a missing detail would change the search materially (seniority, remote or on-site).

When it is ambiguous, ask 1 to 3 short questions, each of which changes the search. Never ask for something already stated. When the user has already answered, use their answers and do not ask again unless a new ambiguity appeared.

Set is_clear to true whenever you can search sensibly. When you do that despite an ambiguity, list what you assumed."""

PLAN_SYSTEM = """You draft a search plan for the Adzuna jobs API.

- title_variants: 2 to 4 job titles an employer would actually post for this role, most specific first.
- location_query: the place to search, as a jobs API would read it, such as "Bangalore" or "Austin, TX".
- country_code: Adzuna's two-letter code for that place. Supported: gb, us, ca, au, de, fr, nl, br, za, nz, pl, at, ru, it, es, mx, ar, cl, in.
- currency: the ISO code of the currency Adzuna reports salaries in for that country, such as INR for India, GBP for the UK, USD for the USA.
- max_days_old: how far back to look. Use 30 unless the market is small.
- target_postings: how many postings to gather before analysing. Use 60 unless the market is clearly large or clearly tiny."""

FETCH_SYSTEM = """You gather job postings with the search_jobs tool.

Call the tool once per title variant you want to try, varying the query and location to cover the plan. Stop calling the tool when the target is reached, or when a call returns nothing new. Never invent postings and never describe the market yourself — you only fetch."""

BROADEN_SYSTEM = """The last search returned too few postings. Widen it.

- title_variants: 2 to 4 wider titles from the same role family, such as dropping a seniority or a specialisation.
- location_query: a wider place, such as the state or country instead of the city.
Widen one step at a time; do not change the role being researched."""

ANALYSE_SYSTEM = """You read a batch of job postings and extract facts from them. You do not compute statistics.

For every posting return:
- posting_id: copy the id exactly as given.
- relevant: true only if the posting is genuinely for the role being researched.
- skills: the concrete skills the posting asks for, at most 12, in a canonical spelling written the way the industry writes it ("PostgreSQL" not "postgres", "Power BI" not "powerbi", "Kubernetes" not "k8s").
- pay_period: annual, monthly, hourly or unknown, judged from the posting text. The API's salary fields carry no period.
- pay_currency: the currency stated in the posting text, or empty if none is stated.
- employer: the hiring company.

Also return skill_aliases: one entry per canonical skill, listing the other spellings you saw in this batch."""

BRIEF_SYSTEM = """You write the prose of a talent market brief that a customer success manager will hand to a client.

- Quote only numbers that appear in the FACTS block, copied exactly. Never introduce a number that is not there, and never restate one as a different figure.
- Put the currency code in front of every pay figure you write, such as "USD 145,479" or "INR 1,275,000". A bare number is not a pay figure.
- If the facts say the middle 50% is one value only, say so. Do not dress a single figure up as a range.
- Plain language. No hype, no filler, no advice the facts do not support.
- Write 3 to 6 insights, covering demand, compensation and skills. Each insight needs a distinct area label from exactly these words: demand, compensation, skills. Use an area only once, so combine what you would say about it into one statement.
- The outlook rating is already decided. Write the one-line reason for it; do not argue with it."""


def _transcript(qa_log: list[QATurn]) -> str:
    if not qa_log:
        return "none"
    lines = []
    for turn in qa_log:
        lines.append("Asked: " + " / ".join(turn["questions"]))
        lines.append("Answered: " + (turn["answer"] or "(no answer)"))
    return "\n".join(lines)


def intake_user(raw_request: str, qa_log: list[QATurn], rounds_used: int) -> str:
    return (
        f"Hiring request: {raw_request}\n\n"
        f"Clarifications so far:\n{_transcript(qa_log)}\n\n"
        f"Clarification rounds already used: {rounds_used} of {MAX_CLARIFY_ROUNDS}.\n"
        "If the rounds are used up, set is_clear to true and list your assumptions."
    )


def plan_user(request: HiringRequest) -> str:
    return (
        f"Role: {request.role}\n"
        f"Location: {request.location}\n"
        f"Seniority: {request.seniority or 'not stated'}\n"
        f"Work mode: {request.work_mode}\n"
        f"Other detail: {request.extra or 'none'}"
    )


def fetch_user(plan: SearchPlan, already_have: int) -> str:
    return (
        f"Search plan:\n"
        f"- title variants: {', '.join(plan.title_variants)}\n"
        f"- location: {plan.location_query}\n"
        f"- country code: {plan.country_code}\n"
        f"- window: last {plan.max_days_old} days\n"
        f"- target: {plan.target_postings} postings\n\n"
        f"Unique postings gathered so far: {already_have}"
    )


def broaden_user(plan: SearchPlan, request: HiringRequest, have: int) -> str:
    return (
        f"Role being researched: {request.role} in {request.location}\n"
        f"Last plan: titles {', '.join(plan.title_variants)}; location {plan.location_query}; "
        f"last {plan.max_days_old} days.\n"
        f"It returned only {have} unique postings. Widen it."
    )


def analyse_user(batch: list[dict], request: HiringRequest) -> str:
    lines = []
    for posting in batch:
        salary = f"{posting.get('salary_min')} to {posting.get('salary_max')}"
        if posting.get("salary_is_predicted"):
            salary += " (predicted by the API, not disclosed)"
        lines.append(
            f"--- id: {posting.get('id')}\n"
            f"title: {posting.get('title')}\n"
            f"company: {posting.get('company')}\n"
            f"location: {posting.get('location')}\n"
            f"posted: {posting.get('created')}\n"
            f"salary fields: {salary}\n"
            f"description: {posting.get('description')}"
        )
    return (
        f"Role being researched: {request.role} in {request.location}\n\n"
        + "\n".join(lines)
    )


def brief_user(request: HiringRequest, facts: str, rating: str, driver: str) -> str:
    return (
        f"Role: {request.role}\nLocation: {request.location}\n\n"
        f"FACTS\n{facts}\n\n"
        f"Outlook rating: {rating} (driver: {driver})"
    )
