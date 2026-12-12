"""Graph nodes. Each one returns a partial state update and nothing else."""

from __future__ import annotations

from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from .llm import call_with_backoff, get_model, structured
from .market import (
    assemble_brief,
    build_analysis,
    counted,
    dedupe,
    facts_block,
    fallback_draft,
    flag_unverified_numbers,
    is_vague_answer,
    make_batches,
    outlook_rating,
)
from .prompts import (
    ANALYSE_SYSTEM,
    BRIEF_SYSTEM,
    BROADEN_SYSTEM,
    FETCH_SYSTEM,
    INTAKE_SYSTEM,
    MAX_CLARIFY_ROUNDS,
    PLAN_SYSTEM,
    analyse_user,
    brief_user,
    broaden_user,
    fetch_user,
    intake_user,
    plan_user,
)
from .schemas import (
    BatchFindings,
    BriefDraft,
    BroadenedSearch,
    IntakeResult,
    MarketBrief,
    SearchPlan,
)
from .state import MarketScoutState, QATurn
from .tools import search_jobs

MAX_TOOL_ROUNDS = 4
MAX_BROADEN_ROUNDS = 2
HARD_POSTING_CAP = 250

SUPPORTED_COUNTRIES = {
    "gb", "us", "ca", "au", "de", "fr", "nl", "br", "za", "nz",
    "pl", "at", "ru", "it", "es", "mx", "ar", "cl", "in",
}
CURRENCY_BY_COUNTRY = {
    "gb": "GBP", "us": "USD", "ca": "CAD", "au": "AUD", "de": "EUR", "fr": "EUR",
    "nl": "EUR", "br": "BRL", "za": "ZAR", "nz": "NZD", "pl": "PLN", "at": "EUR",
    "ru": "RUB", "it": "EUR", "es": "EUR", "mx": "MXN", "ar": "ARS", "cl": "CLP",
    "in": "INR",
}
COUNTRY_HINTS = {
    "india": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in",
    "hyderabad": "in", "pune": "in", "chennai": "in",
    "united kingdom": "gb", "uk": "gb", "london": "gb", "manchester": "gb",
    "united states": "us", "usa": "us", "austin": "us", "new york": "us",
    "san francisco": "us", "seattle": "us", "texas": "us", "california": "us",
    "canada": "ca", "toronto": "ca", "australia": "au", "sydney": "au",
    "germany": "de", "berlin": "de", "france": "fr", "paris": "fr",
    "netherlands": "nl", "amsterdam": "nl", "brazil": "br", "south africa": "za",
    "new zealand": "nz", "poland": "pl", "austria": "at", "russia": "ru",
    "italy": "it", "spain": "es", "mexico": "mx", "argentina": "ar", "chile": "cl",
}


def _merge_unique(existing: list[str], extra: list[str]) -> list[str]:
    merged = list(existing)
    for item in extra:
        if item and item not in merged:
            merged.append(item)
    return merged


# --- step 1 and 2: intake, then the pause -----------------------------------


def intake(state: MarketScoutState) -> dict:
    rounds = state.get("clarify_rounds", 0)
    warnings = list(state.get("warnings", []))
    result = structured(
        IntakeResult,
        [
            SystemMessage(INTAKE_SYSTEM),
            HumanMessage(intake_user(state["raw_request"], state.get("qa_log", []), rounds)),
        ],
    )
    request = result.request
    clarity = result.clarity.model_copy(
        update={"questions": [q.strip() for q in result.clarity.questions if q.strip()][:3]}
    )
    assumptions = _merge_unique(state.get("assumptions", []), clarity.assumptions)

    if not request.role.strip():
        request = request.model_copy(update={"role": state["raw_request"].strip()[:80]})
        clarity = clarity.model_copy(
            update={
                "is_clear": False,
                "questions": ["Which role should I search for?"],
                "reason": "The request did not name a role.",
            }
        )
        warnings.append("The request did not name a role, so the raw text was searched as the title.")

    already_asked = {q for turn in state.get("qa_log", []) for q in turn["questions"]}
    if clarity.questions and not any(q not in already_asked for q in clarity.questions):
        # Every question on the list was put already and did not resolve, so
        # asking again would only burn a round.
        clarity = clarity.model_copy(
            update={
                "is_clear": True,
                "questions": [],
                "reason": f"{clarity.reason} Proceeding: the same questions were already asked.",
            }
        )
        assumptions = _merge_unique(
            assumptions,
            ["The open questions went unanswered, so the broadest reading of the request was searched."],
        )
    else:
        clarity = clarity.model_copy(
            update={"questions": [q for q in clarity.questions if q not in already_asked]}
        )

    if not clarity.is_clear and rounds >= MAX_CLARIFY_ROUNDS:
        clarity = clarity.model_copy(
            update={
                "is_clear": True,
                "questions": [],
                "reason": f"{clarity.reason} Proceeding: clarification rounds are used up.",
            }
        )
        assumptions = _merge_unique(
            assumptions,
            ["Clarification rounds were used up, so the broadest reading of the request was searched."],
        )

    return {
        "request": request,
        "clarity": clarity,
        "assumptions": assumptions,
        "warnings": warnings,
    }


def ask_user(state: MarketScoutState) -> dict:
    clarity = state["clarity"]
    answer = interrupt(
        {"questions": clarity.questions, "round": state.get("clarify_rounds", 0) + 1}
    )
    text = answer if isinstance(answer, str) else str(answer)
    vague = is_vague_answer(text)
    turn: QATurn = {"questions": list(clarity.questions), "answer": text.strip(), "vague": vague}

    warnings = list(state.get("warnings", []))
    if vague:
        warnings.append("The clarifying question was not answered, so the agent chose an interpretation.")

    return {
        "qa_log": list(state.get("qa_log", [])) + [turn],
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        "warnings": warnings,
    }


# --- step 3: plan, fetch, broaden ------------------------------------------


def _normalise_plan(plan: SearchPlan, state: MarketScoutState) -> tuple[SearchPlan, list[str]]:
    request = state["request"]
    warnings = list(state.get("warnings", []))

    titles = [t.strip() for t in plan.title_variants if t.strip()][:4] or [request.role]

    code = (plan.country_code or "").strip().lower()
    if code not in SUPPORTED_COUNTRIES:
        lowered = request.location.lower()
        guessed = next((v for k, v in COUNTRY_HINTS.items() if k in lowered), code)
        if guessed != code:
            warnings.append(f"Country code '{code}' is not supported by Adzuna; used '{guessed}'.")
        code = guessed
    if code not in SUPPORTED_COUNTRIES:
        warnings.append(f"Country code '{code}' is not one Adzuna supports; the search may fail.")

    currency = CURRENCY_BY_COUNTRY.get(code, (plan.currency or "USD").strip().upper())
    if request.currency and request.currency.strip().upper() != currency:
        warnings.append(
            f"Pay is reported in {currency} because that is what the jobs API returns for "
            f"'{code}', not the {request.currency.strip().upper()} you asked for."
        )

    return (
        plan.model_copy(
            update={
                "title_variants": titles,
                "country_code": code,
                "currency": currency,
                "max_days_old": max(1, min(plan.max_days_old or 30, 180)),
                "target_postings": max(20, min(plan.target_postings or 60, 200)),
            }
        ),
        warnings,
    )


def plan_search(state: MarketScoutState) -> dict:
    result = structured(
        SearchPlan,
        [SystemMessage(PLAN_SYSTEM), HumanMessage(plan_user(state["request"]))],
    )
    plan, warnings = _normalise_plan(result, state)
    return {"plan": plan, "warnings": warnings}


def _tool_summary(result: dict, added: int, total: int) -> str:
    if not result.get("ok"):
        return f"Search failed: {result.get('error')}. Try different arguments, or stop."
    titles = [p.get("title", "") for p in result.get("postings", [])[:5]]
    return (
        f"Fetched {counted(len(result.get('postings', [])), 'posting')}, {added} of them new. "
        f"Unique postings gathered: {total}. The API reports {result.get('available', 0)} "
        f"matches in total. Sample titles: {', '.join(t for t in titles if t)}"
    )


def fetch_postings(state: MarketScoutState) -> dict:
    plan = state["plan"]
    postings = list(state.get("postings", []))
    warnings = list(state.get("warnings", []))
    model = get_model().bind_tools([search_jobs])
    messages = [SystemMessage(FETCH_SYSTEM), HumanMessage(fetch_user(plan, len(postings)))]

    for _ in range(MAX_TOOL_ROUNDS):
        if len(postings) >= min(plan.target_postings, HARD_POSTING_CAP):
            break
        reply = call_with_backoff(model.invoke, messages)
        messages.append(reply)
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:
            # The plan supplies defaults so a sloppy tool call still searches the right market.
            args = {
                "query": plan.title_variants[0],
                "location": plan.location_query,
                "country_code": plan.country_code,
                "max_days_old": plan.max_days_old,
                **dict(call.get("args") or {}),
            }
            if not str(args.get("query", "")).strip():
                args["query"] = plan.title_variants[0]
            try:
                result = search_jobs.invoke(args)
            except Exception as exc:
                warnings.append(f"Rejected a malformed tool call for '{args.get('query')}': {exc}")
                result = {"ok": False, "error": str(exc), "postings": []}
            if not result.get("ok"):
                warnings.append(
                    f"Job search failed for '{args.get('query')}' in '{args.get('location')}': "
                    f"{result.get('error')}"
                )
            before = len(postings)
            postings = dedupe(postings + result.get("postings", []))
            messages.append(
                ToolMessage(
                    content=_tool_summary(result, len(postings) - before, len(postings)),
                    tool_call_id=call["id"],
                )
            )
        if len(postings) >= HARD_POSTING_CAP:
            warnings.append(f"Stopped at the {HARD_POSTING_CAP}-posting cap to bound cost.")
            break

    return {"postings": postings, "warnings": warnings}


def broaden_search(state: MarketScoutState) -> dict:
    plan = state["plan"]
    have = len(state.get("postings", []))
    wider = structured(
        BroadenedSearch,
        [
            SystemMessage(BROADEN_SYSTEM),
            HumanMessage(broaden_user(plan, state["request"], have)),
        ],
    )
    titles = _merge_unique(plan.title_variants, [t.strip() for t in wider.title_variants if t.strip()])[:6]
    location = wider.location_query.strip() or plan.location_query
    rounds = state.get("broaden_count", 0) + 1
    new_plan = plan.model_copy(
        update={
            "title_variants": titles,
            "location_query": location,
            "max_days_old": min(180, plan.max_days_old * 3),
        }
    )
    warnings = list(state.get("warnings", []))
    warnings.append(
        f"Broaden round {rounds}: only {counted(have, 'posting')} so far, so the window widened to "
        f"{new_plan.max_days_old} days and the search moved to '{location}'."
    )
    return {"plan": new_plan, "broaden_count": rounds, "warnings": warnings}


# --- step 4: analyse and merge ---------------------------------------------


def analyse_batches(state: MarketScoutState) -> dict:
    request = state["request"]
    batches = make_batches(state["postings"])
    warnings = list(state.get("warnings", []))
    findings: list[BatchFindings] = []

    for index, batch in enumerate(batches, start=1):
        try:
            result = structured(
                BatchFindings,
                [SystemMessage(ANALYSE_SYSTEM), HumanMessage(analyse_user(batch, request))],
            )
        except Exception as exc:
            warnings.append(f"Batch {index} of {len(batches)} could not be analysed: {exc}")
            continue
        valid_ids = {str(p.get("id")) for p in batch}
        kept = [f for f in result.findings if f.posting_id in valid_ids]
        if len(kept) < len(result.findings):
            warnings.append(
                f"Batch {index}: dropped {counted(len(result.findings) - len(kept), 'finding')} that "
                "matched no posting id."
            )
        findings.append(BatchFindings(findings=kept, skill_aliases=result.skill_aliases))

    if not findings:
        warnings.append("No batch could be analysed, so nothing in this brief is evidence-backed.")

    return {"batch_findings": findings, "warnings": warnings}


def merge_analysis(state: MarketScoutState) -> dict:
    request = state["request"]
    analysis = build_analysis(
        postings=state["postings"],
        batch_findings=state.get("batch_findings", []),
        plan=state["plan"],
        broaden_rounds=state.get("broaden_count", 0),
        role=request.role,
        location=request.location,
    )
    return {"analysis": analysis}


# --- step 5: the brief ------------------------------------------------------


def _draft_text(draft: BriefDraft) -> str:
    parts = [draft.summary, draft.recommendation_rationale, draft.outlook_reason]
    parts += [f"{i.area}: {i.statement}" for i in draft.insights]
    return "\n".join(parts)


def write_brief(state: MarketScoutState) -> dict:
    request, analysis = state["request"], state["analysis"]
    warnings = list(state.get("warnings", []))
    facts = facts_block(analysis)
    rating, driver = outlook_rating(analysis)

    messages = [
        SystemMessage(BRIEF_SYSTEM),
        HumanMessage(brief_user(request, facts, rating, driver)),
    ]
    try:
        draft = structured(BriefDraft, messages)
    except Exception as exc:
        return {
            "brief": _fallback_brief(state, analysis, request, rating, driver, warnings, exc)
        }

    unverified = flag_unverified_numbers(_draft_text(draft), facts)
    if unverified:
        messages.append(
            HumanMessage(
                f"Your draft was:\n{_draft_text(draft)}\n\n"
                f"These numbers do not appear in the FACTS block: {', '.join(unverified)}. "
                "Rewrite it using only the facts."
            )
        )
        try:
            draft = structured(BriefDraft, messages)
        except Exception as exc:
            return {
                "brief": _fallback_brief(state, analysis, request, rating, driver, warnings, exc)
            }
        unverified = flag_unverified_numbers(_draft_text(draft), facts)
        if unverified:
            warnings.append(
                "The brief quotes numbers that no posting supports: "
                f"{', '.join(unverified)}. Check them before sharing."
            )

    brief = assemble_brief(
        request=request,
        analysis=analysis,
        draft=draft,
        qa_log=state.get("qa_log", []),
        assumptions=state.get("assumptions", []),
        warnings=warnings,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return {"brief": brief}


def _fallback_brief(state, analysis, request, rating, driver, warnings, exc) -> MarketBrief:
    """Keep the numbers and lose the prose rather than losing the run."""
    warnings.append(
        f"The prose model could not be reached ({type(exc).__name__}), so these sentences were "
        "written from the computed facts rather than by the model. The numbers are unaffected."
    )
    return assemble_brief(
        request=request,
        analysis=analysis,
        draft=fallback_draft(request, analysis, rating, driver),
        qa_log=state.get("qa_log", []),
        assumptions=state.get("assumptions", []),
        warnings=warnings,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


# --- routing ----------------------------------------------------------------


def route_after_intake(state: MarketScoutState) -> str:
    return "plan_search" if state["clarity"].is_clear else "ask_user"


def route_after_fetch(state: MarketScoutState) -> str:
    if len(state.get("postings", [])) >= state["plan"].target_postings:
        return "analyse_batches"
    if state.get("broaden_count", 0) >= MAX_BROADEN_ROUNDS:
        return "analyse_batches"
    return "broaden_search"
