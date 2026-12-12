"""The graph state. One TypedDict, one field per thing the graph needs to carry.

Nodes return partial dicts; LangGraph merges them by overwriting, so no field
needs a reducer — the graph is linear apart from two loops, and each loop
rewrites the whole list it owns.
"""

from __future__ import annotations

from typing import TypedDict

from .schemas import (
    BatchFindings,
    ClarityCheck,
    HiringRequest,
    MarketAnalysis,
    MarketBrief,
    SearchPlan,
)


class QATurn(TypedDict):
    questions: list[str]
    answer: str
    vague: bool


class MarketScoutState(TypedDict, total=False):
    # What the user typed, never rewritten — the audit trail for run notes.
    raw_request: str

    # Step 1-2: the request as the model understood it, refined after each answer.
    request: HiringRequest
    clarity: ClarityCheck
    clarify_rounds: int
    qa_log: list[QATurn]
    assumptions: list[str]

    # Step 3: the search plan, and the postings gathered under it.
    plan: SearchPlan
    broaden_count: int
    postings: list[dict]

    # Step 4: per-batch extractions, then the merged numbers.
    batch_findings: list[BatchFindings]
    analysis: MarketAnalysis

    # Step 5: the finished brief.
    brief: MarketBrief

    # Anything a reader should know before trusting the brief.
    warnings: list[str]
