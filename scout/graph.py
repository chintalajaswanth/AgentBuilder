"""The graph: eight nodes, two routing decisions, one checkpointer.

    intake ─┬─(clear)──────────────► plan_search ─► fetch_postings ─┬─(enough)─► analyse_batches
            └─(ambiguous)─► ask_user ─► intake                        └─(too few)─► broaden_search ─► fetch_postings
                                                                          │
                          analyse_batches ─► merge_analysis ─► write_brief ─► END
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from . import schemas
from .nodes import (
    analyse_batches,
    ask_user,
    broaden_search,
    fetch_postings,
    intake,
    merge_analysis,
    plan_search,
    route_after_fetch,
    route_after_intake,
    write_brief,
)
from .state import MarketScoutState

# Only our own models are allowed to come back out of a checkpoint.
STATE_MODELS = [
    schemas.HiringRequest,
    schemas.ClarityCheck,
    schemas.SearchPlan,
    schemas.BatchFindings,
    schemas.PostingFinding,
    schemas.SkillAlias,
    schemas.MarketAnalysis,
    schemas.MarketBrief,
]


def build_graph():
    graph = StateGraph(MarketScoutState)
    graph.add_node("intake", intake)
    graph.add_node("ask_user", ask_user)
    graph.add_node("plan_search", plan_search)
    graph.add_node("fetch_postings", fetch_postings)
    graph.add_node("broaden_search", broaden_search)
    graph.add_node("analyse_batches", analyse_batches)
    graph.add_node("merge_analysis", merge_analysis)
    graph.add_node("write_brief", write_brief)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake",
        route_after_intake,
        {"plan_search": "plan_search", "ask_user": "ask_user"},
    )
    graph.add_edge("ask_user", "intake")
    graph.add_edge("plan_search", "fetch_postings")
    graph.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"analyse_batches": "analyse_batches", "broaden_search": "broaden_search"},
    )
    graph.add_edge("broaden_search", "fetch_postings")
    graph.add_edge("analyse_batches", "merge_analysis")
    graph.add_edge("merge_analysis", "write_brief")
    graph.add_edge("write_brief", END)

    checkpointer = MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_MODELS))
    return graph.compile(checkpointer=checkpointer)
