r"""Per-JD LangGraph: Agent 1 = function-aware skill extraction.

Flow:
    START -> align -> (aligned?) -> extract -> END
                          \-> (not aligned) -> END   (record skipped)

Normalization (Agent 2) and aggregation/prevalence (Agent 3) are GLOBAL steps that
run over all records after this graph, so they are not part of this per-record graph.
"""
from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from .nodes import agent1_align, agent2_extract, route_after_alignment
from .state import JDState


def build_graph():
    g = StateGraph(JDState)

    g.add_node("align", agent1_align)
    g.add_node("extract", agent2_extract)

    g.add_edge(START, "align")
    g.add_conditional_edges(
        "align",
        route_after_alignment,
        {"extract": "extract", "skip": END},
    )
    g.add_edge("extract", END)
    return g.compile()


@lru_cache
def get_graph():
    return build_graph()
