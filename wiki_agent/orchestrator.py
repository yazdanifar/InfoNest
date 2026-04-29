"""LangGraph-based outer orchestrator for multi-entity Wikipedia QA execution.

The outer graph mirrors the inner ToC subgraph as a LangGraph `StateGraph`:

    START -> guard -> (blocked? END) -> plan -> [Send fan-out] -> run_subquery* -> aggregate -> END
"""

from __future__ import annotations

import logging
import os
import time
from operator import add
from typing import Annotated, Any, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.constants import Send
from langgraph.graph import END, START, StateGraph

from wiki_agent.graph import build_subquery_qa_graph
from wiki_agent.nodes import POLICY_REFUSAL_MESSAGE, build_planner_tools
from wiki_agent.state import AgentState, AggregateSubResult, Citation

logger = logging.getLogger("wiki_agent.orchestrator")


class PlannedSubQuery(TypedDict):
    sub_query: str
    sub_question: str


class SubResult(TypedDict, total=False):
    sub_query: str
    sub_question: str
    article_title: str | None
    answer: str
    citations: list[Citation]
    elapsed_ms: int
    read_sections_count: int
    iterations: int | None
    state: dict[str, Any]


class OuterState(TypedDict, total=False):
    question: str
    max_iterations: int
    max_sections_total: int
    section_char_limit: int

    guard_blocked: bool
    guard_rationale: str
    sensitive_entities: list[str]

    planner_rationale: str
    sub_queries: list[PlannedSubQuery]

    # Reducer required because parallel `run_subquery` branches all append here.
    sub_results: Annotated[list[SubResult], add]

    final_answer: str
    citations: list[Citation]
    article_title: str | None
    read_sections: dict[int, Any]
    iterations: int | None
    route: str


def _normalize_citations(article_title: str, raw_citations: list[dict]) -> list[Citation]:
    return [
        {
            "section_title": (citation.get("section_title") or "").strip(),
            "anchor": (citation.get("anchor") or "").strip(),
            "article_title": article_title,
        }
        for citation in raw_citations
    ]


def build_outer_graph(*, max_concurrent_wiki_requests: int = 4):
    """Compile the outer LangGraph that orchestrates the inner ToC subgraph."""
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    llm = ChatOpenAI(model=model_name, temperature=0)
    planner_tools = build_planner_tools(llm)
    subquery_qa_graph_app = build_subquery_qa_graph(
        max_concurrent_wiki_requests=max_concurrent_wiki_requests
    )

    async def guard_node(state: OuterState) -> dict:
        question = state["question"]
        guard_result = await planner_tools.guard_query(question)
        if guard_result.is_blocked:
            logger.info("guard_node: blocked by guard policy")
            return {
                "guard_blocked": True,
                "guard_rationale": guard_result.rationale,
                "sensitive_entities": guard_result.sensitive_entities,
                "final_answer": POLICY_REFUSAL_MESSAGE,
                "citations": [],
                "planner_rationale": "Skipped planning because guard policy blocked the question.",
                "route": "guard_blocked",
            }
        return {
            "guard_blocked": False,
            "guard_rationale": guard_result.rationale,
            "sensitive_entities": guard_result.sensitive_entities,
        }

    async def plan_node(state: OuterState) -> dict:
        question = state["question"]
        plan = await planner_tools.plan_query(question)
        items: list[PlannedSubQuery] = [
            {"sub_query": item.sub_query, "sub_question": item.sub_question}
            for item in plan.sub_queries
        ]
        if not items:
            items = [{"sub_query": question, "sub_question": question}]
        logger.info(
            "plan_node: planner created %d sub-queries rationale=%r",
            len(items),
            plan.rationale,
        )
        return {
            "sub_queries": items,
            "planner_rationale": plan.rationale,
        }

    async def run_subquery_node(state: dict) -> dict:
        # Invoked once per `Send`. The dispatched payload contains the sub-query
        # plus the shared per-run parameters needed by the inner subgraph.
        sub_query = state["sub_query"]
        sub_question = state["sub_question"]
        started_at = time.perf_counter()
        logger.info("run_subquery_node: subgraph start sub_query=%r", sub_query)
        initial_state: AgentState = {
            "question": sub_question,
            "sub_query": sub_query,
            "sub_question": sub_question,
            "guard_blocked": False,
            "guard_rationale": state.get("guard_rationale", ""),
            "sensitive_entities": state.get("sensitive_entities", []),
            "max_iterations": state.get("max_iterations", 3),
            "max_sections_total": state.get("max_sections_total", 12),
            "section_char_limit": state.get("section_char_limit", 6000),
            "read_sections": {},
        }
        result = await subquery_qa_graph_app.ainvoke(initial_state)
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        article_title = (result.get("article_title") or "").strip()
        normalized_citations = _normalize_citations(article_title, result.get("citations", []))
        read_sections_count = len(result.get("read_sections", {}))
        iterations = result.get("iterations")
        logger.info(
            "run_subquery_node: subgraph done sub_query=%r article=%r elapsed_ms=%d read_sections=%d iterations=%s citations=%d",
            sub_query,
            result.get("article_title"),
            elapsed_ms,
            read_sections_count,
            iterations,
            len(normalized_citations),
        )
        sub_result: SubResult = {
            "sub_query": sub_query,
            "sub_question": sub_question,
            "article_title": result.get("article_title"),
            "answer": (result.get("final_answer") or "").strip(),
            "citations": normalized_citations,
            "elapsed_ms": elapsed_ms,
            "read_sections_count": read_sections_count,
            "iterations": iterations,
            "state": dict(result),
        }
        return {"sub_results": [sub_result]}

    async def aggregate_node(state: OuterState) -> dict:
        sub_results = state.get("sub_results", [])
        question = state["question"]

        if len(sub_results) == 1:
            only = sub_results[0]
            inner_state = only.get("state") or {}
            logger.info(
                "aggregate_node: single subgraph passthrough article=%r",
                only.get("article_title"),
            )
            return {
                "final_answer": only.get("answer", ""),
                "citations": list(only.get("citations", [])),
                "article_title": only.get("article_title"),
                "iterations": only.get("iterations"),
                "read_sections": inner_state.get("read_sections", {}),
                "route": inner_state.get("route", "synthesize"),
            }

        aggregate_inputs: list[AggregateSubResult] = [
            {
                "sub_query": item["sub_query"],
                "sub_question": item["sub_question"],
                "article_title": item.get("article_title"),
                "answer": item.get("answer", ""),
                "citations": item.get("citations", []),
            }
            for item in sub_results
        ]
        aggregate_result = await planner_tools.aggregate(question, aggregate_inputs)
        total_elapsed_ms = sum(item.get("elapsed_ms", 0) for item in sub_results)
        avg_elapsed_ms = int(total_elapsed_ms / len(sub_results)) if sub_results else 0
        logger.info(
            "aggregate_node: fanout summary subgraphs=%d total_elapsed_ms=%d avg_elapsed_ms=%d citations=%d",
            len(sub_results),
            total_elapsed_ms,
            avg_elapsed_ms,
            len(aggregate_result.get("citations", [])),
        )
        return {
            "final_answer": aggregate_result.get("final_answer", ""),
            "citations": aggregate_result.get("citations", []),
            "route": "aggregated",
        }

    def _route_after_guard(state: OuterState) -> str:
        return "blocked" if state.get("guard_blocked") else "plan"

    def _fanout_subqueries(state: OuterState):
        items = state.get("sub_queries", [])
        return [
            Send(
                "run_subquery",
                {
                    "sub_query": item["sub_query"],
                    "sub_question": item["sub_question"],
                    "guard_rationale": state.get("guard_rationale", ""),
                    "sensitive_entities": state.get("sensitive_entities", []),
                    "max_iterations": state.get("max_iterations", 3),
                    "max_sections_total": state.get("max_sections_total", 12),
                    "section_char_limit": state.get("section_char_limit", 6000),
                },
            )
            for item in items
        ]

    graph = StateGraph(OuterState)
    graph.add_node("guard", guard_node)
    graph.add_node("plan", plan_node)
    graph.add_node("run_subquery", run_subquery_node)
    graph.add_node("aggregate", aggregate_node)

    graph.add_edge(START, "guard")
    graph.add_conditional_edges(
        "guard",
        _route_after_guard,
        {"blocked": END, "plan": "plan"},
    )
    graph.add_conditional_edges("plan", _fanout_subqueries, ["run_subquery"])
    graph.add_edge("run_subquery", "aggregate")
    graph.add_edge("aggregate", END)

    logger.debug("build_outer_graph: outer LangGraph compiled")
    return graph.compile()


async def run_question_async(
    question: str,
    *,
    max_iterations: int = 3,
    max_sections_total: int = 12,
    section_char_limit: int = 6000,
    max_parallel_subqueries: int = 4,
) -> dict[str, Any]:
    """Compile and invoke the outer LangGraph for the given question."""
    wiki_request_concurrency = max(1, max_parallel_subqueries)
    app = build_outer_graph(max_concurrent_wiki_requests=wiki_request_concurrency)

    initial_outer: OuterState = {
        "question": question,
        "max_iterations": max_iterations,
        "max_sections_total": max_sections_total,
        "section_char_limit": section_char_limit,
        "sub_results": [],
    }
    result = await app.ainvoke(initial_outer)

    sub_results = result.get("sub_results", [])
    payload: dict[str, Any] = {
        "question": question,
        "guard_blocked": result.get("guard_blocked", False),
        "guard_rationale": result.get("guard_rationale", ""),
        "sensitive_entities": result.get("sensitive_entities", []),
        "final_answer": result.get("final_answer", ""),
        "citations": result.get("citations", []),
        "sub_results": [
            {
                "sub_query": item["sub_query"],
                "sub_question": item["sub_question"],
                "article_title": item.get("article_title"),
                "answer": item.get("answer", ""),
                "citations": item.get("citations", []),
            }
            for item in sub_results
        ],
        "planner_rationale": result.get("planner_rationale", ""),
    }
    if "route" in result:
        payload["route"] = result["route"]
    if result.get("article_title") is not None:
        payload["article_title"] = result.get("article_title")
    if result.get("iterations") is not None:
        payload["iterations"] = result.get("iterations")
    if result.get("read_sections"):
        payload["read_sections"] = result.get("read_sections")
    return payload
