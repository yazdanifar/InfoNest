"""Graph builder for the ToC-aware Wikipedia QA agent."""

from __future__ import annotations

import logging
import os
import asyncio

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from wiki_agent.logging_utils import setup_logging
from wiki_agent.nodes import POLICY_REFUSAL_MESSAGE, build_planner_tools, build_subquery_qa_nodes
from wiki_agent.state import AgentState
from wiki_agent.wikipedia import DEFAULT_USER_AGENT, WikipediaClient

logger = logging.getLogger("wiki_agent.graph")


def _route_after_evaluate(state: AgentState) -> str:
    route = state.get("route", "synthesize")
    sub_query = (state.get("sub_query") or "").strip()
    logger.info("_route_after_evaluate: sub_query=%r route=%s", sub_query, route)
    return route


def _route_after_search(state: AgentState) -> str:
    candidates = state.get("candidates", [])
    route = "pick_article" if candidates else "synthesize"
    sub_query = (state.get("sub_query") or "").strip()
    logger.info(
        "_route_after_search: sub_query=%r candidates=%d route=%s",
        sub_query,
        len(candidates),
        route,
    )
    return route


def build_subquery_qa_graph(*, max_concurrent_wiki_requests: int = 4):
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    logger.debug("build_subquery_qa_graph: model=%s", model_name)
    llm = ChatOpenAI(model=model_name, temperature=0)
    wiki_client = WikipediaClient(
        user_agent=DEFAULT_USER_AGENT,
        max_concurrent_requests=max_concurrent_wiki_requests,
    )
    subquery_qa_nodes = build_subquery_qa_nodes(wiki_client, llm)

    graph = StateGraph(AgentState)
    graph.add_node("search_wiki", subquery_qa_nodes.search_wiki)
    graph.add_node("pick_article", subquery_qa_nodes.pick_article)
    graph.add_node("fetch_toc", subquery_qa_nodes.fetch_toc)
    graph.add_node("fetch_selected_sections", subquery_qa_nodes.fetch_selected_sections)
    graph.add_node("evaluate", subquery_qa_nodes.evaluate)
    graph.add_node("synthesize", subquery_qa_nodes.synthesize)

    graph.add_edge(START, "search_wiki")
    graph.add_conditional_edges(
        "search_wiki",
        _route_after_search,
        {
            "pick_article": "pick_article",
            "synthesize": "synthesize",
        },
    )
    graph.add_edge("pick_article", "fetch_toc")
    graph.add_edge("fetch_toc", "fetch_selected_sections")
    graph.add_edge("fetch_selected_sections", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        _route_after_evaluate,
        {
            "fetch": "fetch_selected_sections",
            "synthesize": "synthesize",
        },
    )
    graph.add_edge("synthesize", END)
    logger.debug("build_subquery_qa_graph: graph compiled")
    return graph.compile()


async def run_question_async(
    question: str,
    *,
    max_iterations: int = 3,
    max_sections_total: int = 12,
    section_char_limit: int = 6000,
) -> AgentState:
    setup_logging()
    logger.info(
        "run_question: starting question=%r max_iterations=%d max_sections_total=%d section_char_limit=%d",
        question,
        max_iterations,
        max_sections_total,
        section_char_limit,
    )
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    planner_tools = build_planner_tools(llm)
    guard_result = await planner_tools.guard_query(question)
    if guard_result.is_blocked:
        logger.info("run_question_async: blocked by guard policy")
        return {
            "question": question,
            "sub_query": question,
            "sub_question": question,
            "guard_blocked": True,
            "guard_rationale": guard_result.rationale,
            "sensitive_entities": guard_result.sensitive_entities,
            "final_answer": POLICY_REFUSAL_MESSAGE,
            "citations": [],
            "route": "guard_blocked",
        }

    app = build_subquery_qa_graph()
    initial_state: AgentState = {
        "question": question,
        "sub_query": question,
        "sub_question": question,
        "guard_blocked": False,
        "guard_rationale": guard_result.rationale,
        "sensitive_entities": guard_result.sensitive_entities,
        "max_iterations": max_iterations,
        "max_sections_total": max_sections_total,
        "section_char_limit": section_char_limit,
        "read_sections": {},
    }
    result = await app.ainvoke(initial_state)
    logger.info(
        "run_question_async: finished article_title=%r iterations=%s route=%s",
        result.get("article_title"),
        result.get("iterations"),
        result.get("route"),
    )
    return result


def run_question(
    question: str,
    *,
    max_iterations: int = 3,
    max_sections_total: int = 12,
    section_char_limit: int = 6000,
) -> AgentState:
    try:
        return asyncio.run(
            run_question_async(
                question,
                max_iterations=max_iterations,
                max_sections_total=max_sections_total,
                section_char_limit=section_char_limit,
            )
        )
    except RuntimeError as exc:
        if "asyncio.run() cannot be called from a running event loop" not in str(exc):
            raise
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(
                run_question_async(
                    question,
                    max_iterations=max_iterations,
                    max_sections_total=max_sections_total,
                    section_char_limit=section_char_limit,
                )
            )
        finally:
            loop.close()


def run_question_multi(
    question: str,
    *,
    max_iterations: int = 3,
    max_sections_total: int = 12,
    section_char_limit: int = 6000,
    max_parallel_subqueries: int = 4,
    no_plan: bool = False,
) -> AgentState:
    setup_logging()
    if no_plan:
        return run_question(
            question,
            max_iterations=max_iterations,
            max_sections_total=max_sections_total,
            section_char_limit=section_char_limit,
        )

    logger.info(
        "run_question_multi: starting question=%r max_iterations=%d max_sections_total=%d section_char_limit=%d max_parallel_subqueries=%d",
        question,
        max_iterations,
        max_sections_total,
        section_char_limit,
        max_parallel_subqueries,
    )
    from wiki_agent.orchestrator import run_question_async as run_question_multi_async

    try:
        result = asyncio.run(
            run_question_multi_async(
                question,
                max_iterations=max_iterations,
                max_sections_total=max_sections_total,
                section_char_limit=section_char_limit,
                max_parallel_subqueries=max_parallel_subqueries,
            )
        )
    except RuntimeError as exc:
        if "asyncio.run() cannot be called from a running event loop" not in str(exc):
            raise
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                run_question_multi_async(
                    question,
                    max_iterations=max_iterations,
                    max_sections_total=max_sections_total,
                    section_char_limit=section_char_limit,
                    max_parallel_subqueries=max_parallel_subqueries,
                )
            )
        finally:
            loop.close()
    logger.info(
        "run_question_multi: finished citations=%d sub_results=%d",
        len(result.get("citations", [])),
        len(result.get("sub_results", [])),
    )
    return result
