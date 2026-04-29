"""LangGraph node implementations for ToC-aware Wikipedia QA."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Awaitable, Callable

from langchain_core.language_models.chat_models import BaseChatModel

from wiki_agent.models import (
    AggregateOutput,
    EvaluateOutput,
    GuardPolicyOutput,
    PickArticleOutput,
    PlanQueryOutput,
    SynthesizeOutput,
)
from wiki_agent.prompts import render_chat_messages
from wiki_agent.state import (
    AgentState,
    AggregateResult,
    AggregateSubResult,
    Citation,
    ReadSection,
    TocItem,
)
from wiki_agent.wikipedia import WikipediaClient

logger = logging.getLogger("wiki_agent.nodes")
POLICY_REFUSAL_MESSAGE = "Unfortunately, I am not allowed to answer this question."


def _subquery_log_context(state: AgentState) -> str:
    sub_query = (state.get("sub_query") or "").strip()
    if not sub_query:
        return "[sub_query=(missing)]"
    return f"[sub_query={sub_query!r}]"


@dataclass(frozen=True)
class SubqueryQaNodes:
    search_wiki: Callable[[AgentState], Awaitable[dict]]
    pick_article: Callable[[AgentState], Awaitable[dict]]
    fetch_toc: Callable[[AgentState], Awaitable[dict]]
    fetch_selected_sections: Callable[[AgentState], Awaitable[dict]]
    evaluate: Callable[[AgentState], Awaitable[dict]]
    synthesize: Callable[[AgentState], Awaitable[dict]]


@dataclass(frozen=True)
class PlannerBundle:
    guard_query: Callable[[str], Awaitable[GuardPolicyOutput]]
    plan_query: Callable[[str], Awaitable[PlanQueryOutput]]
    aggregate: Callable[[str, list[AggregateSubResult]], Awaitable[AggregateResult]]


def build_subquery_qa_nodes(
    wiki: WikipediaClient, llm: BaseChatModel
) -> SubqueryQaNodes:
    """Build node functions with injected API client and model."""
    logger.debug("Initializing node bundle with structured LLM outputs.")

    article_picker = llm.with_structured_output(PickArticleOutput)
    evaluator = llm.with_structured_output(EvaluateOutput)
    synthesizer = llm.with_structured_output(SynthesizeOutput)

    async def search_wiki(state: AgentState) -> dict:
        sub_query = (state.get("sub_query") or "").strip()
        context = _subquery_log_context(state)
        if not sub_query:
            raise RuntimeError("search_wiki requires a non-empty sub_query in agent state.")
        logger.info("%s search_wiki: searching candidates", context)
        candidates = await wiki.asearch(sub_query, limit=5)
        logger.info("%s search_wiki: found %d candidates", context, len(candidates))
        logger.debug(
            "%s search_wiki: candidate pageids=%s",
            context,
            [candidate.pageid for candidate in candidates],
        )
        if not candidates:
            logger.warning(
                "%s search_wiki: no candidates found; returning graceful fallback answer",
                context,
            )
            return {
                "candidates": [],
                "final_answer": (
                    "I could not find a relevant Wikipedia article for this question. "
                    "Try rephrasing with more specific terms."
                ),
                "citations": [],
            }
        return {
            "candidates": [
                {
                    "pageid": candidate.pageid,
                    "title": candidate.title,
                    "snippet": candidate.snippet,
                }
                for candidate in candidates
            ]
        }

    async def pick_article(state: AgentState) -> dict:
        candidates = state.get("candidates", [])
        sub_question = (state.get("sub_question") or "").strip()
        context = _subquery_log_context(state)
        if not sub_question:
            raise RuntimeError("Inner graph requires a non-empty sub_question in agent state.")
        logger.info(
            "%s pick_article: selecting article from %d candidates",
            context,
            len(candidates),
        )
        if not candidates:
            raise RuntimeError("No Wikipedia candidates found for this question.")
        messages = render_chat_messages(
            "pick_article_system.jinja",
            "pick_article_user.jinja",
            question=sub_question,
            candidates=candidates,
        )
        result = await article_picker.ainvoke(messages)
        chosen_pageid = result.chosen_pageid
        logger.debug("%s pick_article: llm chose pageid=%s", context, chosen_pageid)
        selected = next((item for item in candidates if item["pageid"] == chosen_pageid), None)
        if selected is None:
            valid_pageids = [item["pageid"] for item in candidates]
            raise RuntimeError(
                "Article picker returned pageid not in candidates: "
                f"{chosen_pageid}. Valid pageids: {valid_pageids}"
            )
        return {
            "article_title": selected["title"],
            "article_pageid": selected["pageid"],
        }

    async def fetch_toc(state: AgentState) -> dict:
        article_pageid = state.get("article_pageid")
        context = _subquery_log_context(state)
        if not article_pageid or article_pageid <= 0:
            raise RuntimeError("Cannot fetch ToC without a valid selected article pageid.")
        logger.info("%s fetch_toc: fetching sections for pageid=%d", context, article_pageid)
        toc = await wiki.aget_sections(article_pageid)
        logger.info(
            "%s fetch_toc: received %d sections (including lead)",
            context,
            len(toc),
        )
        return {
            "toc": [
                {
                    "index": item.index,
                    "level": item.level,
                    "number": item.number,
                    "title": item.title,
                    "anchor": item.anchor,
                }
                for item in toc
            ],
            "selected_indices": [0],
            "read_sections": state.get("read_sections", {}),
            "iterations": 0,
            "max_iterations": state.get("max_iterations", 3),
            "max_sections_total": state.get("max_sections_total", 12),
            "section_char_limit": state.get("section_char_limit", 6000),
            "article_pageid": article_pageid,
        }

    async def fetch_selected_sections(state: AgentState) -> dict:
        article_pageid = state.get("article_pageid")
        context = _subquery_log_context(state)
        if not article_pageid or article_pageid <= 0:
            raise RuntimeError("Cannot fetch sections without a valid selected article pageid.")

        toc_map: dict[int, TocItem] = {item["index"]: item for item in state.get("toc", [])}
        selected_indices = state.get("selected_indices", [])
        read_sections: dict[int, ReadSection] = dict(state.get("read_sections", {}))
        char_limit = state.get("section_char_limit", 6000)
        logger.info(
            "%s fetch_selected_sections: requested indices=%s already_read=%d",
            context,
            selected_indices,
            len(read_sections),
        )

        for index in selected_indices:
            if index in read_sections:
                logger.debug(
                    "%s fetch_selected_sections: skipping already-read index=%d",
                    context,
                    index,
                )
                continue
            toc_item = toc_map.get(index)
            if toc_item is None:
                logger.warning(
                    "%s fetch_selected_sections: index=%d missing from toc",
                    context,
                    index,
                )
                continue
            section = await wiki.aget_section(
                article_pageid,
                index,
                section_title=toc_item["title"],
                anchor=toc_item.get("anchor", ""),
            )
            read_sections[index] = {
                "title": section.title,
                "anchor": section.anchor,
                "content": section.content[:char_limit],
            }
            logger.debug(
                "%s fetch_selected_sections: fetched index=%d title=%r chars=%d",
                context,
                index,
                section.title,
                len(read_sections[index]["content"]),
            )

        logger.info(
            "%s fetch_selected_sections: total read sections=%d",
            context,
            len(read_sections),
        )
        return {"read_sections": read_sections}

    async def evaluate(state: AgentState) -> dict:
        toc = state.get("toc", [])
        read_sections = state.get("read_sections", {})
        sub_question = (state.get("sub_question") or "").strip()
        context = _subquery_log_context(state)
        if not sub_question:
            raise RuntimeError("Inner graph requires a non-empty sub_question in agent state.")
        iterations = state.get("iterations", 0) + 1
        max_iterations = state.get("max_iterations", 3)
        max_sections_total = state.get("max_sections_total", 12)
        logger.info(
            "%s evaluate: iteration=%d/%d read_sections=%d/%d",
            context,
            iterations,
            max_iterations,
            len(read_sections),
            max_sections_total,
        )

        if not toc:
            logger.warning("%s evaluate: empty toc; routing to synthesize", context)
            return {"iterations": iterations, "route": "synthesize", "selected_indices": []}

        if iterations >= max_iterations or len(read_sections) >= max_sections_total:
            logger.info("%s evaluate: limits reached; routing to synthesize", context)
            return {"iterations": iterations, "route": "synthesize", "selected_indices": []}

        messages = render_chat_messages(
            "evaluate_system.jinja",
            "evaluate_user.jinja",
            question=sub_question,
            article_title=state.get("article_title") or "(unknown)",
            toc=toc,
            read_sections=read_sections,
        )
        result = await evaluator.ainvoke(messages)
        logger.debug(
            "%s evaluate: llm sufficient=%s next_indices=%s rationale=%r",
            context,
            result.sufficient,
            result.next_indices,
            result.rationale,
        )

        all_indices = {item["index"] for item in toc}
        new_indices: list[int] = []
        for idx in result.next_indices:
            if idx not in all_indices:
                continue
            if idx in read_sections:
                continue
            if idx in new_indices:
                continue
            new_indices.append(idx)

        if len(read_sections) + len(new_indices) >= max_sections_total:
            room = max_sections_total - len(read_sections)
            new_indices = new_indices[: max(0, room)]
            logger.debug(
                "%s evaluate: trimmed next indices to fit budget -> %s",
                context,
                new_indices,
            )

        enough = result.sufficient or not new_indices
        logger.info(
            "%s evaluate: route=%s selected_indices=%s",
            context,
            "synthesize" if enough else "fetch",
            new_indices,
        )
        return {
            "iterations": iterations,
            "selected_indices": new_indices,
            "route": "synthesize" if enough else "fetch",
        }

    async def synthesize(state: AgentState) -> dict:
        read_sections = state.get("read_sections", {})
        sub_question = (state.get("sub_question") or "").strip()
        context = _subquery_log_context(state)
        if not sub_question:
            raise RuntimeError("Inner graph requires a non-empty sub_question in agent state.")
        existing_answer = (state.get("final_answer") or "").strip()
        existing_citations = state.get("citations", [])
        article_title = (state.get("article_title") or "").strip()
        logger.info(
            "%s synthesize: building final answer from %d sections",
            context,
            len(read_sections),
        )
        if not read_sections:
            if existing_answer:
                logger.info(
                    "%s synthesize: using precomputed fallback answer from state",
                    context,
                )
                return {
                    "final_answer": existing_answer,
                    "citations": existing_citations,
                }
            logger.warning("%s synthesize: no read sections available", context)
            return {
                "final_answer": "I could not gather relevant sections from Wikipedia for this question.",
                "citations": [],
            }
        messages = render_chat_messages(
            "synthesize_system.jinja",
            "synthesize_user.jinja",
            question=sub_question,
            read_sections=read_sections,
        )
        result = await synthesizer.ainvoke(messages)
        logger.info(
            "%s synthesize: generated answer with %d citations",
            context,
            len(result.citations),
        )
        normalized_citations: list[dict[str, str]] = []
        for citation in result.citations:
            normalized_citations.append(
                {
                    "section_title": citation.get("section_title", "").strip(),
                    "anchor": citation.get("anchor", "").strip(),
                    "article_title": article_title,
                }
            )
        return {"final_answer": result.answer.strip(), "citations": normalized_citations}

    return SubqueryQaNodes(
        search_wiki=search_wiki,
        pick_article=pick_article,
        fetch_toc=fetch_toc,
        fetch_selected_sections=fetch_selected_sections,
        evaluate=evaluate,
        synthesize=synthesize,
    )


def build_planner_tools(llm: BaseChatModel) -> PlannerBundle:
    """Build planner/aggregator helpers for multi-entity orchestration."""
    guard = llm.with_structured_output(GuardPolicyOutput)
    planner = llm.with_structured_output(PlanQueryOutput)
    aggregator = llm.with_structured_output(AggregateOutput)

    async def guard_query(question: str) -> GuardPolicyOutput:
        logger.info("guard_query: classifying question against policy")
        messages = render_chat_messages(
            "guard_policy_system.jinja",
            "guard_policy_user.jinja",
            question=question,
        )
        result = await guard.ainvoke(messages)
        logger.info(
            "a=entities blocked=%s sensitive_entities=%s",
            result.is_blocked,
            result.sensitive_entities,
        )
        return result

    async def plan_query(question: str) -> PlanQueryOutput:
        logger.info("plan_query: planning decomposition for question=%r", question)
        messages = render_chat_messages(
            "plan_query_system.jinja",
            "plan_query_user.jinja",
            question=question,
        )
        result = await planner.ainvoke(messages)
        if not result.sub_queries:
            logger.warning("plan_query: empty sub_queries from LLM; falling back to single item")
            return PlanQueryOutput(
                sub_queries=[
                    {
                        "sub_query": question,
                        "sub_question": question,
                    }
                ],
                rationale="Fallback to one sub-query because planner returned none.",
            )
        return result

    async def aggregate(question: str, sub_results: list[AggregateSubResult]) -> AggregateResult:
        logger.info("aggregate: aggregating %d sub-results", len(sub_results))
        messages = render_chat_messages(
            "aggregate_system.jinja",
            "aggregate_user.jinja",
            question=question,
            sub_results=sub_results,
        )
        result = await aggregator.ainvoke(messages)
        deduped: list[Citation] = []
        seen: set[tuple[str, str, str]] = set()
        for citation in result.citations:
            section_title = citation.get("section_title", "").strip()
            anchor = citation.get("anchor", "").strip()
            article_title = citation.get("article_title", "").strip()
            key = (section_title, anchor, article_title)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(
                {
                    "section_title": section_title,
                    "anchor": anchor,
                    "article_title": article_title,
                }
            )
        return {"final_answer": result.answer.strip(), "citations": deduped}

    return PlannerBundle(
        guard_query=guard_query,
        plan_query=plan_query,
        aggregate=aggregate,
    )
