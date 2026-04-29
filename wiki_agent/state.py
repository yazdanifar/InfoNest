"""Shared state types for the Wikipedia LangGraph agent."""

from __future__ import annotations

from typing import NotRequired, TypedDict


class Candidate(TypedDict):
    pageid: int
    title: str
    snippet: str


class TocItem(TypedDict):
    index: int
    level: int
    number: str
    title: str
    anchor: str


class ReadSection(TypedDict):
    title: str
    anchor: str
    content: str


class Citation(TypedDict):
    section_title: str
    anchor: str
    article_title: NotRequired[str]


class AggregateSubResult(TypedDict):
    sub_query: str
    sub_question: str
    article_title: str | None
    answer: str
    citations: list[Citation]


class AggregateResult(TypedDict):
    final_answer: str
    citations: list[Citation]


class AgentState(TypedDict, total=False):
    question: str
    sub_query: str
    sub_question: str
    candidates: list[Candidate]
    article_title: str | None
    article_pageid: int | None
    toc: list[TocItem]
    selected_indices: list[int]
    read_sections: dict[int, ReadSection]
    iterations: int
    max_iterations: int
    max_sections_total: int
    section_char_limit: int
    final_answer: str | None
    citations: list[Citation]
    route: str
    guard_blocked: bool
    guard_rationale: str
    sensitive_entities: list[str]
