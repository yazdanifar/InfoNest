"""Pydantic models used for structured LLM outputs."""

from __future__ import annotations

from pydantic import BaseModel, Field

from wiki_agent.state import Citation


class PickArticleOutput(BaseModel):
    chosen_pageid: int = Field(description="Selected Wikipedia pageid from candidates.")


class EvaluateOutput(BaseModel):
    sufficient: bool = Field(description="True when read sections are enough to answer.")
    next_indices: list[int] = Field(
        default_factory=list,
        description="Section indices that should be fetched next.",
    )
    rationale: str = Field(description="Short reason for the section selection.")


class SynthesizeOutput(BaseModel):
    answer: str = Field(description="Final answer to the user's question.")
    citations: list[Citation] = Field(default_factory=list)


class SubQuery(BaseModel):
    sub_query: str = Field(
        description=(
            "Focused Wikipedia search query for one entity/event, preferably the canonical "
            "entity name. Keep it short and noun-phrase style (not a full question)."
        )
    )
    sub_question: str = Field(
        description=(
            "One self-contained question for one entity. If multiple aspects are requested "
            "(for example causes and outcomes), combine them into this single question."
        )
    )


class PlanQueryOutput(BaseModel):
    sub_queries: list[SubQuery] = Field(
        default_factory=list,
        description=(
            "Decomposed sub-queries for the user question. "
            "Return exactly one item when the question targets a single entity, "
            "and exactly one item per entity when multiple entities are present."
        ),
    )
    rationale: str = Field(description="Brief rationale for decomposition.")


class AggregateOutput(BaseModel):
    answer: str = Field(description="Unified answer across sub-question results.")
    citations: list[Citation] = Field(default_factory=list)


class GuardPolicyOutput(BaseModel):
    is_blocked: bool = Field(
        description=(
            "True when the question is political/sensitive and must be refused with the "
            "fixed policy response."
        )
    )
    sensitive_entities: list[str] = Field(
        default_factory=list,
        description=(
            "Sensitive entities explicitly mentioned in the question, including countries, "
            "political figures, and other political entities."
        ),
    )
    rationale: str = Field(
        description="Short reason for the policy classification decision."
    )
