"""Prompt rendering helpers for chat templates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

_JINJA_ENV = Environment(
    loader=FileSystemLoader(Path(__file__).with_name("templates")),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_prompt(template_name: str, **context: Any) -> str:
    """Render a prompt from a Jinja template file."""
    return _JINJA_ENV.get_template(template_name).render(**context).strip()


def render_chat_messages(
    system_template: str,
    user_template: str,
    **context: Any,
) -> list[tuple[str, str]]:
    """Render segregated system/user templates into chat messages."""
    system_prompt = render_prompt(system_template, **context)
    user_prompt = render_prompt(user_template, **context)
    return [("system", system_prompt), ("human", user_prompt)]
