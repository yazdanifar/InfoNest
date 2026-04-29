"""Public entry points for the Wikipedia QA agent."""

from wiki_agent.graph import run_question


def run(question: str) -> dict:
    """Run the graph for a single natural-language question."""
    return run_question(question)
