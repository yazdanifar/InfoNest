"""CLI for the ToC-aware Wikipedia question-answering agent."""

from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

from wiki_agent.graph import run_question, run_question_multi
from wiki_agent.logging_utils import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Answer questions by selectively reading Wikipedia sections via ToC."
    )
    parser.add_argument("question", help="Natural-language question to answer.")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print article title and fetched sections used during reasoning.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
        help="Maximum evaluate-loop iterations.",
    )
    parser.add_argument(
        "--max-sections",
        type=int,
        default=12,
        help="Maximum total sections to fetch.",
    )
    parser.add_argument(
        "--section-char-limit",
        type=int,
        default=6000,
        help="Maximum characters retained per fetched section.",
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=4,
        help="Maximum concurrent Wikipedia API requests across planned sub-queries.",
    )
    parser.add_argument(
        "--no-plan",
        action="store_true",
        help="Disable query decomposition and use the legacy single-query flow.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Logging level (DEBUG, INFO, WARNING, ERROR). Defaults to env or INFO.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Path to log file. Defaults to env or logs/wiki_agent.log.",
    )
    return parser


def main() -> None:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()
    logger = setup_logging(level=args.log_level, log_file=args.log_file)
    logger.info("Starting Wikipedia QA run.")
    logger.debug(
        "CLI args question=%r max_iterations=%d max_sections=%d section_char_limit=%d",
        args.question,
        args.max_iterations,
        args.max_sections,
        args.section_char_limit,
    )

    if args.no_plan:
        result = run_question(
            args.question,
            max_iterations=args.max_iterations,
            max_sections_total=args.max_sections,
            section_char_limit=args.section_char_limit,
        )
    else:
        result = run_question_multi(
            args.question,
            max_iterations=args.max_iterations,
            max_sections_total=args.max_sections,
            section_char_limit=args.section_char_limit,
            max_parallel_subqueries=args.max_parallel,
            no_plan=False,
        )
    logger.info(
        "Run completed. article_title=%r iterations=%s citations=%d",
        result.get("article_title"),
        result.get("iterations"),
        len(result.get("citations", [])),
    )

    print(result.get("final_answer", "").strip())
    citations = result.get("citations", [])
    if citations:
        print("\nCitations:")
        for citation in citations:
            title = citation.get("section_title", "")
            anchor = citation.get("anchor", "")
            article_title = citation.get("article_title", "")
            if article_title and anchor:
                print(f"- {title} [{article_title}] (anchor: {anchor})")
            elif article_title:
                print(f"- {title} [{article_title}]")
            elif anchor:
                print(f"- {title} (anchor: {anchor})")
            else:
                print(f"- {title}")

    if args.trace:
        trace_payload = {
            "article_title": result.get("article_title"),
            "iterations": result.get("iterations"),
            "toc_count": len(result.get("toc", [])),
            "guard_blocked": result.get("guard_blocked", False),
            "guard_rationale": result.get("guard_rationale"),
            "sensitive_entities": result.get("sensitive_entities", []),
            "planner_rationale": result.get("planner_rationale"),
            "read_sections": [
                {
                    "index": index,
                    "title": section["title"],
                    "anchor": section.get("anchor", ""),
                }
                for index, section in sorted(result.get("read_sections", {}).items())
            ],
            "sub_results": result.get("sub_results", []),
        }
        print("\nTrace:")
        print(json.dumps(trace_payload, indent=2))


if __name__ == "__main__":
    main()
