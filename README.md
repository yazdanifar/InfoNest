# ToC-Aware Wikipedia QA Agent

This project is a LangGraph + LangChain Wikipedia QA agent that answers natural-language questions by reading only relevant article sections. It plans sub-queries for multi-entity questions, runs focused ToC-aware retrieval for each, and aggregates the results into a final answer with citations.

## How it works

### Outer orchestration (multi-query mode)

1. Run a guard policy check on the user question.
2. Decompose the question into sub-queries when helpful.
3. Execute sub-queries in parallel (bounded concurrency).
4. Aggregate sub-results into one final answer.

### Inner ToC-aware sub-query flow

1. Search Wikipedia for the sub-query.
2. Pick the best article candidate.
3. Fetch only the article table of contents first.
4. Read lead section first, then iteratively fetch additional sections.
5. Stop when evidence is sufficient or budgets are reached.
6. Synthesize an answer with section-level citations.

## Why this handles large documents

- The model sees structure (ToC) before full article content.
- Only selected sections are fetched and sent to the LLM.
- Iteration and section-count budgets bound total retrieval.
- Per-section character limits avoid context-window overload.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`.

Optional environment variables:

- `OPENAI_MODEL` (default: `gpt-4o-mini`)
- `LOG_LEVEL` (default: `INFO`)
- `LOG_FILE` (default: `logs/wiki_agent.log`)

## Run

```bash
python -m wiki_agent "What were the main causes of World War I?"
```

## CLI options

- `--trace`: Print execution trace payload (article, sections, planner details, sub-results)
- `--max-iterations`: Evaluate-loop cap per sub-query (default `3`)
- `--max-sections`: Total fetched sections cap per sub-query (default `12`)
- `--section-char-limit`: Maximum retained characters per section (default `6000`)
- `--max-parallel`: Maximum parallel sub-query Wikipedia request concurrency (default `4`)
- `--no-plan`: Disable decomposition and run legacy single-query flow
- `--log-level`: Override logging level for this run
- `--log-file`: Override log file path for this run

## Output

The CLI prints:

- Final answer text
- `Citations` list with section title, article title, and anchor (when available)
- `Trace` JSON when `--trace` is enabled

## Project structure

- `wiki_agent/orchestrator.py`: outer guard/plan/fan-out/aggregate graph
- `wiki_agent/graph.py`: inner ToC sub-query graph and entry points
- `wiki_agent/nodes.py`: node implementations and planner tools
- `wiki_agent/wikipedia.py`: MediaWiki API client (`search`, `get_sections`, `get_section`)
- `wiki_agent/state.py`: shared graph/state schemas
- `wiki_agent/cli.py`: CLI parser and runner
