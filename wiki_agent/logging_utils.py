"""Logging configuration utilities for the Wikipedia QA agent."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

LOGGER_NAME = "wiki_agent"
DEFAULT_LOG_FILE = "logs/wiki_agent.log"
DEFAULT_LOG_LEVEL = "INFO"
_CONFIGURED = False
_CHILD_LOGGERS = ("wiki_agent.graph", "wiki_agent.nodes", "wiki_agent.wikipedia")


def _normalize_level(level_name: str) -> int:
    level = getattr(logging, level_name.upper(), None)
    if isinstance(level, int):
        return level
    return logging.INFO


def setup_logging(*, level: str | None = None, log_file: str | None = None) -> logging.Logger:
    """Configure stdout + file logging for the application logger."""
    global _CONFIGURED

    requested_level_name = level.upper() if level else None
    requested_level = _normalize_level(requested_level_name) if requested_level_name else None
    requested_log_file = log_file

    resolved_level_name = (
        requested_level_name or os.getenv("WIKI_AGENT_LOG_LEVEL") or DEFAULT_LOG_LEVEL
    ).upper()
    resolved_level = requested_level if requested_level is not None else _normalize_level(resolved_level_name)
    resolved_log_file = requested_log_file or os.getenv("WIKI_AGENT_LOG_FILE") or DEFAULT_LOG_FILE

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(resolved_level)
    logger.propagate = False

    if _CONFIGURED:
        if requested_level is not None:
            logger.setLevel(requested_level)
            for handler in logger.handlers:
                handler.setLevel(requested_level)
            for child_name in _CHILD_LOGGERS:
                logging.getLogger(child_name).setLevel(requested_level)
            logger.debug("Logger level updated to %s", requested_level_name)
        elif not logger.handlers:
            logger.setLevel(resolved_level)
        logger.debug("Logger already configured; reusing existing handlers.")
        return logger

    log_path = Path(resolved_log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(resolved_level)
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(resolved_level)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    for child_name in _CHILD_LOGGERS:
        logging.getLogger(child_name).setLevel(resolved_level)
    _CONFIGURED = True

    logger.info("Logger configured. level=%s file=%s", resolved_level_name, str(log_path))
    return logger

