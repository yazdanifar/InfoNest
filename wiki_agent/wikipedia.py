"""Thin MediaWiki API client with selective section fetching."""

from __future__ import annotations

from dataclasses import dataclass
from html import unescape
import asyncio
import logging
import re
from typing import Any

import httpx

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_USER_AGENT = "InfoNest-WikiAgent/0.1 (contact: maintainer@example.com)"
logger = logging.getLogger("wiki_agent.wikipedia")


@dataclass(frozen=True)
class SearchCandidate:
    pageid: int
    title: str
    snippet: str


@dataclass(frozen=True)
class TocSection:
    index: int
    level: int
    number: str
    title: str
    anchor: str


@dataclass(frozen=True)
class SectionContent:
    index: int
    title: str
    anchor: str
    content: str


class WikipediaClient:
    """Wikipedia client that only uses section-aware MediaWiki endpoints."""

    def __init__(
        self,
        *,
        api_url: str = WIKIPEDIA_API_URL,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout_seconds: float = 12.0,
        max_concurrent_requests: int = 4,
    ) -> None:
        self.api_url = api_url
        self.timeout_seconds = timeout_seconds
        self.user_agent = user_agent
        self.max_concurrent_requests = max(1, max_concurrent_requests)
        self._request_semaphore = asyncio.Semaphore(self.max_concurrent_requests)
        self.client = httpx.AsyncClient(
            headers={"User-Agent": user_agent},
            timeout=self.timeout_seconds,
        )

    async def asearch(self, query: str, limit: int = 5) -> list[SearchCandidate]:
        logger.debug("WikipediaClient.search: query=%r limit=%d", query, limit)
        payload = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "format": "json",
        }
        data = await self._aget(payload)
        results = data.get("query", {}).get("search", [])
        candidates: list[SearchCandidate] = []
        for item in results:
            pageid = int(item.get("pageid", 0))
            if pageid <= 0:
                continue
            title = item.get("title", "").strip()
            candidates.append(
                SearchCandidate(
                    pageid=pageid,
                    title=title,
                    snippet=self._clean_snippet(item.get("snippet", "")),
                )
            )
        logger.debug("WikipediaClient.search: normalized candidates=%d", len(candidates))
        return candidates

    async def aget_sections(self, pageid: int) -> list[TocSection]:
        if pageid <= 0:
            raise ValueError(f"pageid must be a positive integer, got {pageid}.")
        logger.debug("WikipediaClient.get_sections: pageid=%d", pageid)
        payload = {
            "action": "parse",
            "pageid": pageid,
            "prop": "sections",
            "format": "json",
        }
        data = await self._aget(payload)
        parse = data.get("parse", {})
        sections = parse.get("sections", [])
        normalized: list[TocSection] = []

        # MediaWiki sections excludes lead (section index 0), we synthesize it.
        # Use level=2 so it shares the same indentation baseline as top-level
        # sections (h2), and an empty number so it doesn't collide with the
        # dotted outline scheme used by real sections.
        normalized.append(
            TocSection(
                index=0,
                level=2,
                number="",
                title="Lead (introduction)",
                anchor="",
            )
        )

        for section in sections:
            normalized.append(
                TocSection(
                    index=int(section.get("index", 0)),
                    level=int(section.get("level", 1)),
                    number=section.get("number", ""),
                    title=unescape(section.get("line", "").strip()),
                    anchor=section.get("anchor", ""),
                )
            )
        logger.debug("WikipediaClient.get_sections: normalized sections=%d", len(normalized))
        return normalized

    async def aget_section(
        self,
        pageid: int,
        index: int,
        *,
        section_title: str,
        anchor: str = "",
    ) -> SectionContent:
        if pageid <= 0:
            raise ValueError(f"pageid must be a positive integer, got {pageid}.")
        logger.debug(
            "WikipediaClient.get_section: pageid=%d section_index=%d section_title=%r",
            pageid,
            index,
            section_title,
        )
        payload = {
            "action": "parse",
            "pageid": pageid,
            "section": index,
            "prop": "wikitext",
            "format": "json",
        }
        data = await self._aget(payload)
        content = data.get("parse", {}).get("wikitext", {}).get("*", "")
        cleaned_content = self.clean_wikitext(content)
        logger.debug(
            "WikipediaClient.get_section: raw_chars=%d cleaned_chars=%d",
            len(content),
            len(cleaned_content),
        )
        return SectionContent(
            index=index,
            title=section_title,
            anchor=anchor,
            content=cleaned_content,
        )

    async def _aget(self, params: dict[str, Any]) -> dict[str, Any]:
        logger.debug("WikipediaClient._get: params=%s", params)
        async with self._request_semaphore:
            response = await self.client.get(self.api_url, params=params)
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise RuntimeError(f"Wikipedia API error: {data['error']}")
        return data

    async def aclose(self) -> None:
        await self.client.aclose()

    @staticmethod
    def _run_sync(coro: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        raise RuntimeError(
            "Synchronous WikipediaClient method called while an event loop is running. "
            "Use async methods (asearch/aget_sections/aget_section) instead."
        )

    def search(self, query: str, limit: int = 5) -> list[SearchCandidate]:
        return self._run_sync(self.asearch(query, limit=limit))

    def get_sections(self, pageid: int) -> list[TocSection]:
        return self._run_sync(self.aget_sections(pageid))

    def get_section(
        self,
        pageid: int,
        index: int,
        *,
        section_title: str,
        anchor: str = "",
    ) -> SectionContent:
        return self._run_sync(
            self.aget_section(
                pageid,
                index,
                section_title=section_title,
                anchor=anchor,
            )
        )

    @staticmethod
    def clean_wikitext(wikitext: str) -> str:
        cleaned = re.sub(r"<ref[^>]*>.*?</ref>", "", wikitext, flags=re.DOTALL)
        cleaned = re.sub(r"<ref[^/]*/>", "", cleaned)
        cleaned = re.sub(r"\{\{.*?\}\}", "", cleaned, flags=re.DOTALL)
        cleaned = re.sub(r"\[\[(?:[^\]|]+\|)?([^\]]+)\]\]", r"\1", cleaned)
        cleaned = re.sub(r"''+", "", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned

    @staticmethod
    def _clean_snippet(snippet: str) -> str:
        stripped = re.sub(r"<[^>]+>", "", snippet)
        return unescape(stripped).strip()

