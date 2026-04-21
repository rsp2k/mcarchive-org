"""Low-level archive.org HTTP client (pure httpx, no MCP dependencies)."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

ARCHIVE_BASE = "https://archive.org"
DEFAULT_UA = "mcarchive-org/2026.04.21 (+https://archive.org/developers/)"
DEFAULT_TIMEOUT = httpx.Timeout(30.0, read=60.0)


class ArchiveError(RuntimeError):
    """Raised when archive.org returns an error payload or unexpected status."""


class ArchiveClient:
    """Async client for the three archive.org endpoints we care about.

    - advancedsearch.php : small Solr-style queries (<= ~10,000 rows paginated)
    - services/search/v1/scrape : bulk cursor-based iteration (count >= 100)
    - metadata/{id} : full item manifest including files[]
    - download/{id}/{file} : byte stream with Range support
    """

    def __init__(
        self,
        base_url: str = ARCHIVE_BASE,
        user_agent: str = DEFAULT_UA,
        timeout: httpx.Timeout | float = DEFAULT_TIMEOUT,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            headers={"User-Agent": user_agent, "Accept": "application/json"},
            timeout=timeout,
            follow_redirects=True,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> ArchiveClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # ---------- search ----------

    async def search(
        self,
        query: str,
        fields: list[str] | None = None,
        sort: list[str] | None = None,
        rows: int = 25,
        page: int = 1,
    ) -> dict[str, Any]:
        """Advanced search — best for small result sets (<=10k total)."""
        params: list[tuple[str, str]] = [
            ("q", query),
            ("output", "json"),
            ("rows", str(rows)),
            ("page", str(page)),
        ]
        for f in fields or ["identifier", "title", "mediatype", "creator", "date"]:
            params.append(("fl[]", f))
        for s in sort or []:
            params.append(("sort[]", s))

        r = await self._client.get(f"{self._base}/advancedsearch.php", params=params)
        r.raise_for_status()
        data = r.json()
        resp = data.get("response", {})
        return {
            "num_found": resp.get("numFound", 0),
            "start": resp.get("start", 0),
            "page": page,
            "rows": rows,
            "docs": resp.get("docs", []),
        }

    async def scrape(
        self,
        query: str,
        fields: list[str] | None = None,
        sorts: list[str] | None = None,
        count: int = 100,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """Scrape API — cursor-paginated; count must be >= 100."""
        if count < 100:
            raise ValueError("scrape count must be >= 100; use search() for smaller queries")

        params: dict[str, str] = {"q": query, "count": str(count)}
        if fields:
            params["fields"] = ",".join(fields)
        if sorts:
            params["sorts"] = ",".join(sorts)
        if cursor:
            params["cursor"] = cursor

        r = await self._client.get(f"{self._base}/services/search/v1/scrape", params=params)
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            raise ArchiveError(f"{data.get('errorType', 'ScrapeError')}: {data['error']}")
        return data  # keys: items, count, total, cursor (if more pages)

    # ---------- metadata ----------

    async def metadata(self, identifier: str) -> dict[str, Any]:
        """Full metadata blob for an item."""
        r = await self._client.get(f"{self._base}/metadata/{identifier}")
        r.raise_for_status()
        data = r.json()
        if not data:
            raise ArchiveError(f"item not found: {identifier}")
        return data

    async def files(self, identifier: str) -> list[dict[str, Any]]:
        """Just the files[] slice — smaller payload when that's all you want."""
        r = await self._client.get(f"{self._base}/metadata/{identifier}/files")
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict) and "result" in data:
            return data["result"]
        if isinstance(data, list):
            return data
        raise ArchiveError(f"unexpected files response for {identifier}")

    # ---------- download ----------

    def download_url(self, identifier: str, filename: str) -> str:
        return f"{self._base}/download/{identifier}/{filename}"

    async def stream_file(
        self,
        identifier: str,
        filename: str,
        resume_from: int = 0,
    ) -> AsyncIterator[bytes]:
        """Async byte iterator — caller is responsible for writing to disk."""
        headers = {}
        if resume_from > 0:
            headers["Range"] = f"bytes={resume_from}-"
        url = self.download_url(identifier, filename)
        async with self._client.stream("GET", url, headers=headers) as r:
            r.raise_for_status()
            async for chunk in r.aiter_bytes(chunk_size=1 << 16):
                yield chunk

    async def download_to_file(
        self,
        identifier: str,
        filename: str,
        dest: Path,
        verify_md5: str | None = None,
        chunk_cb=None,
    ) -> dict[str, Any]:
        """Download with resume support. Returns stats + md5 verification result."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        resume_from = dest.stat().st_size if dest.exists() else 0

        hasher = hashlib.md5() if verify_md5 else None
        if hasher and resume_from:
            # re-hash existing bytes so the final digest is correct
            with dest.open("rb") as f:
                while chunk := f.read(1 << 16):
                    hasher.update(chunk)

        bytes_written = resume_from
        mode = "ab" if resume_from else "wb"
        with dest.open(mode) as f:
            async for chunk in self.stream_file(identifier, filename, resume_from=resume_from):
                f.write(chunk)
                bytes_written += len(chunk)
                if hasher:
                    hasher.update(chunk)
                if chunk_cb:
                    chunk_cb(bytes_written)

        result = {
            "path": str(dest),
            "bytes": bytes_written,
            "resumed_from": resume_from,
        }
        if verify_md5 and hasher:
            actual = hasher.hexdigest()
            result["md5_actual"] = actual
            result["md5_expected"] = verify_md5
            result["md5_ok"] = actual.lower() == verify_md5.lower()
        return result
