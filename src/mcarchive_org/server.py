"""FastMCP server exposing archive.org search, metadata, and download."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Annotated, Any

from fastmcp import FastMCP
from pydantic import Field

from mcarchive_org import __version__
from mcarchive_org.client import ArchiveClient

DEFAULT_DOWNLOAD_ROOT = Path(
    os.environ.get("MCARCHIVE_DOWNLOAD_ROOT", Path.cwd() / "downloads")
).expanduser()

mcp = FastMCP(
    name="mcarchive-org",
    instructions=(
        "Search and download files from the Internet Archive (archive.org). "
        "Typical flow: search_items -> get_item_metadata -> list_files -> download_file. "
        "Use scrape_items (count>=100) only for bulk cursor-paginated iteration."
    ),
)


# ---------- helpers (not exposed as tools) ----------


def _human_size(n: int | str | None) -> str:
    try:
        x = float(n)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024:
            return f"{x:.1f} {unit}" if unit != "B" else f"{int(x)} B"
        x /= 1024
    return f"{x:.1f} PB"


def _enrich_file(identifier: str, f: dict[str, Any]) -> dict[str, Any]:
    name = f.get("name", "")
    return {
        "name": name,
        "format": f.get("format"),
        "size": int(f["size"]) if f.get("size") and str(f["size"]).isdigit() else None,
        "size_human": _human_size(f.get("size")),
        "md5": f.get("md5"),
        "sha1": f.get("sha1"),
        "mtime": f.get("mtime"),
        "source": f.get("source"),
        "download_url": f"https://archive.org/download/{identifier}/{name}",
    }


def _matches(name: str, format_: str | None, name_glob: str | None, formats: list[str] | None) -> bool:
    if name_glob and not fnmatch.fnmatchcase(name, name_glob):
        return False
    return not (formats and (format_ or "").lower() not in {f.lower() for f in formats})


# ---------- tools ----------


@mcp.tool
async def search_items(
    query: Annotated[str, Field(description="Lucene/Solr query, e.g. 'mediatype:audio AND creator:\"Grateful Dead\"'")],
    fields: Annotated[
        list[str] | None,
        Field(description="Which metadata fields to return per doc. Defaults to identifier,title,mediatype,creator,date."),
    ] = None,
    sort: Annotated[
        list[str] | None,
        Field(description="Sort expressions like 'downloads desc' or 'date asc'."),
    ] = None,
    rows: Annotated[int, Field(ge=1, le=200, description="Results per page (1-200).")] = 25,
    page: Annotated[int, Field(ge=1, description="1-indexed page number.")] = 1,
) -> dict[str, Any]:
    """Search archive.org items. Good for small/interactive queries.

    Returns up to `rows` matching items plus `num_found` (total hits) and `has_more`.
    Use scrape_items for bulk iteration over large result sets.
    """
    async with ArchiveClient() as c:
        result = await c.search(query=query, fields=fields, sort=sort, rows=rows, page=page)
    total = result["num_found"]
    seen = (page - 1) * rows + len(result["docs"])
    return {
        "query": query,
        "num_found": total,
        "page": page,
        "rows": rows,
        "has_more": seen < total,
        "docs": result["docs"],
    }


@mcp.tool
async def scrape_items(
    query: Annotated[str, Field(description="Lucene/Solr query.")],
    fields: Annotated[list[str] | None, Field(description="Metadata fields per item.")] = None,
    sorts: Annotated[list[str] | None, Field(description="Sort expressions, e.g. ['date asc'].")] = None,
    count: Annotated[int, Field(ge=100, le=10000, description="Items per page (>=100 required by API).")] = 500,
    cursor: Annotated[str | None, Field(description="Pass the `cursor` from a prior response to fetch next page.")] = None,
) -> dict[str, Any]:
    """Scrape API — high-throughput cursor-paginated search. count >= 100.

    Response includes `cursor` (for next page) when more results exist; missing when done.
    """
    async with ArchiveClient() as c:
        data = await c.scrape(query=query, fields=fields, sorts=sorts, count=count, cursor=cursor)
    return {
        "items": data.get("items", []),
        "count": data.get("count"),
        "total": data.get("total"),
        "next_cursor": data.get("cursor"),
    }


@mcp.tool
async def get_item_metadata(
    identifier: Annotated[str, Field(description="Archive.org item identifier, e.g. 'nasa'.")],
    include_files: Annotated[
        bool, Field(description="If true, include the full files[] array. Can be large.")
    ] = False,
) -> dict[str, Any]:
    """Get metadata for a single item.

    By default omits the (potentially huge) files[] array — call list_files for that.
    """
    async with ArchiveClient() as c:
        data = await c.metadata(identifier)

    md = data.get("metadata", {})
    out: dict[str, Any] = {
        "identifier": md.get("identifier", identifier),
        "title": md.get("title"),
        "mediatype": md.get("mediatype"),
        "collection": md.get("collection"),
        "creator": md.get("creator"),
        "date": md.get("date"),
        "description": md.get("description"),
        "publicdate": md.get("publicdate"),
        "uploader": md.get("uploader"),
        "subject": md.get("subject"),
        "licenseurl": md.get("licenseurl"),
        "item_size_bytes": data.get("item_size"),
        "item_size_human": _human_size(data.get("item_size")),
        "files_count": data.get("files_count"),
        "server": data.get("server"),
        "dir": data.get("dir"),
        "item_url": f"https://archive.org/details/{identifier}",
    }
    if include_files:
        out["files"] = [_enrich_file(identifier, f) for f in data.get("files", [])]
    return out


@mcp.tool
async def list_files(
    identifier: Annotated[str, Field(description="Archive.org item identifier.")],
    formats: Annotated[
        list[str] | None,
        Field(description="Filter by format, e.g. ['MP3','VBR MP3','JPEG']. Case-insensitive."),
    ] = None,
    name_glob: Annotated[
        str | None,
        Field(description="fnmatch-style glob on filename, e.g. '*.mp3' or 'cover.*'."),
    ] = None,
    limit: Annotated[int, Field(ge=1, le=1000, description="Max files to return.")] = 100,
) -> dict[str, Any]:
    """List files in an item, with optional format/glob filtering.

    Each entry includes a ready-to-use `download_url`.
    """
    async with ArchiveClient() as c:
        files = await c.files(identifier)

    matches = [
        _enrich_file(identifier, f)
        for f in files
        if _matches(f.get("name", ""), f.get("format"), name_glob, formats)
    ]
    return {
        "identifier": identifier,
        "total_matching": len(matches),
        "returned": min(len(matches), limit),
        "files": matches[:limit],
    }


@mcp.tool
def get_file_url(
    identifier: Annotated[str, Field(description="Item identifier.")],
    filename: Annotated[str, Field(description="Exact filename as shown in list_files.")],
) -> dict[str, str]:
    """Build the canonical download URL for a file without fetching anything."""
    return {
        "url": f"https://archive.org/download/{identifier}/{filename}",
        "item_url": f"https://archive.org/details/{identifier}",
    }


@mcp.tool
async def download_file(
    identifier: Annotated[str, Field(description="Item identifier.")],
    filename: Annotated[str, Field(description="Exact filename from list_files.")],
    dest_dir: Annotated[
        str | None,
        Field(description="Directory to save into. Defaults to $MCARCHIVE_DOWNLOAD_ROOT/{identifier}."),
    ] = None,
    verify_md5: Annotated[
        str | None,
        Field(description="Expected MD5 hex digest (from list_files). If provided, checksum is verified."),
    ] = None,
    overwrite: Annotated[
        bool,
        Field(description="If false and file exists, resume the download (Range request)."),
    ] = False,
) -> dict[str, Any]:
    """Download a file to disk. Supports resume via HTTP Range when overwrite=false."""
    target_dir = Path(dest_dir).expanduser() if dest_dir else (DEFAULT_DOWNLOAD_ROOT / identifier)
    dest = target_dir / filename
    if overwrite and dest.exists():
        dest.unlink()

    async with ArchiveClient() as c:
        result = await c.download_to_file(identifier, filename, dest, verify_md5=verify_md5)

    result["identifier"] = identifier
    result["filename"] = filename
    result["size_human"] = _human_size(result.get("bytes"))
    return result


# ---------- resources ----------


@mcp.resource("archive://item/{identifier}")
async def item_resource(identifier: str) -> dict[str, Any]:
    """Expose item metadata as a readable MCP resource."""
    return await get_item_metadata.fn(identifier=identifier, include_files=False)  # type: ignore[attr-defined]


# ---------- entry point ----------


def main() -> None:
    print(f"mcarchive-org v{__version__} — Internet Archive MCP server")
    mcp.run()


if __name__ == "__main__":
    main()
