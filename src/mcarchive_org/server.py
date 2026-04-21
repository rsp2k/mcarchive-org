"""FastMCP server exposing archive.org search, metadata, and download."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

from fastmcp import FastMCP
from pydantic import Field

from mcarchive_org import __version__
from mcarchive_org.client import (
    ArchiveClient,
    ArchiveError,
    validate_filename,
    validate_identifier,
)


def _resolve_download_root() -> Path:
    """Resolve the download root lazily so env-var changes after import are honored."""
    return Path(
        os.environ.get("MCARCHIVE_DOWNLOAD_ROOT", str(Path.cwd() / "downloads"))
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


def _parse_size(raw: Any) -> int | None:
    """Best-effort int parse of archive.org size fields. None if unparseable."""
    if raw is None:
        return None
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return None


def _enrich_file(identifier: str, f: dict[str, Any]) -> dict[str, Any]:
    name = f.get("name", "")
    size = _parse_size(f.get("size"))
    return {
        "name": name,
        "format": f.get("format"),
        "size": size,
        "size_human": _human_size(size if size is not None else f.get("size")),
        "md5": f.get("md5"),
        "sha1": f.get("sha1"),
        "mtime": f.get("mtime"),
        "source": f.get("source"),
        "download_url": f"https://archive.org/download/{identifier}/{quote(name, safe='/')}",
    }


def _matches(name: str, format_: str | None, name_glob: str | None, formats: list[str] | None) -> bool:
    if name_glob and not fnmatch.fnmatchcase(name, name_glob):
        return False
    return not (formats and (format_ or "").lower() not in {f.lower() for f in formats})


def _confine_dest(identifier: str, filename: str, dest_dir: str | None) -> Path:
    """Construct + verify the download destination path.

    Validates inputs, resolves the path, and asserts it lives inside the allowed
    download root. Raises ValueError on any escape attempt — never returns an
    unsafe path.
    """
    validate_identifier(identifier)
    validate_filename(filename)

    download_root = _resolve_download_root().resolve()
    if dest_dir:
        target_dir = Path(dest_dir).expanduser().resolve()
    else:
        target_dir = (download_root / identifier).resolve()

    target_dir.mkdir(parents=True, exist_ok=True)
    if target_dir.is_symlink():
        raise ValueError(f"download directory must not be a symlink: {target_dir}")

    # Build dest, then resolve and confirm containment. Path.resolve() collapses
    # '..' even on non-existent leaves, so escape attempts surface here.
    dest = (target_dir / filename).resolve()
    if not dest.is_relative_to(target_dir):
        raise ValueError(
            f"refusing destination outside target dir: {dest} not under {target_dir}"
        )
    return dest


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
    return await _fetch_item_metadata(identifier, include_files=include_files)


async def _fetch_item_metadata(identifier: str, include_files: bool) -> dict[str, Any]:
    """Shared metadata-fetching logic. Used by both the tool and the MCP resource
    so neither has to depend on the other's `.fn` attribute."""
    validate_identifier(identifier)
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
    validate_identifier(identifier)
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
    validate_identifier(identifier)
    validate_filename(filename)
    return {
        "url": f"https://archive.org/download/{identifier}/{quote(filename, safe='/')}",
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
    """Download a file to disk. Supports resume via HTTP Range when overwrite=false.

    The destination is path-confined to either `dest_dir` (when given) or
    $MCARCHIVE_DOWNLOAD_ROOT/{identifier}. Filenames containing '..', absolute
    paths, or NUL bytes are rejected before any FS or network I/O.
    """
    dest = _confine_dest(identifier, filename, dest_dir)
    if overwrite and dest.exists() and not dest.is_symlink():
        dest.unlink()
    elif overwrite and dest.is_symlink():
        # Don't follow the symlink to delete the target; remove the link itself.
        dest.unlink()

    try:
        async with ArchiveClient() as c:
            result = await c.download_to_file(identifier, filename, dest, verify_md5=verify_md5)
    except ArchiveError as e:
        # Re-raise with the destination context so the caller can act on it.
        raise ArchiveError(f"{e} (dest={dest})") from e

    result["identifier"] = identifier
    result["filename"] = filename
    result["size_human"] = _human_size(result.get("bytes_written"))
    return result


# ---------- resources ----------


@mcp.resource("archive://item/{identifier}")
async def item_resource(identifier: str) -> dict[str, Any]:
    """Expose item metadata as a readable MCP resource."""
    return await _fetch_item_metadata(identifier, include_files=False)


# ---------- entry point ----------


def main() -> None:
    print(f"mcarchive-org v{__version__} — Internet Archive MCP server")
    mcp.run()


if __name__ == "__main__":
    main()
