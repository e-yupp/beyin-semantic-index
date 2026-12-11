"""Read-only stdio MCP server exposing semantic_search and index_status."""

from __future__ import annotations

import argparse
from typing import Any, Sequence

from beyin_semantic.search import get_index_status, search_index


def semantic_search_tool(
    query: str,
    limit: int = 5,
    project: str | None = None,
    *,
    db_path: str | None = None,
    fts_only: bool = False,
) -> dict[str, Any]:
    """Search the local privacy-filtered Beyin hybrid index (FTS5 + multilingual embeddings)."""
    try:
        resp = search_index(
            query=query,
            db_path=db_path,
            limit=max(1, min(int(limit), 20)),
            project=project,
            fts_only=fts_only,
            local_files_only=True,
        )
        return resp.to_dict(max_content_chars=1200)
    except FileNotFoundError as exc:
        return {
            "query": query,
            "mode": "uninitialized",
            "abstained": True,
            "count": 0,
            "error": str(exc),
            "results": [],
        }


def index_status_tool(*, db_path: str | None = None) -> dict[str, Any]:
    """Return read-only status metadata for the local Beyin semantic index."""
    return get_index_status(db_path=db_path)


def create_mcp_server(db_path: str | None = None, fts_only: bool = False) -> Any:
    """Create and configure the official MCP FastMCP server instance."""
    # mcp 2.x renamed FastMCP to MCPServer; the venv is locked to 2.x
    from mcp.server.mcpserver import MCPServer  # type: ignore

    mcp = MCPServer("beyin-semantic-index")

    @mcp.tool()
    def semantic_search(
        query: str,
        limit: int = 5,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Search the local privacy-gated Beyin vault index using hybrid FTS5 + multilingual vectors."""
        return semantic_search_tool(
            query=query,
            limit=limit,
            project=project,
            db_path=db_path,
            fts_only=fts_only,
        )

    @mcp.tool()
    def index_status() -> dict[str, Any]:
        """Inspect index health, document/chunk counts, embedding mode, and indexed projects."""
        return index_status_tool(db_path=db_path)

    return mcp


def run_stdio_server(db_path: str | None = None, fts_only: bool = False) -> None:
    mcp = create_mcp_server(db_path=db_path, fts_only=fts_only)
    mcp.run(transport="stdio")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="beyin-sem-mcp",
        description="Stdio MCP server for beyin-semantic-index.",
    )
    parser.add_argument("--db", default=None, help="Path to SQLite index outside the vault.")
    parser.add_argument("--fts-only", action="store_true", help="Force FTS5-only retrieval.")
    args = parser.parse_args(argv)
    run_stdio_server(db_path=args.db, fts_only=args.fts_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
