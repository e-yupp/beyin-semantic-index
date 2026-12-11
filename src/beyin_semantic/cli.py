"""CLI entrypoint for beyin-sem."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from beyin_semantic.embedder import DEFAULT_MODEL
from beyin_semantic.evaluator import EvalConfig, evaluate_selftest
from beyin_semantic.indexer import index_vault
from beyin_semantic.search import get_index_status, search_index


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _format_eval_report(report: dict) -> str:
    ov = report["overall"]
    lines = [
        f"Mode: {report['mode']} | Model: {report.get('embedding_model') or 'none'} | Questions: {report['question_count']} | Controls: {report['control_count']}",
        "",
        f"{'Category':<14} {'N':>3} {'Recall@5':>9} {'SrcRec@5':>9} {'MRR':>8} {'StaleOut':>9} {'CtrlFail':>9} {'Med(ms)':>8}",
        "-" * 77,
    ]
    stale_str = (
        f"{ov['stale_outranked_rate']*100:6.1f}%"
        if ov["stale_outranked_rate"] is not None
        else "      n/a"
    )
    ctrl_str = f"{ov['controls_abstention_fail_rate']*100:6.1f}%"
    lines.append(
        f"{'overall':<14} {ov['n']:>3} {ov['recall_at_5']*100:7.1f}%  {ov['source_recall_at_5']*100:7.1f}%  "
        f"{ov['mrr']:>8.4f} {stale_str:>9} {ctrl_str:>9} {ov['median_latency_ms']:>8.1f}"
    )
    for cat, stats in report.get("by_category", {}).items():
        cat_stale = (
            f"{stats['stale_outranked_rate']*100:6.1f}%"
            if stats["stale_outranked_rate"] is not None
            else "      n/a"
        )
        lines.append(
            f"{cat:<14} {stats['n']:>3} {stats['recall_at_5']*100:7.1f}%  {stats['source_recall_at_5']*100:7.1f}%  "
            f"{stats['mrr']:>8.4f} {cat_stale:>9} {'':>9} {'':>8}"
        )
    if report.get("misses"):
        lines.append("")
        lines.append(f"Misses ({len(report['misses'])}):")
        for m in report["misses"]:
            lines.append(f"  - [{m['category']}] {m['query']} -> got={m['got_sources'][:3]}")
    if report.get("control_failures"):
        lines.append("")
        lines.append(f"Control abstention failures ({len(report['control_failures'])}):")
        for cf in report["control_failures"]:
            lines.append(f"  - {cf['query']} -> got={cf['got_sources'][:3]}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beyin-sem",
        description="Local-only, privacy-gated hybrid FTS5 + multilingual vector search for Beyin vaults.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Read vault and update external SQLite index.")
    p_idx.add_argument("--vault", required=True, help="Path to Obsidian vault root (read-only).")
    p_idx.add_argument("--db", default=None, help="Path to SQLite index outside the vault.")
    p_idx.add_argument("--model", default=None, help=f"FastEmbed model name (default: {DEFAULT_MODEL}).")
    p_idx.add_argument("--fts-only", action="store_true", help="Skip embeddings and build FTS5-only index.")
    p_idx.add_argument("--local-files-only", action="store_true", help="Only load already-cached embedding model.")
    p_idx.add_argument("--rebuild", action="store_true", help="Drop and rebuild index tables from scratch.")
    p_idx.add_argument("--json", action="store_true", help="Output JSON.")

    p_srch = sub.add_parser("search", help="Search the semantic + FTS5 index.")
    p_srch.add_argument("query", help="Search query text.")
    p_srch.add_argument("--db", default=None, help="Path to SQLite index.")
    p_srch.add_argument("--limit", type=int, default=5, help="Max results (default: 5).")
    p_srch.add_argument("--project", default=None, help="Filter by project slug.")
    p_srch.add_argument("--fts-only", action="store_true", help="Force FTS5-only retrieval.")
    p_srch.add_argument("--allow-download", action="store_true", help="Allow model download during search if uncached.")
    p_srch.add_argument("--min-score", type=float, default=None, help="Minimum RRF score (0 disables abstention).")
    p_srch.add_argument("--min-cosine", type=float, default=None, help="Minimum vector cosine similarity.")
    p_srch.add_argument("--min-bm25", type=float, default=2.0, help="Minimum |BM25| in FTS-only mode.")
    p_srch.add_argument("--include-superseded", action="store_true", help="Include superseded notes.")
    p_srch.add_argument("--json", action="store_true", help="Output JSON.")

    p_stat = sub.add_parser("status", help="Show index status and statistics.")
    p_stat.add_argument("--db", default=None, help="Path to SQLite index.")
    p_stat.add_argument("--json", action="store_true", help="Output JSON.")

    p_eval = sub.add_parser("eval", help="Evaluate index against selftest.json.")
    p_eval.add_argument("--questions", required=True, help="Path to selftest.json.")
    p_eval.add_argument("--db", default=None, help="Path to SQLite index.")
    p_eval.add_argument("--limit", type=int, default=5, help="Top-K cutoff (default: 5).")
    p_eval.add_argument("--fts-only", action="store_true", help="Evaluate in FTS5-only mode.")
    p_eval.add_argument("--allow-download", action="store_true", help="Allow model download if uncached.")
    p_eval.add_argument("--min-score", type=float, default=None, help="Minimum RRF score threshold.")
    p_eval.add_argument("--min-cosine", type=float, default=None, help="Minimum vector cosine threshold.")
    p_eval.add_argument("--min-bm25", type=float, default=2.0, help="Minimum |BM25| in FTS-only mode.")
    p_eval.add_argument("--json", action="store_true", help="Output JSON.")

    p_mcp = sub.add_parser("mcp", help="Run the stdio MCP server.")
    p_mcp.add_argument("--db", default=None, help="Path to SQLite index.")
    p_mcp.add_argument("--fts-only", action="store_true", help="Force FTS5-only search in MCP.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "index":
        stats = index_vault(
            args.vault,
            db_path=args.db,
            model_name=args.model,
            fts_only=args.fts_only,
            local_files_only=args.local_files_only,
            rebuild=args.rebuild,
        )
        if args.json:
            _print_json(stats.to_dict())
        else:
            print(
                f"Indexed ({stats.mode}) -> docs={stats.total_docs} "
                f"(+{stats.indexed_docs}/~{stats.updated_docs}/={stats.unchanged_docs}/-{stats.deleted_docs}), "
                f"excluded={stats.excluded_docs}, superseded={stats.superseded_docs}, "
                f"chunks={stats.total_chunks}, embedded={stats.embedded_chunks} in {stats.elapsed_ms:.1f} ms"
            )
            if stats.embedder_note:
                print(f"Note: {stats.embedder_note}", file=sys.stderr)
        return 0

    if args.command == "search":
        resp = search_index(
            args.query,
            db_path=args.db,
            limit=args.limit,
            project=args.project,
            fts_only=args.fts_only,
            local_files_only=not args.allow_download,
            min_score=args.min_score,
            min_cosine=args.min_cosine,
            min_bm25=args.min_bm25,
            include_superseded=args.include_superseded,
        )
        if args.json:
            _print_json(resp.to_dict())
        else:
            if resp.abstained:
                print(f"[abstained] No relevant matches ({resp.mode}, {resp.latency_ms:.1f} ms)")
            else:
                print(f"Results ({resp.mode}, {resp.latency_ms:.1f} ms):")
                for idx, h in enumerate(resp.results, start=1):
                    preview = " ".join(h.content.split())[:160]
                    print(
                        f"{idx}. {h.rel_path} [{h.heading}] "
                        f"(score={h.score:.4f}, cos={h.cosine}, bm25={h.bm25})\n   {preview}"
                    )
        return 0

    if args.command == "status":
        status = get_index_status(args.db)
        if args.json:
            _print_json(status)
        else:
            print(
                f"Exists: {status['exists']} | Mode: {status['mode']} | "
                f"Docs: {status['total_docs']} | Chunks: {status['total_chunks']} | "
                f"Embedded: {status['embedded_chunks']} | DB: {status['db_path']}"
            )
        return 0

    if args.command == "eval":
        cfg = EvalConfig(
            limit=args.limit,
            fts_only=args.fts_only,
            local_files_only=not args.allow_download,
            min_score=args.min_score,
            min_cosine=args.min_cosine,
            min_bm25=args.min_bm25,
        )
        report = evaluate_selftest(args.questions, db_path=args.db, config=cfg)
        if args.json:
            _print_json(report)
        else:
            print(_format_eval_report(report))
        return 0

    if args.command == "mcp":
        from beyin_semantic.mcp_server import run_stdio_server

        run_stdio_server(db_path=args.db, fts_only=args.fts_only)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
