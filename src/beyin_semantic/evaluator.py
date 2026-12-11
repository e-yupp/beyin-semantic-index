"""Evaluation harness compatible with Beyin V3 knowledge/v3/selftest.json."""

from __future__ import annotations

import json
import statistics
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beyin_semantic.embedder import Embedder, load_embedder
from beyin_semantic.search import get_index_status, search_index


def _norm_ws(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def _norm_path(path: str) -> str:
    return unicodedata.normalize("NFC", path).strip("/")


@dataclass
class EvalConfig:
    limit: int = 5
    fts_only: bool = False
    local_files_only: bool = True
    min_score: float | None = None
    min_cosine: float | None = None
    min_bm25: float = 2.0


def evaluate_selftest(
    questions_path: str | Path,
    db_path: str | Path | None = None,
    *,
    config: EvalConfig | None = None,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Run selftest.json evaluation and compute Recall@5, SrcRec@5, MRR, StaleOut, CtrlFail, median ms."""
    cfg = config or EvalConfig()
    q_file = Path(questions_path).expanduser().resolve()
    payload = json.loads(q_file.read_text(encoding="utf-8"))
    questions = payload.get("questions") or []
    controls = payload.get("controls") or []

    status = get_index_status(db_path)
    active_embedder = embedder
    if active_embedder is None and not cfg.fts_only and status.get("embedded_chunks", 0) > 0:
        active_embedder, _err = load_embedder(
            model_name=status.get("embedding_model"),
            fts_only=False,
            local_files_only=cfg.local_files_only,
        )

    effective_mode = (
        "hybrid"
        if (not cfg.fts_only and status.get("embedded_chunks", 0) > 0 and active_embedder is not None)
        else "fts_only"
    )

    records: list[dict[str, Any]] = []
    latencies: list[float] = []

    for q in questions:
        query = str(q["query"])
        category = str(q.get("category") or "unknown")
        primary_source = _norm_path(str(q["source"]))
        expected_sources = [_norm_path(str(s)) for s in (q.get("sources") or [primary_source])]
        expected_set = set(expected_sources)
        stale_sources = [_norm_path(str(s)) for s in (q.get("stale_sources") or [])]
        stale_set = set(stale_sources)
        target_sentence = _norm_ws(str(q.get("sentence") or ""))

        resp = search_index(
            query,
            db_path=db_path,
            limit=cfg.limit,
            fts_only=(effective_mode == "fts_only"),
            local_files_only=cfg.local_files_only,
            embedder=active_embedder,
            min_score=cfg.min_score,
            min_cosine=cfg.min_cosine,
            min_bm25=cfg.min_bm25,
        )
        latencies.append(resp.latency_ms)

        got_sources = [_norm_path(hit.rel_path) for hit in resp.results]
        source_hit = any(src in expected_set for src in got_sources)

        source_rr = 0.0
        for idx, src in enumerate(got_sources, start=1):
            if src in expected_set:
                source_rr = 1.0 / idx
                break

        hit = False
        rr = 0.0
        if target_sentence:
            for idx, item in enumerate(resp.results, start=1):
                src = _norm_path(item.rel_path)
                if src in expected_set and target_sentence in _norm_ws(item.content):
                    hit = True
                    rr = 1.0 / idx
                    break
        else:
            hit = source_hit
            rr = source_rr

        has_stale_ref = len(stale_set) > 0
        stale_present = any(src in stale_set for src in got_sources)
        stale_outranked = False
        if has_stale_ref and stale_present:
            first_stale_rank = next(
                (i for i, s in enumerate(got_sources) if s in stale_set), 10**9
            )
            first_canon_rank = next(
                (i for i, s in enumerate(got_sources) if s in expected_set), 10**9
            )
            stale_outranked = first_stale_rank < first_canon_rank

        records.append(
            {
                "query": query,
                "category": category,
                "expected": expected_sources,
                "got_sources": got_sources,
                "hit": hit,
                "source_hit": source_hit,
                "rr": round(rr, 4),
                "source_rr": round(source_rr, 4),
                "has_stale_ref": has_stale_ref,
                "stale_present": stale_present,
                "stale_outranked": stale_outranked,
                "latency_ms": round(resp.latency_ms, 2),
            }
        )

    control_failures: list[dict[str, Any]] = []
    for ctrl in controls:
        c_query = str(ctrl["query"] if isinstance(ctrl, dict) else ctrl)
        resp = search_index(
            c_query,
            db_path=db_path,
            limit=cfg.limit,
            fts_only=(effective_mode == "fts_only"),
            local_files_only=cfg.local_files_only,
            embedder=active_embedder,
            min_score=cfg.min_score,
            min_cosine=cfg.min_cosine,
            min_bm25=cfg.min_bm25,
        )
        latencies.append(resp.latency_ms)
        if resp.results:
            control_failures.append(
                {
                    "query": c_query,
                    "failed_abstention": True,
                    "got_sources": [_norm_path(h.rel_path) for h in resp.results],
                    "latency_ms": round(resp.latency_ms, 2),
                }
            )

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {
                "n": 0,
                "recall_at_5": 0.0,
                "source_recall_at_5": 0.0,
                "mrr": 0.0,
                "source_mrr": 0.0,
                "stale_outranked_rate": None,
            }
        stale_items = [r for r in items if r["has_stale_ref"]]
        stale_rate = (
            round(sum(1 for r in stale_items if r["stale_outranked"]) / len(stale_items), 4)
            if stale_items
            else None
        )
        return {
            "n": n,
            "recall_at_5": round(sum(1 for r in items if r["hit"]) / n, 4),
            "source_recall_at_5": round(sum(1 for r in items if r["source_hit"]) / n, 4),
            "mrr": round(sum(r["rr"] for r in items) / n, 4),
            "source_mrr": round(sum(r["source_rr"] for r in items) / n, 4),
            "stale_outranked_rate": stale_rate,
        }

    overall = summarize(records)
    controls_n = len(controls)
    controls_fail_count = len(control_failures)
    overall["controls_n"] = controls_n
    overall["controls_fail_count"] = controls_fail_count
    overall["controls_abstention_fail_rate"] = (
        round(controls_fail_count / controls_n, 4) if controls_n > 0 else 0.0
    )
    overall["median_latency_ms"] = (
        round(statistics.median(latencies), 2) if latencies else 0.0
    )

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in records}):
        by_category[cat] = summarize([r for r in records if r["category"] == cat])

    misses = [r for r in records if not r["hit"]]

    return {
        "questions_path": str(q_file),
        "db_path": status.get("db_path"),
        "mode": effective_mode,
        "embedding_model": status.get("embedding_model"),
        "question_count": len(questions),
        "control_count": controls_n,
        "overall": overall,
        "by_category": by_category,
        "misses": misses,
        "control_failures": control_failures,
    }
