"""Hybrid FTS5 + dense vector search with RRF (k=60) and abstention thresholding."""

from __future__ import annotations

import os
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from beyin_semantic.embedder import (
    Embedder,
    batch_cosine_similarity,
    default_min_cosine_for_model,
    load_embedder,
)
from beyin_semantic.indexer import normalize_for_fts, resolve_db_path

RRF_K = 60

_STOPWORDS: frozenset[str] = frozenset(
    {
        "ve", "ile", "icin", "için", "ama", "fakat", "veya", "ya", "da", "de",
        "mi", "mu", "mı", "mü", "ne", "nedir", "neden", "nasil", "nasıl",
        "hangi", "hangisi", "hangileri", "nerede", "kim", "bir", "bu", "su",
        "şu", "o", "gibi", "kadar", "daha", "en", "cok", "çok", "oldu",
        "olan", "olarak", "uzere", "üzere", "gore", "göre", "sonra", "once", "önce",
        "the", "and", "for", "with", "from", "into", "that", "this", "what",
        "which", "where", "when", "why", "how", "are", "was", "were", "can",
        "not", "you", "your", "out", "use", "using",
    }
)

_DIACRITIC_FOLD = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"})


def _fold_token(tok: str) -> str:
    nfc = unicodedata.normalize("NFC", tok).lower().replace("\u0307", "")
    return nfc.translate(_DIACRITIC_FOLD)


def extract_query_tokens(query: str) -> list[str]:
    """Extract normalized search tokens, dropping stopwords when content tokens exist."""
    raw_tokens = re.findall(r"[^\W_]+", normalize_for_fts(query), flags=re.UNICODE)
    folded = [_fold_token(t) for t in raw_tokens]
    cleaned = [t for t in folded if len(t) >= 2 or t.isdigit()]
    content = [t for t in cleaned if t not in _STOPWORDS]
    deduped: list[str] = []
    seen: set[str] = set()
    for t in (content if content else cleaned):
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped


def _build_fts_match(tokens: list[str]) -> str:
    if not tokens:
        return ""
    escaped = ['"' + t.replace('"', '""') + '"' for t in tokens]
    return " OR ".join(escaped)


@dataclass
class SearchHit:
    rel_path: str
    title: str
    heading: str
    content: str
    score: float
    rrf_score: float
    fts_rank: int | None = None
    vec_rank: int | None = None
    bm25: float | None = None
    cosine: float | None = None
    fts_matched_tokens: int = 0
    fts_coverage: float = 0.0
    stale_hint: bool = False
    is_superseded: bool = False
    project: str | None = None

    def to_dict(self, max_content_chars: int = 1200) -> dict[str, Any]:
        snippet = self.content
        if max_content_chars > 0 and len(snippet) > max_content_chars:
            snippet = snippet[:max_content_chars].rstrip() + "..."
        return {
            "rel_path": self.rel_path,
            "title": self.title,
            "heading": self.heading,
            "content": snippet,
            "score": round(self.score, 6),
            "rrf_score": round(self.rrf_score, 6),
            "fts_rank": self.fts_rank,
            "vec_rank": self.vec_rank,
            "bm25": round(self.bm25, 4) if self.bm25 is not None else None,
            "cosine": round(self.cosine, 4) if self.cosine is not None else None,
            "fts_matched_tokens": self.fts_matched_tokens,
            "fts_coverage": round(self.fts_coverage, 3),
            "stale_hint": self.stale_hint,
            "is_superseded": self.is_superseded,
            "project": self.project,
        }


@dataclass
class SearchResponse:
    query: str
    mode: str
    abstained: bool
    results: list[SearchHit] = field(default_factory=list)
    latency_ms: float = 0.0
    note: str | None = None

    def to_dict(self, max_content_chars: int = 1200) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "abstained": self.abstained,
            "count": len(self.results),
            "latency_ms": round(self.latency_ms, 2),
            "note": self.note,
            "results": [r.to_dict(max_content_chars=max_content_chars) for r in self.results],
        }


def get_index_status(db_path: str | Path | None = None) -> dict[str, Any]:
    """Return non-mutating status summary for an existing index database."""
    resolved = resolve_db_path(db_path)
    if not resolved.exists():
        return {
            "exists": False,
            "db_path": str(resolved),
            "mode": "uninitialized",
            "total_docs": 0,
            "total_chunks": 0,
            "embedded_chunks": 0,
        }

    conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)
    try:
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        doc_stats = conn.execute(
            """
            SELECT COUNT(*),
                   SUM(CASE WHEN is_superseded = 1 THEN 1 ELSE 0 END),
                   SUM(CASE WHEN stale_hint = 1 THEN 1 ELSE 0 END)
            FROM docs
            """
        ).fetchone()
        chunk_stats = conn.execute(
            """
            SELECT COUNT(*),
                   SUM(CASE WHEN embedding IS NOT NULL THEN 1 ELSE 0 END)
            FROM chunks
            """
        ).fetchone()
        projects = [
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT project FROM docs WHERE project IS NOT NULL ORDER BY project"
            ).fetchall()
        ]
    finally:
        conn.close()

    total_docs = int(doc_stats[0] or 0)
    superseded_docs = int(doc_stats[1] or 0)
    stale_hint_docs = int(doc_stats[2] or 0)
    total_chunks = int(chunk_stats[0] or 0)
    embedded_chunks = int(chunk_stats[1] or 0)
    mode = "hybrid" if embedded_chunks > 0 else "fts_only"

    return {
        "exists": True,
        "db_path": str(resolved),
        "vault_root": meta.get("vault_root"),
        "schema_version": meta.get("schema_version"),
        "last_indexed_at": meta.get("last_indexed_at"),
        "embedding_model": meta.get("embedding_model"),
        "mode": mode,
        "total_docs": total_docs,
        "superseded_docs": superseded_docs,
        "stale_hint_docs": stale_hint_docs,
        "total_chunks": total_chunks,
        "embedded_chunks": embedded_chunks,
        "projects": projects,
    }


def _count_token_matches(tokens: list[str], folded_haystack: str) -> tuple[int, float]:
    if not tokens:
        return 0, 0.0
    matched = sum(1 for t in tokens if t in folded_haystack)
    return matched, matched / len(tokens)


def search_index(
    query: str,
    db_path: str | Path | None = None,
    *,
    limit: int = 5,
    project: str | None = None,
    fts_only: bool = False,
    local_files_only: bool = True,
    embedder: Embedder | None = None,
    min_score: float | None = None,
    min_cosine: float | None = None,
    min_bm25: float = 2.0,
    include_superseded: bool = False,
    dedupe_docs: bool = True,
    rrf_k: int = RRF_K,
) -> SearchResponse:
    """Run hybrid FTS5 + cosine vector search fused with RRF (k=60) and abstention filtering."""
    t0 = time.perf_counter()
    resolved = resolve_db_path(db_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Index database not found: {resolved}. Run `beyin-sem index` first.")

    limit = max(1, int(limit))
    proj_filter = project.strip().lower() if isinstance(project, str) and project.strip() else None

    conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)
    try:
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        stored_model = meta.get("embedding_model")
        has_vectors_row = conn.execute(
            "SELECT 1 FROM chunks WHERE embedding IS NOT NULL LIMIT 1"
        ).fetchone()
        has_vectors = bool(has_vectors_row)
        total_docs_row = conn.execute("SELECT COUNT(*) FROM docs").fetchone()
        total_docs = int(total_docs_row[0] or 0) if total_docs_row else 0

        tokens = extract_query_tokens(query)
        if not tokens:
            # Empty or punctuation-only query: a vector search would return arbitrary nearest chunks.
            return SearchResponse(
                query=query,
                mode="hybrid" if (has_vectors and not fts_only) else "fts_only",
                abstained=True,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                note="empty_query",
            )

        active_embedder = embedder
        note: str | None = None
        if not fts_only and has_vectors and active_embedder is None:
            active_embedder, err = load_embedder(
                model_name=stored_model,
                fts_only=False,
                local_files_only=local_files_only,
            )
            if active_embedder is None and err:
                note = err

        use_vectors = bool(not fts_only and has_vectors and active_embedder is not None)
        mode = "hybrid" if use_vectors else "fts_only"

        fts_match = _build_fts_match(tokens)
        candidate_k = max(80, limit * 15)

        where_clauses = []
        params_common: list[Any] = []
        if not include_superseded:
            where_clauses.append("d.is_superseded = 0")
        if proj_filter is not None:
            where_clauses.append("LOWER(COALESCE(d.project, '')) = ?")
            params_common.append(proj_filter)

        extra_where = (" AND " + " AND ".join(where_clauses)) if where_clauses else ""

        fts_rows: list[tuple[Any, ...]] = []
        if fts_match:
            sql_fts = f"""
                SELECT c.chunk_id, d.doc_id, d.rel_path, d.title, c.heading, c.content,
                       d.stale_hint, d.is_superseded, d.project,
                       bm25(chunks_fts, 2.2, 2.5, 1.8, 1.0, 0.9) AS bm25_score
                FROM chunks_fts
                JOIN chunks c ON c.chunk_id = chunks_fts.rowid
                JOIN docs d ON d.doc_id = c.doc_id
                WHERE chunks_fts MATCH ? {extra_where}
                ORDER BY bm25_score ASC
                LIMIT ?
            """
            fts_rows = conn.execute(
                sql_fts, [fts_match, *params_common, candidate_k]
            ).fetchall()

        vec_ranked: list[tuple[int, float]] = []
        vec_meta_map: dict[int, tuple[Any, ...]] = {}
        if use_vectors and active_embedder is not None:
            q_blob = active_embedder.embed_query(query)
            sql_vec = f"""
                SELECT c.chunk_id, d.doc_id, d.rel_path, d.title, c.heading, c.content,
                       d.stale_hint, d.is_superseded, d.project, c.embedding
                FROM chunks c
                JOIN docs d ON d.doc_id = c.doc_id
                WHERE c.embedding IS NOT NULL {extra_where}
            """
            vec_rows = conn.execute(sql_vec, params_common).fetchall()
            if vec_rows:
                blobs = [row[9] for row in vec_rows]
                sims = batch_cosine_similarity(q_blob, blobs)
                scored_pairs = sorted(
                    ((i, sims[i]) for i in range(len(vec_rows))),
                    key=lambda x: x[1],
                    reverse=True,
                )[:candidate_k]
                for idx, sim in scored_pairs:
                    row = vec_rows[idx]
                    cid = int(row[0])
                    vec_ranked.append((cid, float(sim)))
                    vec_meta_map[cid] = row[:9]

        candidates: dict[int, dict[str, Any]] = {}
        for rank_idx, row in enumerate(fts_rows, start=1):
            cid = int(row[0])
            candidates[cid] = {
                "doc_id": int(row[1]),
                "rel_path": str(row[2]),
                "title": str(row[3]),
                "heading": str(row[4]),
                "content": str(row[5]),
                "stale_hint": bool(row[6]),
                "is_superseded": bool(row[7]),
                "project": row[8],
                "fts_rank": rank_idx,
                "bm25": float(row[9]),
                "vec_rank": None,
                "cosine": None,
            }

        for rank_idx, (cid, sim) in enumerate(vec_ranked, start=1):
            if cid not in candidates:
                row = vec_meta_map[cid]
                candidates[cid] = {
                    "doc_id": int(row[1]),
                    "rel_path": str(row[2]),
                    "title": str(row[3]),
                    "heading": str(row[4]),
                    "content": str(row[5]),
                    "stale_hint": bool(row[6]),
                    "is_superseded": bool(row[7]),
                    "project": row[8],
                    "fts_rank": None,
                    "bm25": None,
                    "vec_rank": rank_idx,
                    "cosine": sim,
                }
            else:
                candidates[cid]["vec_rank"] = rank_idx
                candidates[cid]["cosine"] = sim

        disable_abstention = (
            min_score is not None
            and min_score <= 0.0
            and (min_cosine is None or min_cosine <= 0.0)
        )

        eff_min_cosine = (
            min_cosine
            if min_cosine is not None
            else default_min_cosine_for_model(stored_model or "")
        )

        hits: list[tuple[int, SearchHit]] = []
        for _cid, item in candidates.items():
            fts_rank = item["fts_rank"]
            vec_rank = item["vec_rank"]
            rrf = (1.0 / (rrf_k + fts_rank) if fts_rank is not None else 0.0) + (
                1.0 / (rrf_k + vec_rank) if vec_rank is not None else 0.0
            )
            score = rrf * (0.65 if (item["stale_hint"] and not include_superseded) else 1.0)

            folded_haystack = _fold_token(
                f"{item['rel_path']} {item['title']} {item['heading']} {item['content']}"
            )
            matched_cnt, coverage = _count_token_matches(tokens, folded_haystack)
            bm25_val = item["bm25"]
            cos_val = item["cosine"]

            if not disable_abstention:
                if use_vectors:
                    sim_ok = cos_val is not None and cos_val >= eff_min_cosine
                    lex_ok = (
                        matched_cnt >= 2
                        and coverage >= 0.45
                        and bm25_val is not None
                        and abs(bm25_val) >= 3.0
                    )
                    if not (sim_ok or lex_ok):
                        continue
                    if min_score is not None and score < min_score:
                        continue
                else:
                    if bm25_val is None:
                        continue
                    required_matches = 2 if len(tokens) >= 2 else 1
                    if len(tokens) >= 5:
                        required_matches = max(2, (len(tokens) * 2 + 4) // 5)
                    if matched_cnt < required_matches and coverage < 0.5:
                        continue
                    if total_docs >= 10 and coverage < 0.65:
                        required_bm25 = min_bm25 if len(tokens) >= 2 else (min_bm25 * 0.5)
                        if abs(bm25_val) < required_bm25:
                            continue
                    if min_score is not None and score < min_score:
                        continue

            hits.append(
                (
                    item["doc_id"],
                    SearchHit(
                        rel_path=item["rel_path"],
                        title=item["title"],
                        heading=item["heading"],
                        content=item["content"],
                        score=score,
                        rrf_score=rrf,
                        fts_rank=fts_rank,
                        vec_rank=vec_rank,
                        bm25=bm25_val,
                        cosine=cos_val,
                        fts_matched_tokens=matched_cnt,
                        fts_coverage=coverage,
                        stale_hint=item["stale_hint"],
                        is_superseded=item["is_superseded"],
                        project=item["project"],
                    ),
                )
            )

        hits.sort(key=lambda pair: pair[1].score, reverse=True)

        final_results: list[SearchHit] = []
        seen_doc_ids: set[int] = set()
        for doc_id, hit in hits:
            if dedupe_docs:
                if doc_id in seen_doc_ids:
                    continue
                seen_doc_ids.add(doc_id)
            final_results.append(hit)
            if len(final_results) >= limit:
                break

        return SearchResponse(
            query=query,
            mode=mode,
            abstained=(len(final_results) == 0),
            results=final_results,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            note=note,
        )
    finally:
        conn.close()
