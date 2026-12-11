"""Read-only vault scanner and incremental SQLite FTS5 + vector indexer."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from beyin_semantic.chunker import chunk_markdown, extract_title
from beyin_semantic.embedder import Embedder, load_embedder
from beyin_semantic.privacy import (
    GateDecision,
    evaluate_note,
    is_excluded_rel_path,
)

SCHEMA_VERSION = "1"
DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "beyin-semantic-index" / "index.sqlite3"


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path).expanduser().resolve()
    env_db = os.environ.get("BEYIN_SEM_DB")
    if env_db:
        return Path(env_db).expanduser().resolve()
    return DEFAULT_DB_PATH.expanduser().resolve()


def ensure_db_outside_vault(db_path: Path, vault_root: Path) -> None:
    resolved_db = db_path.resolve()
    resolved_vault = vault_root.resolve()
    if resolved_db.is_relative_to(resolved_vault):
        raise ValueError(
            f"Refusing to place index database inside the vault ({resolved_db} inside {resolved_vault})."
        )


def normalize_for_fts(text: str) -> str:
    """Fold Turkish dotless i/dotted I so FTS5 unicode61 matches ASCII and Turkish forms symmetrically."""
    nfc = unicodedata.normalize("NFC", text)
    return nfc.replace("ı", "i").replace("İ", "i").replace("I", "i")


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS docs (
            doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
            rel_path TEXT UNIQUE NOT NULL,
            note_id TEXT,
            title TEXT NOT NULL,
            project TEXT,
            mtime_ns INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            frontmatter_json TEXT NOT NULL DEFAULT '{}',
            supersedes_json TEXT NOT NULL DEFAULT '[]',
            older_refs_json TEXT NOT NULL DEFAULT '[]',
            base_stale_hint INTEGER NOT NULL DEFAULT 0,
            is_superseded INTEGER NOT NULL DEFAULT 0,
            stale_hint INTEGER NOT NULL DEFAULT 0,
            chunk_count INTEGER NOT NULL DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_docs_project ON docs(project);
        CREATE INDEX IF NOT EXISTS idx_docs_superseded ON docs(is_superseded);

        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL REFERENCES docs(doc_id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            heading TEXT NOT NULL,
            content TEXT NOT NULL,
            char_count INTEGER NOT NULL,
            embedding BLOB
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            rel_path,
            title,
            heading,
            content,
            search_norm,
            tokenize='unicode61 remove_diacritics 2'
        );
        """
    )


def _derive_project(rel_path: str, meta: dict[str, Any]) -> str | None:
    proj = meta.get("project") if meta else None
    if isinstance(proj, str) and proj.strip():
        return proj.strip().lower()
    parts = rel_path.split("/")
    if len(parts) >= 2 and parts[0].lower() == "projects":
        return parts[1].lower()
    return None


def _get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return str(row[0]) if row else None


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


def _delete_doc(conn: sqlite3.Connection, doc_id: int) -> None:
    conn.execute(
        "DELETE FROM chunks_fts WHERE rowid IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)",
        (doc_id,),
    )
    conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
    conn.execute("DELETE FROM docs WHERE doc_id = ?", (doc_id,))


def _resolve_target_doc_ids(
    ref: str,
    source_rel: str,
    by_rel: dict[str, int],
    by_rel_no_ext: dict[str, int],
    by_note_id: dict[str, int],
    by_stem: dict[str, list[int]],
) -> list[int]:
    norm = unicodedata.normalize("NFC", ref).strip("/").lower()
    if not norm:
        return []
    if norm in by_note_id:
        return [by_note_id[norm]]
    if norm in by_rel:
        return [by_rel[norm]]
    if norm in by_rel_no_ext:
        return [by_rel_no_ext[norm]]
    if norm.endswith(".md") and norm[:-3] in by_rel_no_ext:
        return [by_rel_no_ext[norm[:-3]]]

    source_dir = str(Path(source_rel).parent).lower()
    if source_dir and source_dir != ".":
        rel_candidate = f"{source_dir}/{norm}"
        if rel_candidate in by_rel_no_ext:
            return [by_rel_no_ext[rel_candidate]]
        if rel_candidate in by_rel:
            return [by_rel[rel_candidate]]

    if "/" in norm:
        suffix = norm[:-3] if norm.endswith(".md") else norm
        matches = [did for rel_no_ext, did in by_rel_no_ext.items() if rel_no_ext.endswith("/" + suffix)]
        if matches:
            return matches

    # A bare stem shared by several notes (e.g. Threads.md per project) is ambiguous: resolve nothing.
    stem_matches = by_stem.get(Path(norm).stem.lower(), [])
    return list(stem_matches) if len(stem_matches) == 1 else []


def _recompute_supersedes_and_staleness(conn: sqlite3.Connection) -> int:
    rows = conn.execute(
        "SELECT doc_id, rel_path, note_id, supersedes_json, older_refs_json, base_stale_hint FROM docs"
    ).fetchall()

    by_rel: dict[str, int] = {}
    by_rel_no_ext: dict[str, int] = {}
    by_note_id: dict[str, int] = {}
    by_stem: dict[str, list[int]] = {}

    for doc_id, rel_path, note_id, *_ in rows:
        rel_low = unicodedata.normalize("NFC", rel_path).lower()
        no_ext = rel_low[:-3] if rel_low.endswith(".md") else rel_low
        by_rel[rel_low] = doc_id
        by_rel_no_ext[no_ext] = doc_id
        if note_id:
            by_note_id[str(note_id).strip().lower()] = doc_id
        stem = Path(rel_low).stem.lower()
        by_stem.setdefault(stem, []).append(doc_id)

    superseded_ids: set[int] = set()
    stale_hint_ids: set[int] = set()

    for doc_id, rel_path, _note_id, sup_json, older_json, base_stale in rows:
        if base_stale:
            stale_hint_ids.add(doc_id)

        try:
            sup_refs = json.loads(sup_json or "[]")
        except json.JSONDecodeError:
            sup_refs = []
        for ref in sup_refs:
            for target_id in _resolve_target_doc_ids(
                str(ref), rel_path, by_rel, by_rel_no_ext, by_note_id, by_stem
            ):
                if target_id != doc_id:
                    superseded_ids.add(target_id)

        try:
            older_refs = json.loads(older_json or "[]")
        except json.JSONDecodeError:
            older_refs = []
        for ref in older_refs:
            for target_id in _resolve_target_doc_ids(
                str(ref), rel_path, by_rel, by_rel_no_ext, by_note_id, by_stem
            ):
                if target_id != doc_id:
                    stale_hint_ids.add(target_id)

    conn.execute("UPDATE docs SET is_superseded = 0, stale_hint = base_stale_hint")
    if superseded_ids:
        conn.executemany(
            "UPDATE docs SET is_superseded = 1 WHERE doc_id = ?",
            [(did,) for did in superseded_ids],
        )
    if stale_hint_ids:
        conn.executemany(
            "UPDATE docs SET stale_hint = 1 WHERE doc_id = ?",
            [(did,) for did in stale_hint_ids],
        )
    return len(superseded_ids)


@dataclass
class IndexStats:
    vault_root: str
    db_path: str
    mode: str
    model_name: str | None
    embedder_note: str | None = None
    scanned_files: int = 0
    indexed_docs: int = 0
    updated_docs: int = 0
    unchanged_docs: int = 0
    deleted_docs: int = 0
    excluded_docs: int = 0
    excluded_reasons: dict[str, int] = field(default_factory=dict)
    superseded_docs: int = 0
    total_docs: int = 0
    total_chunks: int = 0
    embedded_chunks: int = 0
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "vault_root": self.vault_root,
            "db_path": self.db_path,
            "mode": self.mode,
            "model_name": self.model_name,
            "embedder_note": self.embedder_note,
            "scanned_files": self.scanned_files,
            "indexed_docs": self.indexed_docs,
            "updated_docs": self.updated_docs,
            "unchanged_docs": self.unchanged_docs,
            "deleted_docs": self.deleted_docs,
            "excluded_docs": self.excluded_docs,
            "excluded_reasons": self.excluded_reasons,
            "superseded_docs": self.superseded_docs,
            "total_docs": self.total_docs,
            "total_chunks": self.total_chunks,
            "embedded_chunks": self.embedded_chunks,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def index_vault(
    vault_root: str | Path,
    db_path: str | Path | None = None,
    *,
    model_name: str | None = None,
    fts_only: bool = False,
    local_files_only: bool = False,
    embedder: Embedder | None = None,
    rebuild: bool = False,
    batch_size: int = 32,
) -> IndexStats:
    """Scan vault_root read-only, enforce privacy gates, and incrementally update SQLite index."""
    t0 = time.perf_counter()
    v_root = Path(vault_root).expanduser().resolve()
    if not v_root.is_dir():
        raise FileNotFoundError(f"Vault directory not found: {v_root}")

    resolved_db = resolve_db_path(db_path)
    ensure_db_outside_vault(resolved_db, v_root)
    if not resolved_db.parent.exists():
        resolved_db.parent.mkdir(parents=True)
        os.chmod(resolved_db.parent, 0o700)
    if not resolved_db.exists():
        resolved_db.touch(mode=0o600)
        os.chmod(resolved_db, 0o600)  # touch's mode is filtered by umask

    active_embedder = embedder
    embedder_note: str | None = None
    if active_embedder is None:
        active_embedder, embedder_note = load_embedder(
            model_name=model_name,
            fts_only=fts_only,
            local_files_only=local_files_only,
        )

    stats = IndexStats(
        vault_root=str(v_root),
        db_path=str(resolved_db),
        mode="hybrid" if active_embedder is not None else "fts_only",
        model_name=active_embedder.model_name if active_embedder is not None else None,
        embedder_note=embedder_note,
    )

    conn = sqlite3.connect(str(resolved_db))
    try:
        init_db(conn)
        if rebuild:
            conn.executescript(
                "DELETE FROM chunks_fts; DELETE FROM chunks; DELETE FROM docs;"
            )

        stored_model = _get_meta(conn, "embedding_model")
        model_changed = (
            active_embedder is not None
            and stored_model is not None
            and stored_model != active_embedder.model_name
        )

        existing_rows = conn.execute(
            """
            SELECT d.doc_id, d.rel_path, d.mtime_ns, d.sha256,
                   SUM(CASE WHEN c.embedding IS NULL THEN 1 ELSE 0 END) AS missing_emb
            FROM docs d
            LEFT JOIN chunks c ON c.doc_id = d.doc_id
            GROUP BY d.doc_id
            """
        ).fetchall()
        existing_map: dict[str, tuple[int, int, str, int]] = {
            row[1]: (int(row[0]), int(row[2]), str(row[3]), int(row[4] or 0))
            for row in existing_rows
        }

        seen_paths: set[str] = set()
        pending_embed_chunks: list[tuple[int, str]] = []

        def record_exclusion(reason: str | None) -> None:
            key = reason or "excluded"
            stats.excluded_docs += 1
            stats.excluded_reasons[key] = stats.excluded_reasons.get(key, 0) + 1

        for dirpath, dirnames, filenames in os.walk(v_root, followlinks=False):
            cur_dir = Path(dirpath)
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                cand_dir = cur_dir / dname
                if cand_dir.is_symlink():
                    record_exclusion("symlink_dir")
                    continue
                try:
                    rel_dir = unicodedata.normalize(
                        "NFC", cand_dir.relative_to(v_root).as_posix()
                    )
                except ValueError:
                    continue
                excluded, reason = is_excluded_rel_path(rel_dir)
                if excluded:
                    record_exclusion(reason)
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                if not fname.lower().endswith(".md"):
                    continue
                stats.scanned_files += 1
                fpath = cur_dir / fname

                try:
                    rel_posix = unicodedata.normalize(
                        "NFC", fpath.relative_to(v_root).as_posix()
                    )
                except ValueError:
                    record_exclusion("outside_vault")
                    continue

                if fpath.is_symlink():
                    record_exclusion("symlink")
                    continue

                try:
                    st = fpath.stat()
                except OSError:
                    record_exclusion("stat_error")
                    continue

                mtime_ns = int(st.st_mtime_ns)
                prev = existing_map.get(rel_posix)

                # The gate runs on every note every run: mtime can be preserved and rules can change.
                decision: GateDecision = evaluate_note(v_root, fpath)
                if not decision.allowed or not decision.rel_path:
                    record_exclusion(decision.reason)
                    continue

                rel_key = decision.rel_path
                try:
                    raw_bytes = fpath.read_bytes()
                except OSError:
                    record_exclusion("read_error")
                    continue
                seen_paths.add(rel_key)
                sha256 = hashlib.sha256(raw_bytes).hexdigest()

                if (
                    prev is not None
                    and prev[2] == sha256
                    and not model_changed
                    and (active_embedder is None or prev[3] == 0)
                ):
                    conn.execute(
                        "UPDATE docs SET mtime_ns = ? WHERE doc_id = ?",
                        (mtime_ns, prev[0]),
                    )
                    stats.unchanged_docs += 1
                    continue

                if prev is not None and prev[2] == sha256 and active_embedder is not None:
                    doc_id = prev[0]
                    conn.execute(
                        "UPDATE docs SET mtime_ns = ? WHERE doc_id = ?",
                        (mtime_ns, doc_id),
                    )
                    title_row = conn.execute(
                        "SELECT title FROM docs WHERE doc_id = ?", (doc_id,)
                    ).fetchone()
                    doc_title = str(title_row[0]) if title_row else Path(rel_key).stem
                    chunk_rows = conn.execute(
                        "SELECT chunk_id, heading, content, embedding FROM chunks WHERE doc_id = ? ORDER BY chunk_index",
                        (doc_id,),
                    ).fetchall()
                    for cid, heading, content, emb in chunk_rows:
                        if model_changed or emb is None:
                            prefix = " — ".join(p for p in (doc_title, heading) if p and p != doc_title)
                            embed_txt = f"{doc_title} — {prefix}\n{content}" if prefix else f"{doc_title}\n{content}"
                            pending_embed_chunks.append((int(cid), embed_txt))
                    stats.updated_docs += 1
                    continue

                if prev is not None:
                    _delete_doc(conn, prev[0])
                    stats.updated_docs += 1
                else:
                    stats.indexed_docs += 1

                title = extract_title(rel_key, decision.metadata, decision.body)
                project = _derive_project(rel_key, decision.metadata)
                note_id = decision.metadata.get("id")
                note_id_str = str(note_id).strip() if note_id is not None else None
                chunks = chunk_markdown(decision.body, title=title)

                cur = conn.execute(
                    """
                    INSERT INTO docs(
                        rel_path, note_id, title, project, mtime_ns, sha256,
                        frontmatter_json, supersedes_json, older_refs_json,
                        base_stale_hint, chunk_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rel_key,
                        note_id_str,
                        title,
                        project,
                        mtime_ns,
                        sha256,
                        json.dumps(decision.metadata, ensure_ascii=False, default=str),
                        json.dumps(decision.supersedes_refs, ensure_ascii=False),
                        json.dumps(decision.older_refs, ensure_ascii=False),
                        1 if decision.stale_hint else 0,
                        len(chunks),
                    ),
                )
                doc_id = int(cur.lastrowid)

                for ch in chunks:
                    ccur = conn.execute(
                        """
                        INSERT INTO chunks(doc_id, chunk_index, heading, content, char_count, embedding)
                        VALUES (?, ?, ?, ?, ?, NULL)
                        """,
                        (doc_id, ch.chunk_index, ch.heading, ch.content, ch.char_count),
                    )
                    chunk_id = int(ccur.lastrowid)
                    fts_norm = normalize_for_fts(
                        f"{rel_key} {title} {ch.heading} {ch.content}"
                    )
                    conn.execute(
                        """
                        INSERT INTO chunks_fts(rowid, rel_path, title, heading, content, search_norm)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (chunk_id, rel_key, title, ch.heading, ch.content, fts_norm),
                    )
                    if active_embedder is not None:
                        pending_embed_chunks.append(
                            (chunk_id, ch.format_for_embedding(title=title, rel_path=rel_key))
                        )

        for old_rel, (old_doc_id, *_rest) in existing_map.items():
            if old_rel not in seen_paths:
                _delete_doc(conn, old_doc_id)
                stats.deleted_docs += 1

        if active_embedder is not None and pending_embed_chunks:
            for i in range(0, len(pending_embed_chunks), batch_size):
                batch = pending_embed_chunks[i : i + batch_size]
                texts = [item[1] for item in batch]
                blobs = active_embedder.embed_passages(texts)
                conn.executemany(
                    "UPDATE chunks SET embedding = ? WHERE chunk_id = ?",
                    [(blob, cid) for (cid, _txt), blob in zip(batch, blobs)],
                )

        stats.superseded_docs = _recompute_supersedes_and_staleness(conn)

        _set_meta(conn, "schema_version", SCHEMA_VERSION)
        _set_meta(conn, "vault_root", str(v_root))
        _set_meta(conn, "last_indexed_at", datetime.now(timezone.utc).isoformat())
        if active_embedder is not None:
            _set_meta(conn, "embedding_model", active_embedder.model_name)

        totals = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(chunk_count), 0) FROM docs"
        ).fetchone()
        emb_count = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL"
        ).fetchone()
        stats.total_docs = int(totals[0] or 0)
        stats.total_chunks = int(totals[1] or 0)
        stats.embedded_chunks = int(emb_count[0] or 0)

        conn.commit()
    finally:
        conn.close()

    stats.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return stats
