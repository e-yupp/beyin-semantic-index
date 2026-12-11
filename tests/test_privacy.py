"""Tests for strict privacy, path, symlink, frontmatter, and supersedes gates."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

from beyin_semantic.indexer import index_vault
from beyin_semantic.privacy import check_frontmatter_policy, parse_frontmatter
from beyin_semantic.search import search_index


class PrivacyGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.vault = self.root / "vault"
        self.vault.mkdir()
        self.db_path = self.root / "external" / "index.sqlite3"
        self.exclude_file = self.root / "exclude"
        self.exclude_file.write_text(
            "# private test paths\nprojects/saglik\nprojects/finans\n\nnotes/hesaplar.md\n",
            encoding="utf-8",
        )
        patcher = mock.patch.dict(os.environ, {"BEYIN_SEM_EXCLUDE_FILE": str(self.exclude_file)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, content: str) -> Path:
        p = self.vault / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    def test_hard_excluded_paths_and_segments_never_indexed(self) -> None:
        blocked = [
            "projects/saglik/kayit-42.md",
            "projects/finans/hisseler.md",
            "notes/hesaplar.md",
            "receipts/2026-12.md",
            "daily/2026-12-11.md",
            "Arşiv/eski-not.md",
            "arsiv/baska-not.md",
            unicodedata.normalize("NFD", "Arşiv/nfd-not.md"),
            "projects/tatil/Arşiv/eski-teklif.md",
            ".git/hooks/info.md",
            ".obsidian/workspace.md",
            ".claude/settings.md",
            ".agents/skill.md",
            ".codex/config.md",
            ".kiro/spec.md",
            ".omp/omp.md",
            ".opencode/oc.md",
            ".pi/pi.md",
            ".beyin-v3/cache.md",
            ".beyin-note-write/log.md",
            "projects/tatil/before/taslak.md",
            "projects/saglik/fulltext/paper.md",
            "research/fulltext-reruns/x.md",
            "study/03-tam-metin/y.md",
            "study/abstract-level/z.md",
        ]
        for rel in blocked:
            self._write(rel, f"# Gizli\nUniqueMarkerToken {rel}\n")

        self._write(
            "knowledge/concepts/public-note.md",
            "# Kamusal Kavram\nPublicSafeToken bu not indekslenmeli.\n",
        )

        stats = index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(stats.total_docs, 1)

        conn = sqlite3.connect(str(self.db_path))
        try:
            paths = [r[0] for r in conn.execute("SELECT rel_path FROM docs").fetchall()]
            self.assertEqual(paths, ["knowledge/concepts/public-note.md"])
            fts_hits = conn.execute(
                "SELECT content FROM chunks_fts WHERE chunks_fts MATCH '\"UniqueMarkerToken\"'"
            ).fetchall()
            self.assertEqual(fts_hits, [])
        finally:
            conn.close()

    def test_exclude_file_is_read_at_index_time_and_missing_file_means_none(self) -> None:
        self._write("projects/saglik/not.md", "# Not\nExcludeFileToken\n")
        self._write("knowledge/ok.md", "# Ok\nOkToken\n")

        self.assertEqual(index_vault(self.vault, self.db_path, fts_only=True).total_docs, 1)

        with mock.patch.dict(os.environ, {"BEYIN_SEM_EXCLUDE_FILE": str(self.root / "yok")}):
            stats = index_vault(self.vault, self.db_path, fts_only=True, rebuild=True)
        self.assertEqual(stats.total_docs, 2)

    def test_symlinks_rejected(self) -> None:
        outside_file = self.root / "outside-secret.md"
        outside_file.write_text("# Secret\nSymlinkLeakToken\n", encoding="utf-8")

        outside_dir = self.root / "outside_dir"
        outside_dir.mkdir()
        (outside_dir / "nested.md").write_text("# Nested\nSymlinkDirLeakToken\n", encoding="utf-8")

        self._write("knowledge/allowed.md", "# Allowed\nAllowedNoteBody\n")

        file_link = self.vault / "knowledge" / "link.md"
        dir_link = self.vault / "knowledge" / "linked_dir"
        try:
            os.symlink(outside_file, file_link)
            os.symlink(outside_dir, dir_link)
        except OSError:
            self.skipTest("Symlinks not permitted in current environment")

        stats = index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(stats.total_docs, 1)
        resp = search_index("SymlinkLeakToken", self.db_path, fts_only=True, min_score=0.0)
        self.assertEqual(resp.results, [])

    def test_frontmatter_yaml_and_json_privacy_and_status_gates(self) -> None:
        self._write(
            "notes/priv1.md",
            "---\nvisibility: private\ntitle: Priv\n---\nSecretPrivToken\n",
        )
        self._write(
            "notes/priv2.md",
            "---\nremote_allowed: false\n---\nSecretRemoteToken\n",
        )
        self._write(
            "notes/untrusted.md",
            "---\ntrust: untrusted\n---\nUntrustedToken\n",
        )
        self._write(
            "notes/rejected.md",
            "---\nvalidity: rejected\n---\nRejectedValidityToken\n",
        )
        for st in ("superseded", "retired", "archived", "deprecated", "obsolete", "rejected"):
            self._write(
                f"notes/st-{st}.md",
                f"---\nstatus: {st}\n---\nStatusExcludedToken\n",
            )
        self._write(
            "notes/durum-arsiv.md",
            "---\ndurum: archived\n---\nDurumExcludedToken\n",
        )
        self._write(
            "notes/json-priv.md",
            '{"visibility": "private", "remote_allowed": false}\n\n# JSON Secret\nJsonSecretToken\n',
        )
        self._write(
            "notes/json-fenced.md",
            '---json\n{"validity": "rejected"}\n---\nJsonFencedToken\n',
        )
        self._write(
            "notes/valid.md",
            "---\nvisibility: internal\nremote_allowed: true\nstatus: active\n---\nValidPublicToken\n",
        )

        stats = index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(stats.total_docs, 1)

        conn = sqlite3.connect(str(self.db_path))
        try:
            paths = [r[0] for r in conn.execute("SELECT rel_path FROM docs").fetchall()]
            self.assertEqual(paths, ["notes/valid.md"])
        finally:
            conn.close()

    def test_reindexing_purges_newly_privatized_note(self) -> None:
        note = self._write("notes/evolving.md", "# Evolving\nEvolvingSecretToken\n")
        stats1 = index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(stats1.total_docs, 1)

        note.write_text("---\nvisibility: private\n---\nEvolvingSecretToken\n", encoding="utf-8")
        st = note.stat()
        os.utime(note, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

        stats2 = index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(stats2.total_docs, 0)
        self.assertEqual(stats2.deleted_docs, 1)

    def test_supersedes_filters_older_target_note(self) -> None:
        self._write(
            "projects/tatil/Otel-Eski.md",
            "---\nid: otel-eski\n---\n# Eski Otel\nIzmir tatili icin eski alternatif liste.\n",
        )
        self._write(
            "projects/tatil/Otel-Guncel.md",
            "---\nsupersedes:\n  - '[[projects/tatil/Otel-Eski]]'\n---\n# Guncel Otel\nIzmir tatili icin Villa Marina guncel karari.\n",
        )

        stats = index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(stats.total_docs, 2)
        self.assertEqual(stats.superseded_docs, 1)

        resp = search_index("Izmir tatili guncel liste", self.db_path, fts_only=True, min_score=0.0)
        got = [h.rel_path for h in resp.results]
        self.assertIn("projects/tatil/Otel-Guncel.md", got)
        self.assertNotIn("projects/tatil/Otel-Eski.md", got)

    def test_refuses_db_inside_vault(self) -> None:
        inside_db = self.vault / "index.sqlite3"
        with self.assertRaises(ValueError):
            index_vault(self.vault, inside_db, fts_only=True)

    def test_parse_frontmatter_variants(self) -> None:
        meta, body = parse_frontmatter('{"remote_allowed": false}\n\nHello')
        self.assertEqual(body, "Hello")
        ok, reason = check_frontmatter_policy(meta)
        self.assertFalse(ok)
        self.assertEqual(reason, "remote_allowed:false")

    def _paths(self) -> list[str]:
        conn = sqlite3.connect(str(self.db_path))
        try:
            return [r[0] for r in conn.execute("SELECT rel_path FROM docs ORDER BY rel_path")]
        finally:
            conn.close()

    def test_privatized_note_leaves_index_even_with_preserved_mtime(self) -> None:
        note = self._write("projects/tatil/plan.md", "# Plan\nPreservedMtimeToken\n")
        index_vault(self.vault, self.db_path, fts_only=True)
        st = note.stat()
        note.write_text("---\nvisibility: private\n---\nPreservedMtimeToken\n", encoding="utf-8")
        os.utime(note, ns=(st.st_atime_ns, st.st_mtime_ns))

        index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(self._paths(), [])

    def test_exclude_file_entry_added_after_index_removes_unchanged_note(self) -> None:
        self._write("projects/tatil/otel.md", "# Otel\nLateExcludeToken\n")
        index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(self._paths(), ["projects/tatil/otel.md"])

        with self.exclude_file.open("a", encoding="utf-8") as fh:
            fh.write("projects/tatil/otel.md\n")
        index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(self._paths(), [])

    def test_unparseable_frontmatter_fails_closed(self) -> None:
        self._write("notes/bad-json.md", '---json\n{"visibility": "private",}\n---\nBadJsonToken\n')
        self._write("notes/unclosed.md", "---\nvisibility: private\nUnclosedToken\n")
        self._write("notes/bad-yaml.md", "---\nvisibility: private\n  bad: [unclosed\n---\nBadYamlToken\n")
        self._write("notes/list-vis.md", "---\nvisibility: [private]\n---\nListVisToken\n")
        self._write("notes/empty-fm.md", "---\n---\nEmptyFrontmatterToken\n")

        stats = index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(self._paths(), ["notes/empty-fm.md"])
        self.assertEqual(stats.excluded_reasons.get("frontmatter_unparseable"), 3)
        self.assertEqual(stats.excluded_reasons.get("visibility:private"), 1)

    def test_fallback_parser_treats_off_and_zero_as_false(self) -> None:
        with mock.patch("beyin_semantic.privacy.yaml", None):
            for raw in ("off", "0", "Off"):
                meta, _ = parse_frontmatter(f"---\nremote_allowed: {raw}\n---\nx\n")
                self.assertEqual(check_frontmatter_policy(meta), (False, "remote_allowed:false"), raw)

    def test_ambiguous_stem_supersedes_hides_nothing(self) -> None:
        self._write("notes/yeni.md", '---\nsupersedes: "[[Threads]]"\n---\nYeniToken\n')
        self._write("projects/tatil/Threads.md", "# Threads\nTatilThreadsToken\n")
        self._write("projects/is/Threads.md", "# Threads\nIsThreadsToken\n")

        stats = index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(stats.superseded_docs, 0)

    def test_file_vanishing_between_scan_and_read_is_skipped(self) -> None:
        self._write("notes/kalici.md", "# Kalici\nKaliciToken\n")
        with mock.patch.object(Path, "read_bytes", side_effect=FileNotFoundError):
            stats = index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(stats.total_docs, 0)
        self.assertEqual(stats.excluded_reasons.get("read_error"), 1)

    def test_new_db_and_its_new_parent_are_owner_only(self) -> None:
        index_vault(self.vault, self.db_path, fts_only=True)
        self.assertEqual(self.db_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.db_path.parent.stat().st_mode & 0o777, 0o700)


if __name__ == "__main__":
    unittest.main()
