"""Tests for chunking, incremental indexing, FTS5 Turkish normalization, RRF, and abstention."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Sequence
from unittest import mock

from beyin_semantic.chunker import chunk_markdown
from beyin_semantic.embedder import load_embedder, pack_f32
from beyin_semantic.indexer import index_vault
from beyin_semantic.search import get_index_status, search_index


class FakeTopicEmbedder:
    """Deterministic 4-dim topic embedder for offline hybrid + RRF + abstention tests."""

    model_name = "mock/topic-4d"

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        t0 = 1.0 if any(w in low for w in ("süpürge", "supurge", "tüy", "kedi", "bosch", "kablosuz", "evcil")) else 0.05
        t1 = 1.0 if any(w in low for w in ("e-imza", "dijital imza", "sertifika", "java", "temurin", "akisp11")) else 0.05
        t2 = 1.0 if any(w in low for w in ("tatil", "rota", "santorini", "çeşme", "cesme")) else 0.05
        t3 = 0.2 if (t0 < 0.5 and t1 < 0.5 and t2 < 0.5) else 0.0
        return [t0, t1, t2, t3]

    def embed_passages(self, texts: Sequence[str]) -> list[bytes]:
        return [pack_f32(self._vec(t)) for t in texts]

    def embed_query(self, query: str) -> bytes:
        low = query.lower()
        if any(w in low for w in ("kubernetes", "tokio", "sourdough", "corolla", "terraform")):
            return pack_f32([0.0, 0.0, 0.0, 1.0])
        return pack_f32(self._vec(query))


class HybridSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.vault = self.root / "vault"
        self.vault.mkdir()
        self.db_path = self.root / "index.sqlite3"
        self.embedder = FakeTopicEmbedder()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, content: str) -> Path:
        p = self.vault / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    def test_heading_chunking_respects_size_and_overlap(self) -> None:
        long_para = " ".join(f"kelime{i}" for i in range(450))
        md = f"# Ana Baslik\n\n## Alt Bolum\n\n{long_para}\n\n### Detay\nKisa detay metni."
        chunks = chunk_markdown(md, title="Ana Baslik", max_chars=900, overlap_chars=150)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(c.char_count <= 950 for c in chunks))
        self.assertEqual(chunks[-1].heading, "Ana Baslik > Alt Bolum > Detay")

    def test_incremental_index_skips_unchanged_and_updates_modified(self) -> None:
        p1 = self._write("notes/a.md", "# Note A\nIlk icerik.\n")
        self._write("notes/b.md", "# Note B\nIkinci icerik.\n")

        s1 = index_vault(self.vault, self.db_path, embedder=self.embedder)
        self.assertEqual(s1.indexed_docs, 2)
        self.assertEqual(s1.total_docs, 2)

        s2 = index_vault(self.vault, self.db_path, embedder=self.embedder)
        self.assertEqual(s2.unchanged_docs, 2)
        self.assertEqual(s2.indexed_docs, 0)
        self.assertEqual(s2.updated_docs, 0)

        p1.write_text("# Note A\nGuncellenmis icerik.\n", encoding="utf-8")
        st = p1.stat()
        os.utime(p1, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000))
        s3 = index_vault(self.vault, self.db_path, embedder=self.embedder)
        self.assertEqual(s3.updated_docs, 1)
        self.assertEqual(s3.unchanged_docs, 1)

    def test_empty_or_punctuation_query_abstains_without_vector_search(self) -> None:
        self._write("projects/tatil/Rota.md", "# Tatil\nSantorini adası seçildi.\n")
        index_vault(self.vault, self.db_path, embedder=self.embedder)
        for q in ("", "   ", "?!-*:", '"'):
            resp = search_index(q, self.db_path, embedder=self.embedder, min_cosine=0.1)
            self.assertTrue(resp.abstained, repr(q))
            self.assertEqual(resp.results, [])

    def test_local_files_only_is_never_dropped(self) -> None:
        import fastembed

        calls: list[dict] = []

        class OldTextEmbedding:
            def __init__(self, **kwargs: object) -> None:
                calls.append(kwargs)
                if "local_files_only" in kwargs:
                    raise TypeError("unexpected keyword argument 'local_files_only'")

        with mock.patch.object(fastembed, "TextEmbedding", OldTextEmbedding):
            emb, err = load_embedder(
                model_name="mock/model", local_files_only=True, cache_dir=str(self.root / "cache")
            )
        self.assertIsNone(emb)
        self.assertIn("TypeError", err or "")
        self.assertTrue(all("local_files_only" in c for c in calls))

    def test_fts5_turkish_diacritic_and_dotless_i_matching(self) -> None:
        self._write(
            "projects/tatil/Rota.md",
            "# Tatil Rotası\nDeniz-kum tarzı daha iyi olduğu için Çeşme rotası seçildi.\n",
        )
        index_vault(self.vault, self.db_path, fts_only=True)
        resp = search_index("tatil cesme rotasi", self.db_path, fts_only=True)
        self.assertFalse(resp.abstained)
        self.assertEqual(resp.results[0].rel_path, "projects/tatil/Rota.md")

    def test_hybrid_rrf_retrieves_paraphrase_and_abstains_on_controls(self) -> None:
        self._write(
            "projects/ev/Ev-Dikey-Supurge.md",
            "# Dikey Süpürge\nBosch Unlimited 10 (BBS1041RBA) modeli kedi tüyü ve kum performansı ile seçildi.\n",
        )
        self._write(
            "knowledge/concepts/edevlet-eimza-macos-java.md",
            "# e-Devlet e-İmza\nTemurin 8 JRE x64 ve libakisp11.dylib gerekir; arm64 Java ile kart okunamaz.\n",
        )
        self._write(
            "projects/tatil/Rota.md",
            "# Tatil\nSantorini adası seçildi.\n",
        )

        stats = index_vault(self.vault, self.db_path, embedder=self.embedder)
        self.assertEqual(stats.mode, "hybrid")
        self.assertGreater(stats.embedded_chunks, 0)

        resp = search_index(
            "evcil hayvan tüyleri için kablosuz cihaz hangisi",
            self.db_path,
            embedder=self.embedder,
            min_cosine=0.5,
        )
        self.assertFalse(resp.abstained)
        self.assertEqual(resp.mode, "hybrid")
        self.assertEqual(resp.results[0].rel_path, "projects/ev/Ev-Dikey-Supurge.md")
        self.assertIsNotNone(resp.results[0].vec_rank)

        filtered = search_index(
            "evcil hayvan tüyleri",
            self.db_path,
            project="knowledge",
            embedder=self.embedder,
            min_cosine=0.5,
        )
        self.assertEqual(filtered.results, [])

        ctrl = search_index(
            "Kubernetes Ingress NGINX mTLS certificate rotation checklist",
            self.db_path,
            embedder=self.embedder,
            min_cosine=0.5,
        )
        self.assertTrue(ctrl.abstained)
        self.assertEqual(ctrl.results, [])

        status = get_index_status(self.db_path)
        self.assertEqual(status["mode"], "hybrid")
        self.assertEqual(status["total_docs"], 3)
        self.assertIn("tatil", status["projects"])


if __name__ == "__main__":
    unittest.main()
