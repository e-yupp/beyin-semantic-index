"""End-to-end tests for CLI commands, selftest evaluator, and MCP tool handlers."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from beyin_semantic.cli import main as cli_main
from beyin_semantic.mcp_server import index_status_tool, semantic_search_tool


class CliEvalMcpTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.vault = self.root / "vault"
        self.vault.mkdir()
        self.db_path = self.root / "idx.sqlite3"
        self.questions_path = self.root / "selftest.json"

        exclude_file = self.root / "exclude"
        exclude_file.write_text("projects/saglik\n", encoding="utf-8")
        patcher = mock.patch.dict(os.environ, {"BEYIN_SEM_EXCLUDE_FILE": str(exclude_file)})
        patcher.start()
        self.addCleanup(patcher.stop)

        (self.vault / "projects" / "tatil").mkdir(parents=True)
        (self.vault / "projects" / "saglik").mkdir(parents=True)

        (self.vault / "projects" / "tatil" / "Otel-Arastirmasi.md").write_text(
            "---\nid: otel-old\n---\n# Eski Otel\nIzmir tatili otel listesi.\n",
            encoding="utf-8",
        )
        (self.vault / "projects" / "tatil" / "Otel-Sahil.md").write_text(
            "---\nsupersedes: ['[[projects/tatil/Otel-Arastirmasi]]']\n---\n"
            "# Sahil Otelleri\nIzmir tatili için Villa Marina Resort seçildi.\n",
            encoding="utf-8",
        )
        (self.vault / "projects" / "saglik" / "secret.md").write_text(
            "# Saglik Kaydi\nPostgresql replication ve saglik gizli icerik.\n",
            encoding="utf-8",
        )

        self.questions_path.write_text(
            json.dumps(
                {
                    "questions": [
                        {
                            "query": "Izmir tatili sahil oteli Villa Marina",
                            "source": "projects/tatil/Otel-Sahil.md",
                            "category": "temporal",
                            "sentence": "Villa Marina Resort",
                            "stale_sources": ["projects/tatil/Otel-Arastirmasi.md"],
                        }
                    ],
                    "controls": [
                        "Kubernetes Ingress NGINX mTLS certificate rotation checklist"
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_cli(self, *argv: str) -> str:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(list(argv))
        self.assertEqual(rc, 0)
        return buf.getvalue()

    def test_cli_index_search_status_eval_and_mcp_tools(self) -> None:
        idx_out = json.loads(
            self._run_cli("index", "--vault", str(self.vault), "--db", str(self.db_path), "--fts-only", "--json")
        )
        self.assertEqual(idx_out["total_docs"], 2)
        self.assertEqual(idx_out["superseded_docs"], 1)

        srch_out = json.loads(
            self._run_cli("search", "Villa Marina", "--db", str(self.db_path), "--fts-only", "--json", "--limit", "5")
        )
        self.assertFalse(srch_out["abstained"])
        self.assertEqual(srch_out["results"][0]["rel_path"], "projects/tatil/Otel-Sahil.md")

        stat_out = json.loads(
            self._run_cli("status", "--db", str(self.db_path), "--json")
        )
        self.assertTrue(stat_out["exists"])
        self.assertEqual(stat_out["total_docs"], 2)

        eval_out = json.loads(
            self._run_cli(
                "eval",
                "--questions",
                str(self.questions_path),
                "--db",
                str(self.db_path),
                "--fts-only",
                "--json",
            )
        )
        ov = eval_out["overall"]
        self.assertEqual(ov["recall_at_5"], 1.0)
        self.assertEqual(ov["source_recall_at_5"], 1.0)
        self.assertEqual(ov["stale_outranked_rate"], 0.0)
        self.assertEqual(ov["controls_abstention_fail_rate"], 0.0)

        mcp_srch = semantic_search_tool("Villa Marina", limit=3, project="tatil", db_path=str(self.db_path), fts_only=True)
        self.assertEqual(mcp_srch["count"], 1)
        self.assertEqual(mcp_srch["results"][0]["rel_path"], "projects/tatil/Otel-Sahil.md")

        mcp_stat = index_status_tool(db_path=str(self.db_path))
        self.assertEqual(mcp_stat["total_docs"], 2)

        missing_srch = semantic_search_tool("anything", db_path=str(self.root / "missing.sqlite3"))
        self.assertTrue(missing_srch["abstained"])
        self.assertEqual(missing_srch["mode"], "uninitialized")


if __name__ == "__main__":
    unittest.main()
