# beyin-semantic-index

Salt-yerel, mahremiyet kapılı, Obsidian kasası **dışında** çalışan hibrit **SQLite FTS5 + çok dilli ONNX embedding** arama indeksi ve **stdio MCP** sunucusu.

> [avenoxbeyin](https://github.com/avenoxai/avenoxbeyin) için resmî olmayan bir topluluk eklentisidir (sidecar); çekirdeğin parçası değildir ve çekirdeğin bilerek kaçındığı bağımlılıkları (`fastembed`, `numpy`, `mcp`, `pyyaml`) ekler.

## Özellikler

- **Vault Dışı Salt-Okunur Mimari:** Kasa klasörüne asla kod, `.venv`, model veya veritabanı yazmaz (`--db` kasa içine verilirse hata fırlatır). Veritabanı varsayılan olarak `~/.local/share/beyin-semantic-index/index.sqlite3` altında tutulur.
- **Mahremiyet Kapısı (`privacy.py`):**
  - Yol bileşeni ve göreli önek bazlı kesin dışlama + symlink reddi + NFD/NFC ve Türkçe harf normalizasyonu:
    - Kullanıcıya özel yollar: dışlama dosyasından okunur (`BEYIN_SEM_EXCLUDE_FILE` ortam değişkeni, yoksa `~/.config/beyin-semantic-index/exclude`). Satır başına bir kasa-göreli yol; boş satırlar ve `#` ile başlayan satırlar yok sayılır. Dosya yoksa ek dışlama yoktur; okunamayan dosya hata verir. Dosya indeksleme anında okunur. Örnek:
      ```text
      projects/saglik
      projects/finans
      notes/hesaplar.md
      ```
    - `receipts/`, `daily/`, `Arşiv/`, `arsiv/`, `.git/`, `.obsidian/`, `.claude/`, `.agents/`, `.codex/`, `.kiro/`, `.omp/`, `.opencode/`, `.pi/`, `.beyin*`, `before/`, `fulltext/`, `fulltext-reruns/`, `03-tam-metin/`, `abstract-level/`
  - YAML ve JSON frontmatter ayrıştırma: `visibility: private`, `remote_allowed: false`, `trust: untrusted`, `validity: rejected`, `status`/`durum` ∈ `{superseded, retired, archived, deprecated, obsolete, rejected}` olan her not kesinlikle dışlanır.
  - Ayrıştırılamayan frontmatter (geçersiz JSON/YAML, kapanmayan `---`) notu dışlar.
  - `supersedes` bağlantısı hedeflerini otomatik emekli (`is_superseded = 1`) işaretler ve varsayılan aramadan filtreler; eski liste/özet başlık sinyallerine sahip notlara sıralama cezası uygular.
- **Hibrit Arama Motoru (`indexer.py`, `search.py`):**
  - SQLite FTS5 (`unicode61 remove_diacritics 2` + Türkçe `ı/i` simetrik normalizasyonu) + `fastembed` ONNX vektör kosinüs benzerliği + **Reciprocal Rank Fusion (RRF, k=60)**.
  - Başlık/bölüm (`#`, `##`, `###`) bazlı ~800–1000 karakter chunking (150 karakter overlap).
  - `sha256` tabanlı artımlı indeksleme: gizlilik kapısı her çalıştırmada her nota yeniden uygulanır, yalnız içeriği değişen notlar yeniden bölünür ve gömülür. Dışlama ve gizlilik işaretleri bir sonraki `beyin-sem index` çalıştırmasında etkili olur.
  - Alakasız sorgular için eşikler var (`--min-cosine`, `--min-score`, `--min-bm25`), ancak varsayılan MiniLM modeliyle güvenilir değiller: 232 notluk gerçek bir kasada 6 alakasız kontrol sorgusunun 6'sı yine sonuç döndürdü. Sonucun alakalı olup olmadığına çağıran karar vermelidir.
  - Model indirilmemişse veya `--fts-only` verilirse ağsız temiz FTS5 modu.

## Kurulum

```bash
cd /path/to/beyin-semantic-index
uv sync
```

> **Embedding Modeli Seçenekleri (`fastembed` ONNX):**
> - Varsayılan: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (yerleşik destekli, ~470 MB, CPU'da hızlı).
> - Alternatif yüksek doğruluklu yerleşik modeller: `intfloat/multilingual-e5-large` veya `BAAI/bge-m3` (`--model BAAI/bge-m3` veya `BEYIN_SEM_MODEL=intfloat/multilingual-e5-large`).
> - `intfloat/multilingual-e5-small` kodda `add_custom_model` ile kaydedilir, ama e5'in `query:`/`passage:` önekleri eklenmez ve test edilmedi.

## CLI Kullanımı

```bash
# 1. İndeks oluşturma / artımlı güncelleme (hibrit vektör + FTS5; macOS'ta hf-xet takılmasını önlemek için HF_HUB_DISABLE_XET=1 önerilir)
HF_HUB_DISABLE_XET=1 uv run beyin-sem index --vault "/path/to/vault"

# İndeksi farklı modelle yeniden kurma
uv run beyin-sem index --vault "/path/to/vault" --model intfloat/multilingual-e5-large --rebuild

# Ağsız / hızlı FTS5-only indeksleme
uv run beyin-sem index --vault "/path/to/vault" --fts-only

# 2. Arama
uv run beyin-sem search "kablosuz süpürge tercihi hangisi" --json --limit 5
uv run beyin-sem search "Santorini" --project tatil --json

# 3. Durum
uv run beyin-sem status --json

# 4. Benchmark / Eval (knowledge/v3/selftest.json)
uv run beyin-sem eval --questions "/path/to/vault/knowledge/v3/selftest.json"
uv run beyin-sem eval --questions "/path/to/vault/knowledge/v3/selftest.json" --json
```

## Sınırlar

- Ölçümler tek bir kasada yapıldı; başka kasalarda sonuçlar farklı olabilir.
- MCP sunucusu modeli her aramada yeniden yükler (~1 sn).
- İndeks kendiliğinden yenilenmez; notlar değişince `beyin-sem index` yeniden çalıştırılmalıdır.

## MCP Yapılandırması (stdio)

Sunucu salt okunur iki araç sunar:
- `semantic_search(query, limit=5, project=None)`
- `index_status()`

### Claude Code (`~/.claude.json`)

```json
{
  "mcpServers": {
    "beyin-semantic": {
      "command": "/path/to/beyin-semantic-index/.venv/bin/beyin-sem-mcp",
      "args": [],
      "env": {
        "BEYIN_SEM_DB": "~/.local/share/beyin-semantic-index/index.sqlite3"
      }
    }
  }
}
```

### Antigravity (`~/.gemini/antigravity/mcp_config.json`)

```json
{
  "mcpServers": {
    "beyin-semantic": {
      "command": "/path/to/beyin-semantic-index/.venv/bin/beyin-sem-mcp",
      "args": [],
      "env": {
        "BEYIN_SEM_DB": "~/.local/share/beyin-semantic-index/index.sqlite3"
      }
    }
  }
}
```

*(Alternatif olarak `command: "uv"`, `args: ["--directory", "/path/to/beyin-semantic-index", "run", "beyin-sem-mcp"]` şeklinde de çalıştırılabilir.)*

## Testler

```bash
# uv ortamında pytest ile:
uv run --extra dev pytest -v

# Harici bağımlılık olmadan unittest ile:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
