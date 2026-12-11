"""Hard privacy and staleness gates for Obsidian Beyin vaults."""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - fallback active in minimal Python envs
    yaml = None

# Built-in defaults are empty; user prefixes come from the exclude file (see _user_prefixes).
EXCLUDED_REL_PREFIXES: tuple[str, ...] = ()

EXCLUDED_SEGMENTS: frozenset[str] = frozenset(
    {
        "receipts",
        "daily",
        "arsiv",
        "arşiv",
        ".git",
        ".obsidian",
        ".claude",
        ".agents",
        ".codex",
        ".kiro",
        ".omp",
        ".opencode",
        ".pi",
        "before",
        "fulltext",
        "fulltext-reruns",
        "03-tam-metin",
        "abstract-level",
    }
)

EXCLUDED_STATUS_VALUES: frozenset[str] = frozenset(
    {
        "superseded",
        "retired",
        "archived",
        "deprecated",
        "obsolete",
        "rejected",
    }
)

_TURKISH_FOLD_MAP = str.maketrans(
    {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
    }
)

_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")
_SELF_STALE_RE = re.compile(
    r"(?:güncel\s+son\s+liste|taşındı\s*→|yerini\s+alır|yerine\s+geçti|"
    r"aşağısı\s+araştırma\s+geçmişi|aşağıdaki\s+listeler\s+eski)",
    re.IGNORECASE,
)
_OLD_POINTER_RE = re.compile(
    r"eski\s+(?:geniş\s+liste|özet|liste|sürüm|not)\s*:\s*\[\[([^\]|]+)(?:\|[^\]]+)?\]\]",
    re.IGNORECASE,
)


def _user_prefixes() -> tuple[str, ...]:
    """Read extra excluded prefixes at call time; a missing file means none, an unreadable one raises."""
    path = Path(
        os.environ.get("BEYIN_SEM_EXCLUDE_FILE")
        or "~/.config/beyin-semantic-index/exclude"
    ).expanduser()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ()
    lines = (ln.strip() for ln in text.splitlines())
    return tuple(ln.strip("/") for ln in lines if ln and not ln.startswith("#"))


def _norm_segment(segment: str) -> str:
    """Normalize a path segment cleanly across macOS NFD/NFC and Turkish case."""
    nfc = unicodedata.normalize("NFC", segment).strip()
    lowered = nfc.lower().replace("\u0307", "")
    return lowered


def _ascii_fold(value: str) -> str:
    return _norm_segment(value).translate(_TURKISH_FOLD_MAP)


def is_excluded_rel_path(rel_posix: str) -> tuple[bool, str | None]:
    """Check whether a vault-relative POSIX path violates hard directory/file exclusions."""
    norm_rel = unicodedata.normalize("NFC", rel_posix).strip("/")
    if not norm_rel:
        return False, None

    parts = [p for p in norm_rel.split("/") if p]
    folded_parts = [_ascii_fold(p) for p in parts]
    folded_rel = "/".join(folded_parts)

    for prefix in EXCLUDED_REL_PREFIXES + _user_prefixes():
        folded_prefix = _ascii_fold(prefix)
        if folded_rel == folded_prefix or folded_rel.startswith(folded_prefix + "/"):
            return True, f"excluded_prefix:{prefix}"

    for raw_seg, folded_seg in zip(parts, folded_parts):
        raw_lower = _norm_segment(raw_seg)
        if raw_lower.startswith(".beyin") or folded_seg.startswith(".beyin"):
            return True, f"excluded_segment:{raw_seg}"
        if raw_lower in EXCLUDED_SEGMENTS or folded_seg in EXCLUDED_SEGMENTS:
            return True, f"excluded_segment:{raw_seg}"

    return False, None


def is_safe_vault_path(vault_root: Path, candidate: Path) -> tuple[bool, str | None, str | None]:
    """Validate symlinks, containment inside vault_root, and hard path exclusions.

    Returns (allowed, reason_if_blocked, rel_posix_if_valid).
    """
    try:
        resolved_root = vault_root.resolve(strict=True)
    except OSError:
        return False, "invalid_vault_root", None

    if candidate.is_symlink():
        return False, "symlink", None

    # Walk ancestor chain inside vault to reject symlinked parent directories.
    cur = candidate.parent
    while True:
        if cur.is_symlink():
            return False, "symlink_ancestor", None
        try:
            if cur.resolve() == resolved_root:
                break
        except OSError:
            return False, "unresolvable_ancestor", None
        if cur.parent == cur:
            break
        cur = cur.parent

    try:
        resolved_candidate = candidate.resolve(strict=True)
    except OSError:
        return False, "unresolvable_path", None

    if not resolved_candidate.is_relative_to(resolved_root):
        return False, "outside_vault", None

    rel_posix = unicodedata.normalize(
        "NFC", resolved_candidate.relative_to(resolved_root).as_posix()
    )
    excluded, reason = is_excluded_rel_path(rel_posix)
    if excluded:
        return False, reason, rel_posix

    return True, None, rel_posix


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return val[1:-1]
    return val


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    low = s.lower()
    if low in {"true", "yes"}:
        return True
    if low in {"false", "no"}:
        return False
    if low in {"null", "none", "~"}:
        return None
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except ValueError:
            pass
    if re.fullmatch(r"-?\d+\.\d+", s):
        try:
            return float(s)
        except ValueError:
            pass
    return _strip_quotes(s)


def _fallback_yaml_parse(block: str) -> dict[str, Any]:
    """Minimal safe YAML frontmatter parser when PyYAML is not installed."""
    data: dict[str, Any] = {}
    current_list_key: str | None = None

    for raw_line in block.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue

        stripped = raw_line.strip()
        if stripped.startswith("- ") and current_list_key is not None:
            item = _parse_scalar(stripped[2:])
            existing = data.get(current_list_key)
            if isinstance(existing, list):
                existing.append(item)
            continue

        if ":" not in raw_line or raw_line[0].isspace():
            current_list_key = None
            continue

        key, rest = raw_line.split(":", 1)
        key = _strip_quotes(key).strip()
        if not key:
            continue
        rest_stripped = rest.strip()
        if not rest_stripped:
            data[key] = []
            current_list_key = key
        else:
            # Strip inline comments outside quotes
            if not (rest_stripped.startswith('"') or rest_stripped.startswith("'")):
                rest_stripped = re.sub(r"\s+#.*$", "", rest_stripped).strip()
            data[key] = _parse_scalar(rest_stripped)
            current_list_key = None

    return data


def parse_frontmatter(text: str) -> tuple[dict[str, Any] | None, str]:
    """Extract YAML or JSON frontmatter and return (metadata_dict, body_text).

    metadata is None when the text opens a frontmatter block that cannot be parsed into a dict;
    callers must then treat the note as excluded (fail closed).
    """
    cleaned = text.lstrip("\ufeff")

    # Case 1: ---json ... --- or YAML --- ... ---
    is_json = cleaned.startswith("---json\n") or cleaned.startswith("---json\r\n")
    if is_json or cleaned.startswith("---\n") or cleaned.startswith("---\r\n"):
        rest = cleaned[cleaned.find("\n") + 1 :]
        end_match = re.search(r"^(?:---|\.\.\.)\s*$", rest, flags=re.MULTILINE)
        if not end_match:
            return None, cleaned
        raw = rest[: end_match.start()]
        body = rest[end_match.end() :].lstrip("\r\n")
        if is_json:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                return None, cleaned
            return (parsed, body) if isinstance(parsed, dict) else (None, cleaned)
        if yaml is None:
            return _fallback_yaml_parse(raw), body
        try:
            parsed = yaml.safe_load(raw)
        except yaml.YAMLError:
            return None, cleaned
        if parsed is None:  # empty block
            return {}, body
        return (parsed, body) if isinstance(parsed, dict) else (None, cleaned)

    # Case 2: Leading JSON object frontmatter ({ ... }\n...); a body that merely starts with "{" stays a body.
    stripped = cleaned.lstrip()
    if stripped.startswith("{"):
        decoder = json.JSONDecoder()
        try:
            parsed, end_idx = decoder.raw_decode(stripped)
            if isinstance(parsed, dict):
                body = stripped[end_idx:].lstrip("\r\n")
                return parsed, body
        except json.JSONDecodeError:
            pass

    return {}, cleaned


def _norm_meta_str(val: Any) -> str:
    if val is None:
        return ""
    return _norm_segment(str(val))


def _norm_values(val: Any) -> list[str]:
    """Normalized policy values; a list value is checked by membership."""
    items = val if isinstance(val, (list, tuple, set)) else [val]
    return [_norm_meta_str(v) for v in items]


def _is_explicit_false(val: Any) -> bool:
    if isinstance(val, bool):
        return val is False
    if val is None:
        return False
    return _norm_meta_str(val) in {"false", "no", "off", "0", "hayır", "hayir"}


def check_frontmatter_policy(meta: dict[str, Any] | None) -> tuple[bool, str | None]:
    """Apply strict privacy, trust, validity, and retirement checks on frontmatter."""
    if meta is None:
        return False, "frontmatter_unparseable"
    if not meta:
        return True, None

    norm_meta = {_norm_meta_str(k): v for k, v in meta.items()}

    if "private" in _norm_values(norm_meta.get("visibility")):
        return False, "visibility:private"

    remote = norm_meta.get("remote_allowed")
    if any(_is_explicit_false(v) for v in (remote if isinstance(remote, (list, tuple, set)) else [remote])):
        return False, "remote_allowed:false"

    if "untrusted" in _norm_values(norm_meta.get("trust")):
        return False, "trust:untrusted"

    if "rejected" in _norm_values(norm_meta.get("validity")):
        return False, "validity:rejected"

    for key in ("status", "durum"):
        for val in _norm_values(norm_meta.get(key)):
            if val in EXCLUDED_STATUS_VALUES:
                return False, f"{key}:{val}"

    return True, None


def _clean_ref_token(raw: str) -> str:
    s = str(raw).strip()
    m = _WIKILINK_RE.search(s)
    if m:
        s = m.group(1).strip()
    s = unicodedata.normalize("NFC", s).strip("/")
    return s


def extract_supersedes_refs(meta: dict[str, Any]) -> list[str]:
    """Return normalized target references from frontmatter `supersedes`."""
    if not meta:
        return []
    norm_meta = {_norm_meta_str(k): v for k, v in meta.items()}
    raw = norm_meta.get("supersedes")
    if not raw:
        return []
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, list):
        items = [str(x) for x in raw if x]
    else:
        return []
    refs = []
    for item in items:
        cleaned = _clean_ref_token(item)
        if cleaned:
            refs.append(cleaned)
    return refs


def detect_staleness_signals(body: str) -> tuple[bool, list[str]]:
    """Inspect only the top header region of a note for explicit supersession markers.

    Returns (self_is_stale_hint, list_of_older_note_refs_pointed_to).
    """
    top_lines = [line.strip() for line in body.splitlines()[:15] if line.strip()]
    top_block = "\n".join(top_lines[:10])
    self_stale = bool(_SELF_STALE_RE.search(top_block))
    old_refs: list[str] = []
    for line in top_lines[:10]:
        for m in _OLD_POINTER_RE.finditer(line):
            ref = _clean_ref_token(m.group(1))
            if ref:
                old_refs.append(ref)
    return self_stale, old_refs


@dataclass
class GateDecision:
    allowed: bool
    rel_path: str | None = None
    reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    body: str = ""
    supersedes_refs: list[str] = field(default_factory=list)
    stale_hint: bool = False
    older_refs: list[str] = field(default_factory=list)


def evaluate_note(vault_root: Path, note_path: Path) -> GateDecision:
    """Run full path, symlink, and frontmatter privacy gates on a candidate note."""
    safe, reason, rel_posix = is_safe_vault_path(vault_root, note_path)
    if not safe:
        return GateDecision(allowed=False, rel_path=rel_posix, reason=reason)

    try:
        text = note_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            text = note_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return GateDecision(allowed=False, rel_path=rel_posix, reason="read_error")
    except OSError:
        return GateDecision(allowed=False, rel_path=rel_posix, reason="read_error")

    meta, body = parse_frontmatter(text)
    fm_ok, fm_reason = check_frontmatter_policy(meta)
    if not fm_ok:
        return GateDecision(
            allowed=False,
            rel_path=rel_posix,
            reason=fm_reason,
            metadata=meta or {},
        )

    supersedes_refs = extract_supersedes_refs(meta)
    stale_hint, older_refs = detect_staleness_signals(body)
    return GateDecision(
        allowed=True,
        rel_path=rel_posix,
        reason=None,
        metadata=meta,
        body=body,
        supersedes_refs=supersedes_refs,
        stale_hint=stale_hint,
        older_refs=older_refs,
    )
