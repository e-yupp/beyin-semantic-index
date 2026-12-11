"""Heading-aware Markdown chunking (~800-1000 chars with overlap)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Chunk:
    chunk_index: int
    heading: str
    content: str
    char_count: int

    def format_for_embedding(self, title: str, rel_path: str) -> str:
        prefix_parts = [title]
        if self.heading and self.heading != title:
            prefix_parts.append(self.heading)
        prefix = " — ".join(p for p in prefix_parts if p)
        if prefix:
            return f"{prefix}\n{self.content}"
        return self.content


def extract_title(rel_path: str, meta: dict[str, Any], body: str) -> str:
    """Resolve the human-readable note title from frontmatter, first H1, or filename."""
    if meta:
        for key in ("title", "baslik", "başlık", "name"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    for line in body.splitlines():
        m = _HEADING_RE.match(line.strip())
        if m and len(m.group(1)) == 1 and m.group(2).strip():
            return m.group(2).strip()

    return Path(rel_path).stem


def _split_sections(body: str) -> list[tuple[str, str]]:
    """Split markdown body into (heading_breadcrumb, section_text) pairs."""
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    current_heading = ""
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            sections.append((current_heading, text))
        buf.clear()

    for line in body.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue

        if not in_fence:
            m = _HEADING_RE.match(line)
            if m:
                flush()
                level = len(m.group(1))
                title = m.group(2).strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                current_heading = " > ".join(item[1] for item in stack)
                buf.append(line)
                continue

        buf.append(line)

    flush()
    return sections


def _split_paragraphs_preserving_code(text: str) -> list[str]:
    """Split section text on blank lines outside fenced code blocks."""
    blocks: list[str] = []
    cur: list[str] = []
    in_fence = False

    for line in text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            cur.append(line)
            continue

        if not in_fence and not line.strip():
            if cur:
                blocks.append("\n".join(cur).strip())
                cur.clear()
            continue

        cur.append(line)

    if cur:
        blocks.append("\n".join(cur).strip())

    return [b for b in blocks if b]


def _slice_oversized_block(block: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split a single block larger than max_chars at line/word boundaries with overlap."""
    if len(block) <= max_chars:
        return [block]

    step_limit = max(200, max_chars)
    overlap = max(0, min(overlap_chars, step_limit // 2))
    pieces: list[str] = []
    start = 0
    n = len(block)

    while start < n:
        end = min(n, start + step_limit)
        if end < n:
            nl = block.rfind("\n", start + step_limit // 2, end)
            if nl != -1:
                end = nl + 1
            else:
                sp = block.rfind(" ", start + step_limit // 2, end)
                if sp != -1:
                    end = sp + 1

        piece = block[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return pieces


def chunk_markdown(
    body: str,
    title: str = "",
    max_chars: int = 950,
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Split note body into heading-aware ~800-1000 char chunks with overlap."""
    sections = _split_sections(body)
    if not sections:
        cleaned = body.strip()
        if not cleaned:
            return []
        sections = [(title, cleaned)]

    chunks: list[Chunk] = []
    idx = 0
    pending_heading = ""
    pending_buf = ""

    def emit_pending() -> None:
        nonlocal idx, pending_heading, pending_buf
        if pending_buf:
            chunks.append(
                Chunk(
                    chunk_index=idx,
                    heading=pending_heading or title,
                    content=pending_buf,
                    char_count=len(pending_buf),
                )
            )
            idx += 1
            pending_heading = ""
            pending_buf = ""

    for heading, sec_text in sections:
        effective_heading = heading or title
        if len(sec_text) <= max_chars:
            if not pending_buf:
                pending_heading = effective_heading
                pending_buf = sec_text
            elif len(pending_buf) + 2 + len(sec_text) <= max_chars:
                pending_buf = f"{pending_buf}\n\n{sec_text}"
                if not pending_heading:
                    pending_heading = effective_heading
            else:
                emit_pending()
                pending_heading = effective_heading
                pending_buf = sec_text
            continue

        emit_pending()
        paragraphs = _split_paragraphs_preserving_code(sec_text)
        expanded: list[str] = []
        for para in paragraphs:
            expanded.extend(_slice_oversized_block(para, max_chars=max_chars, overlap_chars=overlap_chars))

        buf = ""
        for part in expanded:
            if not buf:
                buf = part
                continue
            candidate = f"{buf}\n\n{part}"
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                chunks.append(
                    Chunk(
                        chunk_index=idx,
                        heading=effective_heading,
                        content=buf,
                        char_count=len(buf),
                    )
                )
                idx += 1
                if overlap_chars > 0 and len(part) < max_chars:
                    tail = buf[-overlap_chars:].lstrip()
                    sp = tail.find(" ")
                    if sp != -1 and len(tail) - sp > 30:
                        tail = tail[sp + 1 :]
                    combined = f"{tail}\n\n{part}" if tail else part
                    buf = combined if len(combined) <= max_chars else part
                else:
                    buf = part

        if buf:
            chunks.append(
                Chunk(
                    chunk_index=idx,
                    heading=effective_heading,
                    content=buf,
                    char_count=len(buf),
                )
            )
            idx += 1

    emit_pending()
    return chunks
