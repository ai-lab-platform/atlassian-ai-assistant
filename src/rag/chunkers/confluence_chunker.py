"""
Confluence Chunker — heading-aware chunking for Confluence pages.

Every chunk is prefixed with its page title and section heading so the
embedding model and reranker always have full document context:

    Title: <page title>
    Section: <section heading>

    <section body text>

This prevents title-only chunks and ensures retrieval quality is not
wasted on heading-only content.

Sections are detected by a heading heuristic:
  - Short line (< _MAX_HEADING_LEN chars)
  - Not a bullet / numbered list item
  - Not ending with sentence-terminating punctuation
  - Followed by a non-empty content line
  - Not a repeat of the page title (already captured in the prefix)

If a section body exceeds CHUNK_SIZE after prefixing, it is split
further with the fallback splitter while preserving the prefix.
"""

import re
from typing import List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.settings import CHUNK_SIZE, CHUNK_OVERLAP
from src.rag.loader import Document
from src.rag.chunkers.base_chunker import BaseChunker, MIN_CHUNK_LENGTH
from src.utils.logger import get_logger

logger = get_logger(__name__)

_fallback_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len,
)

# Lines longer than this are body text, not headings
_MAX_HEADING_LEN = 80

# Lines starting with these prefixes are never headings
_NON_HEADING_PREFIXES = (
    "-", "*", "•", "1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "#", "http"
)


def _slugify(text: str) -> str:
    """Convert heading text to a safe chunk_id fragment."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower().strip())
    return slug.strip("_")[:40]


def _is_heading(line: str, next_line: str, page_title: str) -> bool:
    """
    Return True if line looks like a section heading.

    Excludes:
      - Empty lines
      - Lines longer than _MAX_HEADING_LEN
      - Lines starting with list/bullet prefixes
      - Lines ending with sentence-terminating punctuation
      - Lines not followed by content
      - The page title itself (already used as the chunk prefix)
    """
    stripped = line.strip()
    if not stripped or len(stripped) > _MAX_HEADING_LEN:
        return False
    if any(stripped.startswith(p) for p in _NON_HEADING_PREFIXES):
        return False
    if stripped.endswith((".", ",", ";", ":", "?")):
        return False
    if not next_line.strip():
        return False
    if stripped == page_title.strip():
        return False
    return True


def _build_chunk_text(page_title: str, section_heading: str, body: str) -> str:
    """
    Compose the final chunk text with a structured prefix.

    Format:
        Title: <page_title>
        Section: <section_heading>

        <body>
    """
    return f"Title: {page_title}\nSection: {section_heading}\n\n{body}"


class ConfluenceChunker(BaseChunker):
    """Heading-aware chunker for Confluence page Documents."""

    def chunk(self, doc: Document) -> List[Document]:
        page_id = doc.metadata.get("page_id", "unknown")
        page_title = doc.metadata.get("title", "")

        sections = self._extract_sections(doc.page_content, page_title)
        sections = self._merge_short_sections(sections)

        chunks: List[Document] = []
        total = len(sections)

        for idx, (heading, body) in enumerate(sections):
            slug = _slugify(heading)
            chunk_text = _build_chunk_text(page_title, heading, body)

            if len(chunk_text) > CHUNK_SIZE:
                # Split the body only; re-attach prefix to each sub-chunk
                sub_bodies = _fallback_splitter.split_text(body)
                for sub_idx, sub_body in enumerate(sub_bodies):
                    sub_text = _build_chunk_text(page_title, heading, sub_body)
                    chunk_id = f"{page_id}_{slug}_{sub_idx}"
                    chunks.append(self._make_chunk(
                        text=sub_text,
                        parent_metadata=doc.metadata,
                        chunk_id=chunk_id,
                        section=heading,
                        chunk_index=idx,
                        total_chunks=total,
                    ))
            else:
                chunk_id = f"{page_id}_{slug}"
                chunks.append(self._make_chunk(
                    text=chunk_text,
                    parent_metadata=doc.metadata,
                    chunk_id=chunk_id,
                    section=heading,
                    chunk_index=idx,
                    total_chunks=total,
                ))

        logger.debug("ConfluenceChunker: %s -> %d chunks", page_id, len(chunks))
        return chunks

    def _extract_sections(
        self, content: str, page_title: str
    ) -> List[Tuple[str, str]]:
        """
        Walk through lines and group body text under detected section headings.

        The first section heading defaults to the page title. Lines that
        exactly match the page title are skipped (they are redundant — the
        title is already in the chunk prefix).
        """
        lines = content.split("\n")
        sections: List[Tuple[str, str]] = []

        current_heading = page_title or "Overview"
        current_lines: List[str] = []

        i = 0
        while i < len(lines):
            line = lines[i]
            next_line = lines[i + 1] if i + 1 < len(lines) else ""

            # Skip lines that are just the page title repeated in the body
            if line.strip() == page_title.strip():
                i += 1
                continue

            if _is_heading(line, next_line, page_title) and current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append((current_heading, body))
                current_heading = line.strip()
                current_lines = []
            else:
                current_lines.append(line)
            i += 1

        # Flush the last section
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_heading, body))

        if not sections:
            sections = [(page_title or "content", content)]

        return sections

    def _merge_short_sections(
        self, sections: List[Tuple[str, str]]
    ) -> List[Tuple[str, str]]:
        """
        Merge sections whose body is shorter than MIN_CHUNK_LENGTH into the
        next section. Prevents trivially short chunks that embed poorly.

        Uses a forward pass so a short first section is merged into the
        second rather than being left alone.
        """
        if len(sections) <= 1:
            return sections

        result: List[Tuple[str, str]] = []
        pending_heading: str = ""
        pending_body: str = ""

        for heading, body in sections:
            if pending_body:
                # Append pending body under the new heading's content
                combined_body = pending_body + "\n\n" + heading + "\n" + body
                combined_heading = pending_heading
            else:
                combined_body = body
                combined_heading = heading

            if len(combined_body) < MIN_CHUNK_LENGTH:
                pending_heading = combined_heading
                pending_body = combined_body
            else:
                result.append((combined_heading, combined_body))
                pending_heading = ""
                pending_body = ""

        # Flush any remaining short section into the last result entry
        if pending_body:
            if result:
                last_h, last_b = result[-1]
                result[-1] = (last_h, last_b + "\n\n" + pending_body)
            else:
                result.append((pending_heading, pending_body))

        return result if result else sections
