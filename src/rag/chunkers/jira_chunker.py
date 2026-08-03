"""
Jira Chunker — section-aware chunking for Jira issues.

Jira issues have a predictable structure. Instead of splitting by character
count (which can cut Acceptance Criteria mid-sentence), this chunker
identifies known section boundaries and creates one chunk per section.

Sections detected (in order of priority):
  - summary_context  : Summary + Type/Status/Priority/Assignee header
  - description      : Main description body
  - acceptance_criteria : AC block extracted from description
  - technical_notes  : Technical Notes block
  - steps_to_reproduce : Bug reproduction steps
  - root_cause       : Root cause analysis
  - fix_applied      : Fix details
  - resolution       : Resolution summary

If a section is shorter than MIN_CHUNK_LENGTH it is merged into the
adjacent section rather than stored as a standalone chunk.

Each chunk carries full parent metadata plus:
  - section: which part of the issue this chunk represents
  - chunk_id: "{issue_key}_{section}"
"""

import re
from typing import List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.settings import CHUNK_SIZE, CHUNK_OVERLAP
from src.rag.loader import Document
from src.rag.chunkers.base_chunker import BaseChunker, MIN_CHUNK_LENGTH
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Fallback splitter for oversized sections
_fallback_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len,
)

# Section header patterns — order matters (most specific first)
_SECTION_PATTERNS: List[Tuple[str, str]] = [
    ("acceptance_criteria", r"(?i)acceptance criteria[:\s]*\n"),
    ("technical_notes",     r"(?i)technical notes[:\s]*\n"),
    ("steps_to_reproduce",  r"(?i)steps to reproduce[:\s]*\n"),
    ("root_cause",          r"(?i)root cause[:\s]*\n"),
    ("fix_applied",         r"(?i)fix applied[:\s]*\n"),
    ("resolution",          r"(?i)resolution[:\s]*\n"),
    ("implementation_notes",r"(?i)implementation notes[:\s]*\n"),
    ("child_issues",        r"(?i)child issues[:\s]*\n"),
]


class JiraChunker(BaseChunker):
    """Section-aware chunker for Jira issue Documents."""

    def chunk(self, doc: Document) -> List[Document]:
        issue_key = doc.metadata.get("issue_key", doc.metadata.get("page_id", "unknown"))
        sections = self._extract_sections(doc.page_content, issue_key)

        # Filter out trivially short sections and merge them upward
        sections = self._merge_short_sections(sections)

        chunks: List[Document] = []
        total = len(sections)

        for idx, (section_name, section_text) in enumerate(sections):
            # If a single section exceeds CHUNK_SIZE, split it further
            if len(section_text) > CHUNK_SIZE:
                sub_texts = _fallback_splitter.split_text(section_text)
                for sub_idx, sub_text in enumerate(sub_texts):
                    chunk_id = f"{issue_key}_{section_name}_{sub_idx}"
                    chunks.append(self._make_chunk(
                        text=sub_text,
                        parent_metadata=doc.metadata,
                        chunk_id=chunk_id,
                        section=section_name,
                        chunk_index=idx,
                        total_chunks=total,
                    ))
            else:
                chunk_id = f"{issue_key}_{section_name}"
                chunks.append(self._make_chunk(
                    text=section_text,
                    parent_metadata=doc.metadata,
                    chunk_id=chunk_id,
                    section=section_name,
                    chunk_index=idx,
                    total_chunks=total,
                ))

        logger.debug("JiraChunker: %s -> %d chunks", issue_key, len(chunks))
        return chunks

    def _extract_sections(
        self, content: str, issue_key: str
    ) -> List[Tuple[str, str]]:
        """
        Split the issue content into named sections.

        Strategy:
          1. The first 4 lines (summary + header line) always form the
             'summary_context' section.
          2. Scan the remainder for known section headers.
          3. Everything between two headers belongs to the first header.
          4. Anything before the first known header is 'description'.
        """
        lines = content.split("\n")

        # Lines 0-4: summary + type/status/priority/assignee header
        header_lines = lines[:4]
        body_lines = lines[4:]
        body = "\n".join(body_lines).strip()

        summary_context = "\n".join(header_lines).strip()
        sections: List[Tuple[str, str]] = [("summary_context", summary_context)]

        if not body:
            return sections

        # Find all section header positions in the body
        split_points: List[Tuple[int, str]] = []
        for section_name, pattern in _SECTION_PATTERNS:
            for match in re.finditer(pattern, body):
                split_points.append((match.start(), section_name, match.end()))

        if not split_points:
            # No known headers found — entire body is description
            sections.append(("description", body))
            return sections

        # Sort by position
        split_points.sort(key=lambda x: x[0])

        # Everything before the first header is description
        first_header_pos = split_points[0][0]
        pre_header = body[:first_header_pos].strip()
        if pre_header:
            sections.append(("description", pre_header))

        # Extract each section
        for i, (start, name, content_start) in enumerate(split_points):
            end = split_points[i + 1][0] if i + 1 < len(split_points) else len(body)
            section_text = body[content_start:end].strip()
            if section_text:
                sections.append((name, section_text))

        return sections

    def _merge_short_sections(
        self, sections: List[Tuple[str, str]]
    ) -> List[Tuple[str, str]]:
        """
        Merge sections shorter than MIN_CHUNK_LENGTH into the previous section.
        Prevents tiny standalone chunks that embed poorly.
        """
        if len(sections) <= 1:
            return sections

        merged: List[Tuple[str, str]] = [sections[0]]
        for name, text in sections[1:]:
            if len(text) < MIN_CHUNK_LENGTH and merged:
                prev_name, prev_text = merged[-1]
                merged[-1] = (prev_name, prev_text + "\n\n" + text)
            else:
                merged.append((name, text))
        return merged
