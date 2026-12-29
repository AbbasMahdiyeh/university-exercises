"""
Assignment 2 - RAG
PDF ingestion and text chunking.

Extracts text from all six scientific papers,
detects possible section headings, and stores
chunks with source metadata.
"""

import json
import re
from pathlib import Path

import pymupdf


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
PAPERS_DIR = PROJECT_DIR / "papers"
OUTPUT_DIR = PROJECT_DIR / "outputs"

CHUNK_SIZE = 100
CHUNK_OVERLAP = 20

PAPERS = {
    "Pair1_A.pdf": ("pair1", "A"),
    "Pair1_B.pdf": ("pair1", "B"),
    "Pair2_A.pdf": ("pair2", "A"),
    "Pair2_B.pdf": ("pair2", "B"),
    "Pair3_A.pdf": ("pair3", "A"),
    "Pair3_B.pdf": ("pair3", "B"),
}


# --------------------------------------------------
# Section detection
# --------------------------------------------------

SECTION_PATTERN = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+|[IVX]+\.\s+)?"
    r"(?:abstract|introduction|background|related work|"
    r"materials? and methods?|methods?|experimental setup|"
    r"experiments?|results?(?: and discussion)?|discussion|"
    r"conclusions?|limitations?|references)"
    r"(?:\s+.*)?$",
    re.IGNORECASE,
)


def is_section_heading(line):
    """Detect possible scientific paper section headings."""

    line = " ".join(line.strip().split())

    if not line or len(line) > 75:
        return False

    return bool(SECTION_PATTERN.fullmatch(line))


def split_page_into_sections(text, current_section):
    """
    Group extracted page text by detected section headings.

    Heading detection is heuristic and must be verified
    against the original PDF before final citation.
    """

    blocks = []
    buffer = []

    for line in text.splitlines():
        clean_line = line.strip()

        if is_section_heading(clean_line):

            if buffer:
                blocks.append(
                    (current_section, "\n".join(buffer))
                )
                buffer = []

            current_section = clean_line

        buffer.append(line)

    if buffer:
        blocks.append(
            (current_section, "\n".join(buffer))
        )

    return blocks, current_section


# --------------------------------------------------
# Text chunking
# --------------------------------------------------

def chunk_text(text, chunk_size, overlap):
    """
    Split text into overlapping word-based chunks.
    """

    if not 0 <= overlap < chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

        if start + chunk_size >= len(words):
            break

    return chunks


# --------------------------------------------------
# PDF ingestion
# --------------------------------------------------

def process_paper(filename, pair_id, paper_label):
    """
    Extract, section and chunk a complete PDF.

    Each chunk contains the source paper,
    PDF page number and estimated section.
    """

    pdf_path = PAPERS_DIR / filename

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Missing paper: {pdf_path}"
        )

    all_chunks = []
    current_section = "Unidentified"
    chunk_counter = 0

    with pymupdf.open(pdf_path) as document:

        print(
            f"Processing {filename} "
            f"({len(document)} pages)"
        )

        for page_index in range(len(document)):

            page = document.load_page(page_index)

            page_number = page_index + 1

            page_text = page.get_text(
                "text", sort=True
            )

            if not isinstance(page_text, str):
                raise TypeError(
                    f"Expected text from PDF page {page_number}"
                )

            if not page_text.strip():
                continue

            sections, current_section = (
                split_page_into_sections(
                    page_text,
                    current_section
                )
            )

            for section_name, section_text in sections:

                text_chunks = chunk_text(
                    section_text,
                    CHUNK_SIZE,
                    CHUNK_OVERLAP
                )

                for text_chunk in text_chunks:

                    chunk_counter += 1

                    record = {
                        "chunk_id": (
                            f"{pair_id}_{paper_label}_"
                            f"{chunk_counter:04d}"
                        ),
                        "pair_id": pair_id,
                        "paper": paper_label,
                        "source_file": filename,
                        "page_number": page_number,
                        "section": section_name,
                        "section_verified": False,
                        "text": text_chunk,
                    }

                    all_chunks.append(record)

    print(
        f"  -> {len(all_chunks)} chunks created"
    )

    return all_chunks


# --------------------------------------------------
# Main pipeline
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_chunks = []

    for filename, (pair_id, paper_label) in PAPERS.items():

        paper_chunks = process_paper(
            filename,
            pair_id,
            paper_label
        )

        all_chunks.extend(paper_chunks)

    output_file = OUTPUT_DIR / "chunks.jsonl"

    with output_file.open(
        "w", encoding="utf-8"
    ) as file:

        for chunk in all_chunks:

            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\nIngestion completed.")
    print("Total chunks:", len(all_chunks))
    print("Saved to:", output_file)


if __name__ == "__main__":
    main()