"""
ingest.py  -  PART 2 (Owner: P1)
================================
Job: read policy files (PDF, DOCX, TXT) and turn them into small "chunks".

Covers FR-01 (Document ingestion):
  - accepts PDF, DOCX and TXT
  - extracts the text
  - keeps document title, version and effective date (when available)

Pipeline for ONE file:
  1. read_file()      -> list of pages: [(page_number, page_text), ...]
  2. parse_header()   -> metadata dict (title, version, date, status, access)
  3. split_into_sections() -> one chunk per "Section N: ..." heading
     (fallback: fixed-size word windows if a document has no sections)

Every chunk is a dictionary (our team's shared "contract"):
  {chunk_id, text, doc_id, title, version, effective_date, status,
   access, source_file, page, section}
"""

import re
from pathlib import Path

from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

# Header keys we look for at the top of a document, mapped to our field names.
HEADER_KEYS = {
    "document": "title",
    "document id": "doc_id",
    "version": "version",
    "effective date": "effective_date",
    "status": "status",
    "access": "access",
}

# A section heading looks like "Section 4: Claims" or "Section 4. Claims".
SECTION_PATTERN = re.compile(r"^\s*Section\s+\d+\s*[:.]", re.IGNORECASE)

# Fallback chunk size for documents without "Section" headings.
FALLBACK_WORDS = 120
FALLBACK_OVERLAP = 30


# --------------------------------------------------------------------------
# Step 1: read the raw text, page by page
# --------------------------------------------------------------------------
def read_pdf(path: Path) -> list[tuple[int, str]]:
    """PDF: pypdf gives us text per page, so page numbers are real."""
    reader = PdfReader(str(path))
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def read_docx(path: Path) -> list[tuple[int, str]]:
    """DOCX: Word files have no fixed pages, so everything is 'page 1'."""
    doc = Document(str(path))
    text = "\n".join(p.text for p in doc.paragraphs)
    return [(1, text)]


def read_txt(path: Path) -> list[tuple[int, str]]:
    """TXT: plain text, one page."""
    return [(1, path.read_text(encoding="utf-8", errors="ignore"))]


def read_file(path: Path) -> list[tuple[int, str]]:
    """Choose the right reader based on the file extension."""
    readers = {".pdf": read_pdf, ".docx": read_docx, ".txt": read_txt}
    ext = path.suffix.lower()
    if ext not in readers:
        raise ValueError(f"Unsupported file type: {ext} (use PDF, DOCX or TXT)")
    return readers[ext](path)


# --------------------------------------------------------------------------
# Step 2: read the metadata header ("Version: 2.0", "Status: Approved", ...)
# --------------------------------------------------------------------------
def parse_header(first_page_text: str, file_name: str) -> dict:
    """Look for 'Key: value' lines in the first 15 lines of the document.
    Anything not found is marked 'unknown' so later steps can flag it (FR-04)."""
    meta = {
        "title": Path(file_name).stem.replace("_", " ").title(),  # fallback title
        "doc_id": Path(file_name).stem.upper(),                    # fallback ID
        "version": "unknown",
        "effective_date": "unknown",
        "status": "unknown",
        "access": "all",   # assumption: no access line = visible to everyone
    }
    for line in first_page_text.splitlines()[:15]:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        if key in HEADER_KEYS and value.strip():
            meta[HEADER_KEYS[key]] = value.strip()

    # Normalise access to a clean, lowercase, comma-separated string:
    # "HR, Auditor" -> "hr,auditor"
    roles = [r.strip().lower() for r in meta["access"].split(",") if r.strip()]
    meta["access"] = ",".join(roles) if roles else "all"
    return meta


# --------------------------------------------------------------------------
# Step 3: split the text into chunks
# --------------------------------------------------------------------------
def clean_text(lines: list[str]) -> str:
    """PDF text is wrapped mid-sentence; join the lines into one clean paragraph."""
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def split_into_sections(pages: list[tuple[int, str]]) -> list[dict]:
    """One chunk per 'Section N:' heading. Returns [{section, page, text}, ...]."""
    sections = []
    current = None
    for page_no, page_text in pages:
        for line in page_text.splitlines():
            if SECTION_PATTERN.match(line):
                if current:
                    sections.append(current)
                current = {"section": line.strip(), "page": page_no, "lines": []}
            elif current is not None and line.strip():
                current["lines"].append(line)
    if current:
        sections.append(current)
    # Join the lines of each section and drop empty sections
    result = []
    for s in sections:
        text = clean_text(s["lines"])
        if text:
            result.append({"section": s["section"], "page": s["page"], "text": text})
    return result


def split_into_windows(pages: list[tuple[int, str]]) -> list[dict]:
    """Fallback for documents WITHOUT 'Section' headings:
    overlapping windows of ~120 words (overlap keeps sentences from being cut off)."""
    result = []
    for page_no, page_text in pages:
        words = page_text.split()
        step = FALLBACK_WORDS - FALLBACK_OVERLAP
        for i, start in enumerate(range(0, max(len(words), 1), step)):
            piece = words[start:start + FALLBACK_WORDS]
            if piece:
                result.append({"section": f"Passage {i + 1}", "page": page_no,
                               "text": " ".join(piece)})
            if start + FALLBACK_WORDS >= len(words):
                break
    return result


# --------------------------------------------------------------------------
# Public functions used by the rest of the project
# --------------------------------------------------------------------------
def load_file(path) -> list[dict]:
    """Read ONE file and return its chunks (each chunk carries full metadata)."""
    path = Path(path)
    pages = read_file(path)
    meta = parse_header(pages[0][1] if pages else "", path.name)

    pieces = split_into_sections(pages)
    if not pieces:                       # no "Section N:" headings found
        pieces = split_into_windows(pages)

    chunks = []
    for i, piece in enumerate(pieces):
        chunks.append({
            "chunk_id": f"{path.name}::p{piece['page']}::{i + 1}",
            "text": piece["text"],
            "section": piece["section"],
            "page": piece["page"],
            "source_file": path.name,
            **meta,
        })
    return chunks


def load_documents(folder="data/policies") -> list[dict]:
    """Read EVERY supported file in a folder and return all chunks."""
    folder = Path(folder)
    all_chunks = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            all_chunks.extend(load_file(path))
    return all_chunks


# --------------------------------------------------------------------------
# Run this file directly to test it:  python ingest.py
# --------------------------------------------------------------------------
if __name__ == "__main__":
    chunks = load_documents()
    print(f"Loaded {len(chunks)} chunks\n")
    print(f"{'FILE':<28}{'VER':<9}{'STATUS':<12}{'ACCESS':<13}{'PAGE':<6}SECTION")
    for c in chunks:
        print(f"{c['source_file']:<28}{c['version']:<9}{c['status']:<12}"
              f"{c['access']:<13}{c['page']:<6}{c['section']}")
    print("\nExample chunk:")
    example = next(c for c in chunks if c["source_file"] == "travel_policy_v2.pdf"
                   and c["section"].startswith("Section 4"))
    for key, value in example.items():
        print(f"  {key:<15}: {value}")
