"""Step 1 - Document ingestion, cleaning, chunking (with metadata)."""
import csv
import json
import re
import unicodedata
from pathlib import Path

from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

import config

URL_RE = re.compile(r"https?://\S+")


def clean_text(text: str) -> str:
    """Normalise unicode / whitespace; keep paragraph breaks (they guide the splitter)."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_metadata_csv(data_dir: Path) -> dict:
    path = data_dir / "metadata.csv"
    meta = {}
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                meta[row["document_id"]] = row
    return meta


def parse_document(path: Path, csv_meta: dict) -> dict:
    """Split a raw file into header fields, clean body text, and source URLs."""
    raw = clean_text(path.read_text(encoding="utf-8"))
    header, _, body = raw.partition("\n\n")
    fields = {}
    for line in header.splitlines():
        if ": " in line:
            k, v = line.split(": ", 1)
            fields[k.strip().lower()] = v.strip()

    # The trailing "Source URLs:" block is metadata, not content to embed.
    urls = []
    # Two formats occur: "Source URLs:\n<url>..." (doc001-015) and "Sources:\n- Title: <url>" (doc016-025).
    m = re.search(r"\n?Sources?(?: URLs?)?:[ \t]*\n(.*)$", body, re.S)
    if m:
        urls = URL_RE.findall(m.group(1))
        body = body[: m.start()].strip()
    source_line = ""
    m = re.search(r"^Source:\s*(.+)$", body, re.M)
    if m:
        source_line = m.group(1).strip()
        body = (body[: m.start()] + body[m.end():]).strip()

    doc_id = fields.get("document id", path.stem.split("_")[0])
    row = csv_meta.get(doc_id, {})
    if not urls and row.get("source_urls"):
        urls = [u.strip() for u in row["source_urls"].split("|")]
    return {
        "doc_id": doc_id,
        "title": row.get("title") or fields.get("title", path.stem),
        "doc_type": row.get("document_type") or fields.get("document type", ""),
        "reference_date": row.get("reference_date") or fields.get("reference date", ""),
        "file_name": path.name,
        "source_citation": source_line,
        "source_urls": urls,
        "text": body,
    }


def load_documents(data_dir: Path = None) -> list[dict]:
    data_dir = Path(data_dir or config.DATA_DIR)
    csv_meta = load_metadata_csv(data_dir)
    files = sorted((data_dir / "documents").glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files found in {data_dir / 'documents'}")
    return [parse_document(p, csv_meta) for p in files]


def make_splitter(strategy: str, chunk_size: int, overlap: int):
    if strategy == "fixed":      # naive fixed-size windows, ignores sentence/paragraph boundaries
        return CharacterTextSplitter(separator="", chunk_size=chunk_size,
                                     chunk_overlap=overlap, add_start_index=True)
    return RecursiveCharacterTextSplitter(            # paragraph -> line -> sentence -> word
        chunk_size=chunk_size, chunk_overlap=overlap, add_start_index=True,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""])


def chunk_documents(docs, chunk_size=None, overlap=None, strategy=None) -> list[dict]:
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    strategy = strategy or config.CHUNK_STRATEGY
    splitter = make_splitter(strategy, chunk_size, overlap)
    chunks = []
    for d in docs:
        for i, piece in enumerate(splitter.create_documents([d["text"]])):
            chunks.append({
                "chunk_id": f"{d['doc_id']}_c{i:02d}",
                "doc_id": d["doc_id"],
                "title": d["title"],
                "doc_type": d["doc_type"],
                "reference_date": d["reference_date"],
                "file_name": d["file_name"],
                "source_urls": d["source_urls"],
                "source_citation": d["source_citation"],
                "start_index": piece.metadata.get("start_index", 0),
                "text": piece.page_content.strip(),
            })
    return chunks


def save_chunks(chunks, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    docs = load_documents()
    chunks = chunk_documents(docs)
    print(f"{len(docs)} documents -> {len(chunks)} chunks "
          f"(strategy={config.CHUNK_STRATEGY}, size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    print(json.dumps(chunks[0], indent=2, ensure_ascii=False))
