"""Step 1 - load documents and split them into chunks.

Every chunk keeps its metadata (title, section, url, date) so we can show sources.
"""
import re
from pathlib import Path

from . import config

HEADING = re.compile(r"^(#{1,3})\s+(.*)$")


def parse_front_matter(text: str):
    """Tiny YAML-ish parser: '---\nkey: value\n---' at the top of the file."""
    meta, body = {}, text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            for line in parts[1].strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            body = parts[2]
    return meta, body.strip()


def load_documents(docs_dir=None, raw_dir=None):
    """Return a list of {doc_id, title, url, date, source_type, text}."""
    docs_dir = Path(docs_dir or config.DOCS_DIR)
    raw_dir = Path(raw_dir or config.RAW_DIR)
    docs = []
    for path in sorted(docs_dir.glob("*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        docs.append({
            "doc_id": meta.get("doc_id", path.stem),
            "title": meta.get("title", path.stem),
            "url": meta.get("source_url", ""),
            "date": meta.get("date", ""),
            "source_type": meta.get("source_type", ""),
            "text": body,
        })
    # Optional extras the team can drop in (e.g. the full TRAI PDFs).
    if raw_dir.exists():
        for path in sorted(raw_dir.iterdir()):
            text = _read_raw(path)
            if text:
                meta, body = parse_front_matter(text)
                docs.append({
                    "doc_id": meta.get("doc_id", path.stem),
                    "title": meta.get("title", path.stem.replace("_", " ")),
                    "url": meta.get("source_url", f"file: {path.name}"),
                    "date": meta.get("date", "added by team"),
                    "source_type": meta.get("source_type", "team-added file"),
                    "text": body,
                })
    return docs


def _read_raw(path: Path) -> str:
    if path.suffix.lower() in (".md", ".txt"):
        return path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            return "\n\n".join((p.extract_text() or "") for p in reader.pages)
        except Exception as e:  # keep going if one PDF is broken
            print(f"[ingest] could not read {path.name}: {e}")
    return ""


NOTE_PREFIXES = ("(Team notes", "(Official text")   # provenance notes: kept in the files, not indexed


def split_sections(text: str):
    """Split a markdown body into (section_title, section_text) by headings."""
    sections, title, buf = [], "Overview", []
    for line in text.splitlines():
        if line.strip().startswith(NOTE_PREFIXES):
            continue
        m = HEADING.match(line)
        if m and len(m.group(1)) >= 2:          # '##' or '###' starts a section
            if "".join(buf).strip():
                sections.append((title, "\n".join(buf).strip()))
            title, buf = m.group(2).strip(), []
        elif m and len(m.group(1)) == 1:        # '#' is the document title; skip
            continue
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((title, "\n".join(buf).strip()))
    return sections


def split_text(text: str, size: int, overlap: int):
    """Greedy splitter that never cuts a line (bullet) in half unless it is huge.

    Lines are packed into a chunk until `size` characters; the next chunk starts
    with the last `overlap` characters of the previous one (cut at a word boundary).
    """
    units = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if len(line) <= size:
            units.append(line)
        else:                                   # long paragraph -> sentences
            for s in re.split(r"(?<=[.!?])\s+", line):
                while len(s) > size:            # pathological: hard cut
                    units.append(s[:size])
                    s = s[size - overlap:]
                units.append(s)
    chunks, cur = [], ""
    for u in units:
        if cur and len(cur) + 1 + len(u) > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail[tail.index(" ") + 1:]
            cur = (tail + "\n" + u).strip() if tail else u
        else:
            cur = f"{cur}\n{u}" if cur else u
    if cur:
        chunks.append(cur)
    return chunks


def build_chunks(chunk_size=None, overlap=None, docs=None):
    """Full ingestion: documents -> list of chunk dicts."""
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    docs = docs if docs is not None else load_documents()
    out = []
    for d in docs:
        n = 0
        for sec_title, sec_text in split_sections(d["text"]):
            for piece in split_text(sec_text, chunk_size, overlap):
                n += 1
                out.append({
                    "chunk_id": f"{d['doc_id']}#{n}",
                    "doc_id": d["doc_id"],
                    "title": d["title"],
                    "section": sec_title,
                    "url": d["url"],
                    "date": d["date"],
                    "source_type": d["source_type"],
                    "text": piece,
                    # What we EMBED carries title + section so each chunk is
                    # self-explanatory (helps short chunks like "Rs 6.46 per request").
                    "embed_text": f"{d['title']} - {sec_title}\n{piece}",
                })
    return out
