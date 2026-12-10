"""Document Agent: upload -> parse -> chunk -> embed -> index in ChromaDB.

Every chunk keeps (doc_id, company, filename, page) so later agents can cite
exact sources, e.g. [Infosys AR FY24, p.57].
"""
import hashlib
import re
import uuid
from pathlib import Path

import config
import db

_chroma_collection = None
_query_embedding_cache = {}
_dims_checked = set()


# ---------- external clients (lazy so the module imports without them) ----------
def collection_name(model: str | None = None) -> str:
    """Vector collection name tied to the embedding model, e.g. 'filings__nomic-embed-text'.
    A different model gets a different collection, so incompatible vectors are never mixed."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model or config.EMBED_MODEL).strip("_.-")
    return f"{config.LEGACY_COLLECTION}__{safe}"[:63].rstrip("_.-")


def _chroma_client():
    import chromadb
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def _collection():
    global _chroma_collection
    if _chroma_collection is None:
        _chroma_collection = _chroma_client().get_or_create_collection(
            collection_name(), metadata={"hnsw:space": "cosine", "embed_model": config.EMBED_MODEL})
    return _chroma_collection


def _assert_dim(dim: int):
    """Fail with a clear message if the collection already holds vectors of another dimension."""
    col = _collection()
    key = (col.name, dim)
    if key in _dims_checked:
        return
    if col.count() > 0:
        got = col.get(limit=1, include=["embeddings"]).get("embeddings")
        if got is not None and len(got) > 0 and len(got[0]) != dim:
            raise RuntimeError(
                f"Embedding dimension mismatch: collection '{col.name}' holds {len(got[0])}-d vectors but "
                f"{config.EMBED_MODEL} produced {dim}-d. Run: python scripts/reindex.py --reset")
    _dims_checked.add(key)


# ---------- parsing ----------
def parse_document(path: Path):
    """Return list of (page_number, text). Supports PDF and TXT."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import fitz  # PyMuPDF
        pages = []
        with fitz.open(path) as pdf:
            for i, page in enumerate(pdf, start=1):
                text = page.get_text("text")
                if text.strip():
                    pages.append((i, text))
        return pages
    if path.suffix.lower() == ".txt":
        return [(1, path.read_text(errors="ignore"))]
    raise ValueError(f"Unsupported file type: {path.suffix}")


def clean_text(t: str) -> str:
    t = t.replace("\u00a0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def guess_company(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"(?i)(annual[_\- ]?report|10-?k|fy\d{2,4}|\d{4}|[_\-]+)", " ", stem)
    return re.sub(r"\s+", " ", stem).strip().title() or "Unknown"


# ---------- chunking ----------
def chunk_pages(pages, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    """Page-aware chunking: chunks never cross pages, so every chunk has one page number."""
    chunks = []
    for page_no, raw in pages:
        text = clean_text(raw)
        if len(text) < 40:
            continue
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):  # try to break at a sentence/line boundary
                cut = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
                if cut > start + size // 2:
                    end = cut + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append({"page": page_no, "text": piece})
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


# ---------- embeddings ----------
def _prefix(task_type: str) -> str:
    """nomic-embed-text is trained with task prefixes; other models get none."""
    if "nomic" not in config.EMBED_MODEL.lower():
        return ""
    return "search_query: " if task_type == "RETRIEVAL_QUERY" else "search_document: "


def _embed_batches(texts, task_type):
    import llm
    prefix, out = _prefix(task_type), []
    for i in range(0, len(texts), config.EMBED_BATCH):
        batch = [prefix + t for t in texts[i:i + config.EMBED_BATCH]]
        out.extend(llm.embed(batch))
    if out and len({len(v) for v in out}) != 1:
        raise RuntimeError(f"{config.EMBED_MODEL} returned vectors of inconsistent length.")
    return out


def embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"):
    """Embed with the local Ollama model. Query embeddings are cached (agents repeat queries)."""
    if task_type != "RETRIEVAL_QUERY":
        return _embed_batches(list(texts), task_type)
    keys = [(config.EMBED_MODEL, text) for text in texts]
    missing = list(dict.fromkeys(k for k in keys if k not in _query_embedding_cache))
    if missing:
        for key, vec in zip(missing, _embed_batches([t for _, t in missing], task_type)):
            _query_embedding_cache[key] = vec
            if len(_query_embedding_cache) > 256:
                _query_embedding_cache.pop(next(iter(_query_embedding_cache)))
    return [_query_embedding_cache[k] for k in keys]


# ---------- agent API ----------
def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _add_chunks(doc_id, company, filename, chunks, vectors):
    if not chunks:
        return
    _assert_dim(len(vectors[0]))
    _collection().add(
        ids=[f"{doc_id}-{i}" for i in range(len(chunks))],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{"doc_id": doc_id, "company": company,
                    "filename": filename, "page": c["page"]} for c in chunks],
    )


def ingest(path, is_seed=False, company=None, progress=None):
    """Full pipeline for one file. Returns the document row (existing one if duplicate)."""
    path = Path(path)
    say = progress or (lambda msg: None)
    h = file_hash(path)
    existing = db.get_doc_by_hash(h)
    if existing:
        say(f"{path.name}: already indexed, reusing")
        return existing

    say(f"{path.name}: parsing...")
    pages = parse_document(path)
    if not pages:
        raise ValueError("No extractable text (scanned PDF?). OCR is not supported yet.")

    chunks = chunk_pages(pages)
    say(f"{path.name}: {len(pages)} pages -> {len(chunks)} chunks, embedding...")
    vectors = embed_texts([c["text"] for c in chunks])

    doc_id = uuid.uuid4().hex[:10]
    company = company or guess_company(path.name)
    _add_chunks(doc_id, company, path.name, chunks, vectors)
    doc = {"id": doc_id, "filename": path.name, "company": company, "file_hash": h,
           "n_pages": len(pages), "n_chunks": len(chunks),
           "is_seed": int(is_seed), "status": "indexed"}
    db.add_document(doc)
    say(f"{path.name}: indexed")
    return doc


def retrieve_many(queries, doc_ids, k=4, per_doc=False):
    """Embed all queries in one local Ollama call, then search Chroma locally.
    per_doc=True guarantees every document is represented (needed for comparisons).
    Returns de-duplicated hits sorted by similarity."""
    if not doc_ids or not queries:
        return []
    qvs = embed_texts(list(queries), task_type="RETRIEVAL_QUERY")
    _assert_dim(len(qvs[0]))
    col = _collection()
    filters = [{"doc_id": d} for d in doc_ids] if per_doc else [{"doc_id": {"$in": list(doc_ids)}}]
    best = {}
    for qv in qvs:
        for flt in filters:
            res = col.query(query_embeddings=[qv], n_results=k, where=flt)
            for cid, text, meta, dist in zip(res["ids"][0], res["documents"][0],
                                             res["metadatas"][0], res["distances"][0]):
                hit = {"id": cid, "text": text, "page": meta["page"], "company": meta["company"],
                       "filename": meta["filename"], "doc_id": meta["doc_id"],
                       "score": round(1 - dist, 3)}
                if cid not in best or hit["score"] > best[cid]["score"]:
                    best[cid] = hit
    return sorted(best.values(), key=lambda h: -h["score"])


def retrieve(query: str, doc_ids: list, k: int = 6):
    return retrieve_many([query], doc_ids, k=k)[:k]


def _chunk_rows(res):
    ids, docs, metas = res.get("ids") or [], res.get("documents") or [], res.get("metadatas") or []
    rows = [{"id": i, "text": d, "page": m["page"], "company": m["company"], "filename": m["filename"],
             "doc_id": m["doc_id"], "score": 1.0} for i, d, m in zip(ids, docs, metas)]
    return sorted(rows, key=lambda r: int(re.search(r"-(\d+)$", r["id"]).group(1)) if re.search(r"-(\d+)$", r["id"]) else 0)


def page_chunks(doc_id: str, page: int):
    """All indexed passages of one page, in document order (no embedding needed)."""
    res = _collection().get(where={"$and": [{"doc_id": doc_id}, {"page": page}]}, include=["documents", "metadatas"])
    return _chunk_rows(res)


def page_text(doc_id: str, page: int) -> str:
    return "\n".join(c["text"] for c in page_chunks(doc_id, page))


def prev_chunk_text(hit: dict) -> str:
    """Text of the passages just before `hit` on the same page (a table header usually sits there)."""
    m = re.match(r"^(.*)-(\d+)$", hit.get("id", ""))
    n = int(m.group(2)) if m else 0
    if not m or n == 0:
        return ""
    ids = [f"{m.group(1)}-{i}" for i in range(max(0, n - 4), n)]
    rows = [r for r in _chunk_rows(_collection().get(ids=ids, include=["documents", "metadatas"]))
            if r["page"] == hit.get("page")]
    return "\n".join(r["text"] for r in rows)[-4000:]


def all_chunks(doc_id: str):
    """Every indexed passage of a document in document order (no embedding needed)."""
    return _chunk_rows(_collection().get(where={"doc_id": doc_id}, include=["documents", "metadatas"]))


def find_chunks(doc_id: str, needle: str, limit: int = 12):
    """Passages of a document that literally contain `needle` (e.g. a printed number)."""
    res = _collection().get(where={"doc_id": doc_id}, where_document={"$contains": needle},
                            include=["documents", "metadatas"], limit=limit)
    return _chunk_rows(res)


def fit_hits(hits, doc_ids, limit, max_chars=None):
    """Pick at most `limit` hits within a character budget, round-robin across documents so every
    document in scope keeps its best passages (a global score cut could drop one company entirely).
    Returned best-score first."""
    max_chars = max_chars or config.MAX_CONTEXT_CHARS
    queues = {}
    for h in sorted(hits, key=lambda h: -h["score"]):
        queues.setdefault(h.get("doc_id"), []).append(h)
    order = [d for d in doc_ids if d in queues] + [d for d in queues if d not in doc_ids]
    chosen, used = [], 0
    while len(chosen) < limit and any(queues.values()):
        progressed = False
        for d in order:
            if queues.get(d) and len(chosen) < limit:
                h = queues[d][0]
                if chosen and used + len(h["text"]) > max_chars:
                    queues[d] = []          # this document's next passage no longer fits
                    continue
                queues[d].pop(0)
                chosen.append(h)
                used += len(h["text"])
                progressed = True
        if not progressed:
            break
    return sorted(chosen, key=lambda h: -h["score"])


def load_seed_documents(progress=None):
    """Index every PDF/TXT in data/seed/ once (hash-deduplicated)."""
    docs = []
    for f in sorted(config.SEED_DIR.iterdir()):
        if f.suffix.lower() in (".pdf", ".txt"):
            docs.append(ingest(f, is_seed=True, progress=progress))
    return docs


# ---------- re-indexing (after switching embedding model) ----------
def _find_source(doc, hashes):
    """Locate the original file of an indexed document (same name + same hash, else any file with the hash)."""
    files = [f for d in (config.SEED_DIR, config.UPLOAD_DIR) for f in sorted(d.iterdir())
             if f.suffix.lower() in (".pdf", ".txt")]

    def h(f):
        if f not in hashes:
            hashes[f] = file_hash(f)
        return hashes[f]

    for f in files:
        if f.name == doc["filename"] and h(f) == doc["file_hash"]:
            return f
    return next((f for f in files if h(f) == doc["file_hash"]), None)


def docs_missing_vectors():
    """Documents recorded in SQLite that have no vectors in the current embedding collection."""
    col = _collection()
    return [d for d in db.all_documents() if not col.get(where={"doc_id": d["id"]}, limit=1)["ids"]]


def reindex_missing(progress=None, force=False):
    """Re-parse, re-chunk and re-embed documents into the current collection.

    Keeps document ids, metrics, red flags and workspaces intact. Only documents without vectors are
    processed unless force=True. Returns (indexed_docs, docs_whose_source_file_was_not_found)."""
    say = progress or (lambda m: None)
    docs = db.all_documents() if force else docs_missing_vectors()
    col, hashes, done, lost = _collection(), {}, [], []
    for d in docs:
        src = _find_source(d, hashes)
        if src is None:
            say(f'{d["filename"]}: original file not found in data/uploads or data/seed - re-upload it')
            lost.append(d)
            continue
        say(f'{d["filename"]}: re-embedding with {config.EMBED_MODEL}...')
        chunks = chunk_pages(parse_document(src))
        vectors = embed_texts([c["text"] for c in chunks])
        if force:
            col.delete(where={"doc_id": d["id"]})
        _add_chunks(d["id"], d["company"], d["filename"], chunks, vectors)
        db.update_chunk_count(d["id"], len(chunks))
        done.append(d)
    return done, lost
