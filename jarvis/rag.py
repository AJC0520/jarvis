import os
import json
import hashlib
import threading
import numpy as np
import ollama

KNOWLEDGE_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "knowledge.md")
INDEX_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "knowledge_index.json")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
TOP_K = 3
SIMILARITY_THRESHOLD = 0.3

_INDEX_CACHE: dict | None = None
_CACHE_LOCK = threading.Lock()


def _file_hash(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _parse_chunks(path: str) -> list[str]:
    if not os.path.exists(path):
        return []
    chunks = []
    pending_header = ""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("<!--"):
                pending_header = ""
                continue
            if line.startswith("#"):
                pending_header = line.lstrip("#").strip() + ": "
                continue
            chunks.append(pending_header + line)
            pending_header = ""
    return chunks


def _embed(text: str) -> list[float]:
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def _build_index(chunks: list[str]) -> dict:
    embeddings = []
    for chunk in chunks:
        try:
            embeddings.append(_embed(chunk))
        except Exception as e:
            print(f"⚠️ RAG: embed failed for '{chunk[:40]}': {e}")
            embeddings.append([])
    return {
        "hash": _file_hash(KNOWLEDGE_FILE),
        "chunks": chunks,
        "embeddings": embeddings,
    }


def _load_or_build_index() -> dict:
    current_hash = _file_hash(KNOWLEDGE_FILE)
    if not current_hash:
        return {"hash": "", "chunks": [], "embeddings": []}

    if os.path.exists(INDEX_FILE):
        try:
            with open(INDEX_FILE, encoding="utf-8") as f:
                index = json.load(f)
            if index.get("hash") == current_hash:
                return index
        except Exception:
            pass

    print("📚 RAG: Rebuilding knowledge index...")
    chunks = _parse_chunks(KNOWLEDGE_FILE)
    index = _build_index(chunks)
    try:
        with open(INDEX_FILE, "w", encoding="utf-8") as f:
            json.dump(index, f)
        print(f"📚 RAG: Indexed {len(chunks)} facts.")
    except Exception as e:
        print(f"⚠️ RAG: Could not save index: {e}")
    return index


def _get_index() -> dict:
    global _INDEX_CACHE
    with _CACHE_LOCK:
        if _INDEX_CACHE is None:
            _INDEX_CACHE = _load_or_build_index()
        else:
            current_hash = _file_hash(KNOWLEDGE_FILE)
            if current_hash != _INDEX_CACHE.get("hash", ""):
                _INDEX_CACHE = _load_or_build_index()
        return _INDEX_CACHE


def get_relevant_facts(query: str, top_k: int = TOP_K) -> str:
    """Return the top_k most relevant personal facts for the query, or empty string."""
    index = _get_index()
    chunks = index.get("chunks", [])
    embeddings = index.get("embeddings", [])

    if not chunks:
        return ""

    try:
        query_embedding = _embed(query)
    except Exception as e:
        print(f"⚠️ RAG: query embed failed: {e}")
        return ""

    scored = []
    for i, emb in enumerate(embeddings):
        if emb:
            score = _cosine_similarity(query_embedding, emb)
            scored.append((score, chunks[i]))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [chunk for score, chunk in scored[:top_k] if score > SIMILARITY_THRESHOLD]

    if not top:
        return ""

    return "Personal context: " + "; ".join(top) + "."


# Warm up index in background on import to avoid first-call latency
threading.Thread(target=lambda: get_relevant_facts("startup warmup"), daemon=True).start()
