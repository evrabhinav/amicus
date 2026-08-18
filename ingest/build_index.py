"""
Phase 2: embed the parsed corpus and store it in Chroma.

The embedding model is chosen, not defaulted. Measured against this corpus:
    all-MiniLM-L6-v2   256 tokens -> 121 of 541 chunks truncated (22%)
    bge-small-en-v1.5  512 tokens ->  28 of 541 chunks truncated (5%)
Both output 384 dimensions, so the larger window costs nothing downstream.

Truncation degrades FINDABILITY, not the answer: Chroma stores the full text
and returns it intact, so a retrieved article always reaches the LLM whole.
The count is reported at build time rather than left silent, because a filter
you cannot audit is a bug you cannot see.
"""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STORE = DATA / "chroma"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION = "constitutions"

# bge models document an optional instruction prefix for the QUERY side. Measured
# on the 10-question probe set it makes things slightly WORSE for this corpus
# (MRR 0.808 with, 0.856 without; top-1 7/10 with, 8/10 without), so it is off.
# Kept here rather than deleted because the sample is only 10 questions; re-check
# against the full evaluation set in Phase 5 before treating this as settled.
QUERY_PREFIX = ""


def load_records():
    records = []
    for name in ("india.json", "us.json"):
        records.extend(json.loads((DATA / name).read_text(encoding="utf-8")))
    return records


FIELDS = ("country", "type", "number", "section", "clause", "title", "title_source")


def record_id(r):
    """Stable, unique, and readable, so a bad chunk can be found by eye."""
    return "-".join(p for p in (r["country"], r["type"], r["number"],
                                r["section"], r.get("clause", "")) if p)


def build():
    records = load_records()
    model = SentenceTransformer(MODEL_NAME)
    limit = model.max_seq_length

    ids = [record_id(r) for r in records]
    if len(set(ids)) != len(ids):
        raise AssertionError("record ids are not unique")

    texts = [r["text"] for r in records]
    lengths = [len(model.tokenizer.encode(t)) for t in texts]
    truncated = [(i, n) for i, n in zip(ids, lengths) if n > limit]
    print(f"records          : {len(records)}")
    print(f"model            : {MODEL_NAME}  ({limit} tokens, "
          f"{model.get_sentence_embedding_dimension()} dims)")
    print(f"truncated chunks : {len(truncated)}  "
          f"({len(truncated) * 100 // len(records)}% of corpus)")
    for i, n in sorted(truncated, key=lambda x: -x[1])[:5]:
        print(f"      {i:<26} {n:>5} tokens")

    print("\nembedding...")
    vectors = model.encode(texts, normalize_embeddings=True,
                           batch_size=32, show_progress_bar=False)

    STORE.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(STORE))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION,
        metadata={"hnsw:space": "cosine"},   # vectors are normalised above
    )
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=[v.tolist() for v in vectors],
        metadatas=[{k: r.get(k, "") for k in FIELDS} for r in records],
    )
    print(f"stored {collection.count()} records in {STORE}")
    return collection


def get_collection():
    client = chromadb.PersistentClient(path=str(STORE))
    return client.get_collection(COLLECTION)


def search(question, n=3, where=None, model=None):
    model = model or SentenceTransformer(MODEL_NAME)
    vector = model.encode(QUERY_PREFIX + question, normalize_embeddings=True)
    return get_collection().query(
        query_embeddings=[vector.tolist()], n_results=n, where=where
    )


def cite(m, mark_editorial=True):
    """Build the citation from metadata, never from model output.

    A trailing * marks a title written for this project rather than taken from
    the source document. The provision text itself is always from the source.
    """
    out = f"{m['country']}, {m['type']}"
    if m["number"]:
        out += f" {m['number']}"
    if m["section"]:
        out += f", Section {m['section']}"
    if m.get("clause"):
        out += f", Clause {m['clause']}"
    if m.get("title"):
        star = "*" if (mark_editorial and m.get("title_source") == "editorial") else ""
        out += f" ({m['title']}{star})"
    return out


if __name__ == "__main__":
    build()

    model = SentenceTransformer(MODEL_NAME)
    checks = [
        ("What protects freedom of speech?", None),
        ("What protects freedom of speech?", {"country": "India"}),
        ("Who has the power to declare war?", None),
        ("What is the right to education?", None),
    ]
    for question, where in checks:
        res = search(question, n=3, where=where, model=model)
        tag = f"  [filter: {where}]" if where else ""
        print(f"\nQ: {question}{tag}")
        for meta, dist, doc in zip(res["metadatas"][0], res["distances"][0],
                                   res["documents"][0]):
            print(f"   {1 - dist:.3f}  {cite(meta):<30} | {doc[:58]}...")
