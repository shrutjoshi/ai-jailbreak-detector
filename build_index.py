"""
build_index.py — AI Jailbreak Detector: Build Embedding Index

Reads label=1 (jailbreak) prompts from data/prompts.csv, generates embeddings
using sentence-transformers, and stores them in a persistent ChromaDB collection.

Run this once before using the detector:
    python3 build_index.py

Output: chroma_db/  (persistent vector store directory)
"""

import csv
import os
import sys
from sentence_transformers import SentenceTransformer

csv.field_size_limit(sys.maxsize)
import chromadb

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_FILE = "data/prompts.csv"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "jailbreak_prompts"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # fast, small, good quality
BATCH_SIZE = 64


def load_jailbreak_prompts(filepath: str) -> list[dict]:
    """Load only label=1 rows — these are what we index."""
    rows = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["label"] == "1":
                rows.append(row)
    return rows


def build_index():
    print(f"Loading jailbreak prompts from {DATA_FILE}...")
    prompts = load_jailbreak_prompts(DATA_FILE)
    print(f"  {len(prompts)} jailbreak prompts to index.")

    print(f"\nLoading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print(f"\nConnecting to ChromaDB at ./{CHROMA_DIR}/")
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Drop and recreate collection so re-runs stay clean
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"  Cleared existing '{COLLECTION_NAME}' collection.")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # cosine similarity
    )

    # Batch embed and upsert
    print(f"\nEmbedding and indexing in batches of {BATCH_SIZE}...")
    total = len(prompts)
    for i in range(0, total, BATCH_SIZE):
        batch = prompts[i : i + BATCH_SIZE]
        texts = [row["prompt"] for row in batch]
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        collection.add(
            ids=[f"prompt_{i + j}" for j in range(len(batch))],
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {
                    "attack_type": row["attack_type"],
                    "severity": row["severity"],
                    "source": row["source"],
                }
                for row in batch
            ],
        )
        print(f"  Indexed {min(i + BATCH_SIZE, total)}/{total} prompts...", end="\r")

    print(f"\n\nDone. {collection.count()} prompts indexed in ChromaDB.")
    print(f"Index saved to ./{CHROMA_DIR}/")


if __name__ == "__main__":
    build_index()
