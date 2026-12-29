
"""
Assignment 2 - RAG
Embedding and vector indexing.

Reads the chunks created by ingest.py,
generates dense embeddings, and stores them
with source metadata in a persistent ChromaDB collection.
"""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from chromadb.api.types import Metadata

# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
CHUNKS_FILE = PROJECT_DIR / "outputs" / "chunks.jsonl"
DATABASE_DIR = PROJECT_DIR / "outputs" / "chroma_db"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "scientific_papers"
BATCH_SIZE = 32


# --------------------------------------------------
# Load extracted chunks
# --------------------------------------------------

def load_chunks():
    """Load and validate chunks from the ingestion stage."""

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_FILE}"
        )

    chunks = []

    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    if not chunks:
        raise ValueError("No chunks found.")

    required_fields = {
        "chunk_id",
        "pair_id",
        "paper",
        "source_file",
        "page_number",
        "section",
        "text",
    }

    for chunk in chunks:
        missing = required_fields - set(chunk)

        if missing:
            raise ValueError(
                f"Chunk {chunk.get('chunk_id')} "
                f"is missing fields: {missing}"
            )

    expected_papers = {
        ("pair1", "A"),
        ("pair1", "B"),
        ("pair2", "A"),
        ("pair2", "B"),
        ("pair3", "A"),
        ("pair3", "B"),
    }

    actual_papers = {
        (chunk["pair_id"], chunk["paper"])
        for chunk in chunks
    }

    if actual_papers != expected_papers:
        raise ValueError(
            "The chunk file must contain all six papers."
        )

    ids = [chunk["chunk_id"] for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    print(f"Loaded {len(chunks)} chunks from six papers.")

    return chunks


# --------------------------------------------------
# Load embedding model
# --------------------------------------------------

def load_embedding_model():
    """Load the embedding model used for indexing."""

    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print(
        "Embedding dimensions:",
        model.get_sentence_embedding_dimension()
    )

    print("Maximum sequence length:", model.max_seq_length)

    return model


# --------------------------------------------------
# Validate chunk length
# --------------------------------------------------

def validate_token_lengths(chunks, model):
    """Ensure no chunk is silently truncated by the model."""

    token_lengths = [
        len(
            model.tokenizer.encode(
                chunk["text"],
                add_special_tokens=True,
                truncation=False
            )
        )
        for chunk in chunks
    ]

    longest = max(token_lengths)

    print("Longest chunk (tokens):", longest)

    if longest > model.max_seq_length:
        oversized = sum(
            length > model.max_seq_length
            for length in token_lengths
        )

        raise ValueError(
            f"{oversized} chunks exceed the embedding "
            f"model's {model.max_seq_length}-token limit. "
            "Reduce CHUNK_SIZE in ingest.py, rerun "
            "ingestion, and then rebuild the index."
        )


# --------------------------------------------------
# Generate embeddings
# --------------------------------------------------

def generate_embeddings(chunks, model):
    """Convert all chunk texts to normalized dense vectors."""

    texts = [chunk["text"] for chunk in chunks]

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    print("Embedding matrix shape:", embeddings.shape)

    return embeddings


# --------------------------------------------------
# Build ChromaDB collection
# --------------------------------------------------

def build_index(chunks, embeddings):
    """Create a fresh persistent vector index."""

    DATABASE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(DATABASE_DIR)
    )

    existing_collections = set(client.list_collections())

    # Rebuild only this assignment's collection.
    # This avoids keeping stale chunks from earlier runs.
    if COLLECTION_NAME in existing_collections:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
        metadata={
            "embedding_model": MODEL_NAME
        }
    )

    print("Saving embeddings to ChromaDB...")

    for start in range(0, len(chunks), BATCH_SIZE):

        end = start + BATCH_SIZE

        batch_chunks = chunks[start:end]
        batch_embeddings = embeddings[start:end]

        ids = [
            chunk["chunk_id"]
            for chunk in batch_chunks
        ]

        documents = [
            chunk["text"]
            for chunk in batch_chunks
        ]

        metadatas: list[Metadata] = [
            {
                "pair_id": chunk["pair_id"],
                "paper": chunk["paper"],
                "source_file": chunk["source_file"],
                "page_number": chunk["page_number"],
                "section": chunk["section"],
                "section_verified": chunk.get(
                    "section_verified", False
                )
            }
            for chunk in batch_chunks
        ]

        collection.add(
            ids=ids,
            documents=documents,
            embeddings=batch_embeddings.tolist(),
            metadatas=metadatas
        )

    total = collection.count()

    if total != len(chunks):
        raise RuntimeError(
            f"Index count mismatch: {total} != {len(chunks)}"
        )

    print("\nIndexing completed successfully.")
    print("Collection:", COLLECTION_NAME)
    print("Stored chunks:", total)
    print("Database location:", DATABASE_DIR)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    chunks = load_chunks()

    model = load_embedding_model()

    validate_token_lengths(chunks, model)

    embeddings = generate_embeddings(chunks, model)

    build_index(chunks, embeddings)


if __name__ == "__main__":
    main()
