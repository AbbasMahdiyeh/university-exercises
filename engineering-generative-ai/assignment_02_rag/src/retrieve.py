
"""
Assignment 2 - RAG
Dense retrieval from scientific papers.

Retrieves relevant evidence separately from Paper A and
Paper B for each of the three scientific paper pairs.

Run:
    python retrieve.py --k 3
    python retrieve.py --k 5
"""

import argparse
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATABASE_DIR = PROJECT_DIR / "outputs" / "chroma_db"
OUTPUT_DIR = PROJECT_DIR / "outputs"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "scientific_papers"

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant "
    "passages: "
)


# --------------------------------------------------
# Retrieval questions
# --------------------------------------------------

# These questions describe the research topics.
# They do not contain the gold-label conflict answers.

QUESTIONS = {
    "pair1": {
        "A": (
            "What model architecture, preprocessing, "
            "datasets, experimental methods, and results "
            "are reported for brain tumor segmentation "
            "using convolutional neural networks in MRI?"
        ),
        "B": (
            "What reproduction and replication experiments, "
            "preprocessing steps, methods, evaluation "
            "results, and limitations are reported for "
            "brain tumor MRI segmentation?"
        ),
    },

    "pair2": {
        "A": (
            "What self-supervised pre-training methods, "
            "datasets, architectures, and experimental "
            "results are reported for Swin Transformers "
            "in 3D medical image analysis?"
        ),
        "B": (
            "How are convolutional neural networks and "
            "transformer models evaluated in rigorous "
            "3D medical image segmentation experiments? "
            "What datasets, baselines, and results "
            "are reported?"
        ),
    },

    "pair3": {
        "A": (
            "What PET radiomics methods, patient cohorts, "
            "features, external validation procedures, "
            "and results are reported for predicting "
            "pathologic complete response after "
            "neoadjuvant chemotherapy in breast cancer?"
        ),
        "B": (
            "What PET radiomics features, patient cohorts, "
            "prediction methods, performance results, "
            "and limitations are reported for "
            "breast cancer treatment response?"
        ),
    },
}


# --------------------------------------------------
# Load the vector database
# --------------------------------------------------

def load_collection():
    """Connect to the previously created ChromaDB index."""

    if not DATABASE_DIR.exists():
        raise FileNotFoundError(
            "Vector database not found. Run index.py first."
        )

    client = chromadb.PersistentClient(
        path=str(DATABASE_DIR)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("Connected to ChromaDB.")
    print("Stored chunks:", collection.count())

    if collection.count() == 0:
        raise ValueError("The vector database is empty.")

    return collection


# --------------------------------------------------
# Load embedding model
# --------------------------------------------------

def load_model():
    """Use the same embedding model as in index.py."""

    print("Loading embedding model...")

    return SentenceTransformer(MODEL_NAME)


# --------------------------------------------------
# Retrieve evidence
# --------------------------------------------------

def retrieve_passages(
    collection,
    model,
    question,
    pair_id,
    paper_label,
    k
):
    """Retrieve top-k passages from one specific paper."""

    # Encode the question using the same model
    # used to build the document embeddings.

    query_text = QUERY_INSTRUCTION + question

    query_embedding = model.encode(
        query_text,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # Restrict the search to one paper.
    # This prevents Paper A from replacing Paper B.

    paper_filter = {
        "$and": [
            {"pair_id": {"$eq": pair_id}},
            {"paper": {"$eq": paper_label}}
        ]
    }

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=k,
        where=paper_filter,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    retrieved = []

    for rank, (chunk_id, text, metadata, distance) in enumerate(
        zip(ids, documents, metadatas, distances),
        start=1
    ):

        if text is None or metadata is None:
            raise ValueError(
                f"Missing text or metadata for {chunk_id}"
            )

        # Cosine distance: lower means more similar.
        # Similarity = 1 - cosine distance.

        similarity = 1.0 - float(distance)

        passage = {
            "rank": rank,
            "chunk_id": chunk_id,
            "pair_id": pair_id,
            "paper": paper_label,
            "source_file": metadata["source_file"],
            "page_number": metadata["page_number"],
            "section": metadata["section"],
            "section_verified": metadata.get(
                "section_verified", False
            ),
            "similarity": round(similarity, 4),
            "text": text
        }

        retrieved.append(passage)

    return retrieved


# --------------------------------------------------
# Run retrieval for all three pairs
# --------------------------------------------------

def run_retrieval(k):
    """Retrieve evidence from all six papers."""

    collection = load_collection()
    model = load_model()

    all_results = {
        "retrieval_method": "Dense Retrieval",
        "embedding_model": MODEL_NAME,
        "top_k_per_paper": k,
        "pairs": {}
    }

    for pair_id, paper_questions in QUESTIONS.items():

        print(f"\n{'=' * 50}")
        print(f"Processing {pair_id}")
        print("=" * 50)

        pair_results = {}

        for paper_label in ("A", "B"):

            question = paper_questions[paper_label]

            passages = retrieve_passages(
                collection=collection,
                model=model,
                question=question,
                pair_id=pair_id,
                paper_label=paper_label,
                k=k
            )

            if len(passages) != k:
                raise RuntimeError(
                    f"Expected {k} passages for "
                    f"{pair_id} Paper {paper_label}, "
                    f"but received {len(passages)}."
                )

            pair_results[paper_label] = {
                "query": question,
                "passages": passages
            }

            print(f"\nPaper {paper_label}:")

            for passage in passages:

                print(
                    f"  Rank {passage['rank']} | "
                    f"Page {passage['page_number']} | "
                    f"Similarity {passage['similarity']:.4f}"
                )

                print(
                    "  Chunk:",
                    passage["chunk_id"]
                )

                preview = passage["text"][:150]
                print("  Text:", preview, "...\n")

        all_results["pairs"][pair_id] = pair_results

    # Save the full retrieved passages for evaluation.

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        OUTPUT_DIR / f"retrieval_k{k}.json"
    )

    with output_file.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nRetrieval completed.")
    print("Results saved to:", output_file)


# --------------------------------------------------
# Command line interface
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Retrieve scientific evidence."
    )

    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of passages to retrieve per paper."
    )

    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1.")

    run_retrieval(args.k)


if __name__ == "__main__":
    main()
