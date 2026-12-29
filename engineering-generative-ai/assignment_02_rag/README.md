
# Assignment 2 — Grounding Conflict Detection with RAG

Engineering with Generative AI — WS 2026/27  
RPTU Kaiserslautern-Landau

## Overview

This project extends Assignment 1 with a Retrieval-Augmented
Generation (RAG) pipeline for identifying scientific disagreements
between pairs of research papers.

The experiments cover six full-text papers organized into three
medical imaging pairs:

- Pair 1: MRI brain tumor segmentation — Pereira vs. Gryska
- Pair 2: CT / 3D medical segmentation — Tang vs. Isensee
- Pair 3: PET/CT breast cancer radiomics — Lim vs. Gelardi

The pipeline retrieves evidence independently from both papers
and generates structured conflict explanations with citations.

## Project Structure

    assignment_02_rag/
    ├── papers/                # Six source PDFs
    ├── src/
    │   ├── ingest.py          # PDF extraction and chunking
    │   ├── index.py           # Embeddings and ChromaDB indexing
    │   ├── retrieve.py        # Dense retrieval
    │   ├── run_rag.py         # Evidence-grounded LLM generation
    │   └── evaluate.py        # Evaluation against gold labels
    ├── outputs/               # Chunks and experiment outputs
    ├── evaluation/            # Results and manual reviews
    ├── report.pdf             # Final two-page report
    └── README.md

## RAG Configuration

| Component | Configuration |
|---|---|
| PDF parser | PyMuPDF |
| Chunk size | 100 words |
| Chunk overlap | 20 words |
| Total chunks | 568 |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Embedding dimensions | 384 |
| Vector database | ChromaDB |
| Similarity | Cosine |
| Retrieval | Separate queries and metadata filters per paper |
| Generator | Qwen 3.8 27B via Groq API |
| Experiments | Top-3 vs. Top-5 passages per paper |

Each chunk preserves source-file identity, paper label, PDF page
number and heuristically extracted section metadata.

PDF page numbers refer to the PDF page order. Section labels
are automatically inferred and are not independently verified.

## Setup

Use Python 3.12 and a virtual environment.

Install dependencies:

    python -m pip install pymupdf chromadb sentence-transformers groq python-dotenv

A valid GROQ_API_KEY environment variable is required for the
generation stage. Never commit API keys or .env files.

The first indexing run downloads the embedding model from
Hugging Face.

## Running the Pipeline

Execute the following commands from the repository root.

### 1. Ingestion

    python assignment_02_rag/src/ingest.py

Reads all six PDFs and writes:

    assignment_02_rag/outputs/chunks.jsonl

### 2. Embedding and Indexing

    python assignment_02_rag/src/index.py

Generates document embeddings and creates a persistent
ChromaDB collection locally.

### 3. Retrieval

    python assignment_02_rag/src/retrieve.py --k 3
    python assignment_02_rag/src/retrieve.py --k 5

Outputs:

    outputs/retrieval_k3.json
    outputs/retrieval_k5.json

### 4. Grounded Conflict Detection

    python assignment_02_rag/src/run_rag.py --k 3
    python assignment_02_rag/src/run_rag.py --k 5

Outputs:

    outputs/rag_k3.json
    outputs/rag_k5.json

The generator returns the conflicting claim, conflict type
and an explanation containing source citations.

### 5. Evaluation

    python assignment_02_rag/src/evaluate.py

The evaluator compares predictions with the gold labels
stored in Assignment 1:

    assignment_01_prompting/gold_labels/

Generated evaluation files:

    evaluation/comparison.csv
    evaluation/citation_review.csv
    evaluation/retrieval_review.csv

Additional annotated CSV files contain manual assessments
of citation support and retrieved evidence.

## Results

Conflict-type agreement with the gold labels:

| Paper pair | Assignment 1 | RAG Top-3 | RAG Top-5 |
|---|---|---|---|
| MRI | Correct | Correct | Correct |
| CT | Correct | Correct | Incorrect |
| PET/CT | Incorrect | Incorrect | Incorrect |
| Total | 2/3 | 2/3 | 1/3 |

Assignment 1 baseline: Qwen with the Structured Prompt.

Citation review across both RAG configurations:

- 16 citations with valid source metadata
- 11 fully supported
- 4 partially supported
- 1 unsupported

Top-5 retrieved more directly relevant evidence for the MRI
replication failure. However, the additional context also
changed the CT classification from methodological_disagreement
to contradictory_results.

The results demonstrate that retrieving more passages does
not necessarily improve conflict classification.

The experiments were conducted on three pairs with one
generation per setting, so the results are exploratory.

The Assignment 1 generation used medium reasoning effort;
the completed RAG runs used disabled reasoning due to Groq
output-token limits. Therefore, differences between
assignments cannot be attributed exclusively to retrieval.

## Limitations

- High similarity does not guarantee scientifically relevant evidence.
- Some retrieved passages contain references or introductory text.
- Important numerical results and tables were sometimes missed.
- Citation identifiers were validated programmatically, but scientific
  citation support required manual review.
- Section labels are heuristically inferred.
- Larger retrieval depth may introduce distracting context.

## Report

See `report.pdf` for the experimental setup, comparisons,
citation evaluation, improvement experiment and discussion.

## AI Assistance

ChatGPT was used for implementation assistance, debugging,
research interpretation, evaluation support and documentation.
Experiments were executed locally using the Groq API.
