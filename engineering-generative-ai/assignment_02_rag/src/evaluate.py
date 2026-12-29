
"""
Assignment 2 - RAG Evaluation

Compare RAG predictions against Assignment 1 gold labels.
Prepare citation and retrieved-evidence reviews for manual checking.

Run:
    python assignment_02_rag/src/evaluate.py
"""

import csv
import json
import re
from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT = Path(__file__).resolve().parents[1]
ASSIGNMENT_1 = PROJECT.parent / "assignment_01_prompting"

OUTPUTS = PROJECT / "outputs"
EVALUATION = PROJECT / "evaluation"

EVALUATION.mkdir(parents=True, exist_ok=True)


# Baseline results from the final Assignment 1 report:
# Qwen + Structured Prompt.

A1_BASELINE = {
    "pair1": ("Yes", "4/5"),
    "pair2": ("Yes", "4/5"),
    "pair3": ("No", "3/5"),
}


CITATION_PATTERN = re.compile(
    r"\[Paper ([AB]), PDF p\. (\d+), "
    r"chunk (pair[123]_[AB]_\d{4})\]"
)


# --------------------------------------------------
# Read JSON files
# --------------------------------------------------

def load_json(path):
    """Read a JSON file and check that it exists."""

    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}")

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def get_gold_field(data, name):
    """Read a field from a gold-label JSON."""

    if isinstance(data, dict):

        if name in data:
            return data[name]

        for container in (
            "gold_label",
            "reference_answer",
            "reference"
        ):
            nested = data.get(container)

            if isinstance(nested, dict) and name in nested:
                return nested[name]

    return None


def readable(value):
    """Convert gold evidence to readable text."""

    if value is None:
        return "NOT PROVIDED IN GOLD LABEL"

    if isinstance(value, str):
        return value

    return json.dumps(value, ensure_ascii=False)


# --------------------------------------------------
# Save CSV without losing manual review decisions
# --------------------------------------------------

def save_csv_preserve_manual(
    path,
    rows,
    key_fields,
    manual_fields
):
    """Preserve manually entered review fields on reruns."""

    previous = {}

    if path.exists():

        with path.open(
            encoding="utf-8-sig",
            newline=""
        ) as file:

            for row in csv.DictReader(file):

                key = tuple(
                    row.get(field, "")
                    for field in key_fields
                )

                previous[key] = row

    for row in rows:

        key = tuple(
            str(row.get(field, ""))
            for field in key_fields
        )

        old = previous.get(key, {})

        for field in manual_fields:
            row[field] = old.get(field, "")

    if not rows:
        raise ValueError(f"No results for {path.name}")

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def main():

    comparison_rows = []
    citation_rows = []
    retrieval_rows = []

    for k in (3, 5):

        rag = load_json(
            OUTPUTS / f"rag_k{k}.json"
        )

        retrieved = load_json(
            OUTPUTS / f"retrieval_k{k}.json"
        )

        for number in (1, 2, 3):

            pair = f"pair{number}"

            gold = load_json(
                ASSIGNMENT_1
                / "gold_labels"
                / f"mahdiyeh-pair{number}.json"
            )

            gold_type = get_gold_field(
                gold,
                "conflict_type"
            )

            if not isinstance(gold_type, str):
                raise ValueError(
                    f"Cannot find conflict_type in {pair}. "
                    f"Available fields: {list(gold)}"
                )

            answer = rag["pairs"][pair]["answer"]

            passages_by_id = {}

            # --------------------------------------
            # Inspect retrieved evidence
            # --------------------------------------

            for paper in ("A", "B"):

                gold_evidence = readable(
                    get_gold_field(
                        gold,
                        f"evidence_{paper.lower()}"
                    )
                )

                passages = retrieved["pairs"][pair][paper][
                    "passages"
                ]

                for passage in passages:

                    chunk_id = passage["chunk_id"]

                    passages_by_id[chunk_id] = passage

                    retrieval_rows.append({
                        "pair": pair,
                        "k": k,
                        "paper": paper,
                        "rank": passage["rank"],
                        "chunk_id": chunk_id,
                        "pdf_page": passage["page_number"],
                        "similarity": passage["similarity"],
                        "gold_evidence": gold_evidence,
                        "retrieved_text": passage["text"],
                        "matches_gold_evidence_manual": "",
                        "review_notes_manual": ""
                    })

            # --------------------------------------
            # Inspect citations
            # --------------------------------------

            explanation = answer["explanation"]

            matches = list(
                CITATION_PATTERN.finditer(explanation)
            )

            valid_count = 0

            for index, match in enumerate(
                matches,
                start=1
            ):

                paper, page, chunk_id = match.groups()

                passage = passages_by_id.get(chunk_id)

                valid = (
                    passage is not None
                    and passage["paper"] == paper
                    and int(passage["page_number"]) == int(page)
                    and passage["pair_id"] == pair
                )

                valid_count += int(valid)

                citation_rows.append({
                    "pair": pair,
                    "k": k,
                    "citation_number": index,
                    "citation": match.group(0),
                    "claim_context": explanation[
                        max(0, match.start() - 450):
                        match.start()
                    ].strip(),
                    "source_metadata_matches": (
                        "Yes" if valid else "No"
                    ),
                    "retrieved_text": (
                        passage["text"]
                        if passage
                        else "MISSING SOURCE"
                    ),
                    "supports_claim_manual": "",
                    "review_notes_manual": ""
                })

            # --------------------------------------
            # Compare conflict type with gold label
            # --------------------------------------

            type_correct = (
                answer["conflict_type"] == gold_type
            )

            baseline_match, baseline_score = (
                A1_BASELINE[pair]
            )

            citation_like_count = explanation.count(
                "[Paper "
            )

            comparison_rows.append({
                "pair": pair,
                "k": k,
                "gold_type": gold_type,
                "assignment1_qwen_structured_type_match":
                    baseline_match,
                "assignment1_qwen_structured_explanation_score":
                    baseline_score,
                "rag_type": answer["conflict_type"],
                "rag_type_match": (
                    "Yes" if type_correct else "No"
                ),
                "citation_count": len(matches),
                "citation_metadata_valid": valid_count,
                "unparsed_citation_like": (
                    citation_like_count - len(matches)
                ),
                "conflicting_claim": answer[
                    "conflicting_claim"
                ],
                "claim_correct_manual": "",
                "all_citations_support_claims_manual": "",
                "evidence_a_found_manual": "",
                "evidence_b_found_manual": "",
                "analysis_notes_manual": ""
            })

            print(
                f"{pair} Top-{k}: "
                f"Gold={gold_type} | "
                f"RAG={answer['conflict_type']} | "
                f"Type match={type_correct} | "
                f"Citation sources={valid_count}/{len(matches)}"
            )

    # ----------------------------------------------
    # Save evaluation files
    # ----------------------------------------------

    save_csv_preserve_manual(
        EVALUATION / "comparison.csv",
        comparison_rows,
        ["pair", "k"],
        [
            "claim_correct_manual",
            "all_citations_support_claims_manual",
            "evidence_a_found_manual",
            "evidence_b_found_manual",
            "analysis_notes_manual"
        ]
    )

    save_csv_preserve_manual(
        EVALUATION / "citation_review.csv",
        citation_rows,
        ["pair", "k", "citation_number", "citation"],
        [
            "supports_claim_manual",
            "review_notes_manual"
        ]
    )

    save_csv_preserve_manual(
        EVALUATION / "retrieval_review.csv",
        retrieval_rows,
        ["pair", "k", "paper", "chunk_id"],
        [
            "matches_gold_evidence_manual",
            "review_notes_manual"
        ]
    )

    print("\nEvaluation tables created.")
    print("IMPORTANT: Citation support requires manual review.")
    print("Check retrieved evidence against the original PDFs.")


if __name__ == "__main__":
    main()
