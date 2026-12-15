
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from src.rag_pipeline import answer_question

from src.evaluation import (
    retrieval_precision,
    retrieval_recall,
    evaluate_evidence,
    evaluate_citations,
    evaluate_answer_quality
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation_dataset.json"
)

REPORT_DIR = PROJECT_ROOT / "reports"


def load_dataset():
    """Load the evaluation dataset."""

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_question(test_case):
    """Evaluate a single question."""

    question = test_case["question"]

    start_time = time.perf_counter()

    result = answer_question(question)

    latency = time.perf_counter() - start_time

    status = result.get("status")

    retrieval_results = result.get(
        "retrieval_results", []
    )

    retrieved_chunks = result.get(
        "retrieved_chunks", []
    )

    expected_answerable = test_case["answerable"]

    actual_answerable = result.get(
        "evidence_sufficient"
    )

    precision = retrieval_precision(
        retrieval_results,
        test_case["relevant_sources"]
    )

    recall = retrieval_recall(
        retrieval_results,
        test_case["relevant_sources"]
    )

    evidence_correct = evaluate_evidence(
        expected_answerable,
        actual_answerable
    )

    citation_valid = evaluate_citations(result)

    quality = {
        "correctness": None,
        "faithfulness": None,
        "correctness_reason": None,
        "faithfulness_reason": None,
        "status": "not_applicable",
        "error": None
    }

    # Evaluate successfully generated answers
    # for answerable questions.

    if expected_answerable and status == "success":

        quality = evaluate_answer_quality(
            question=question,
            expected_answer=test_case["expected_answer"],
            generated_answer=result["answer"],
            retrieved_chunks=retrieved_chunks
        )

    # Check whether unsupported questions
    # were correctly rejected.

    abstention_correct = None

    if not expected_answerable and status != "error":

        abstention_correct = (
            status == "insufficient_evidence"
        )

    return {
        "id": test_case["id"],
        "question": question,
        "category": test_case["category"],

        "expected_answer": test_case["expected_answer"],
        "generated_answer": result.get("answer"),

        "expected_answerable": expected_answerable,
        "actual_answerable": actual_answerable,

        "expected_sources": test_case["relevant_sources"],
        "retrieved_sources": list(dict.fromkeys(
            chunk["source"]
            for chunk in retrieval_results
            if chunk.get("source")
        )),

        "retrieval_precision": precision,
        "retrieval_recall": recall,

        "evidence_correct": evidence_correct,
        "citation_valid": citation_valid,
        "abstention_correct": abstention_correct,

        "correctness": quality["correctness"],
        "faithfulness": quality["faithfulness"],

        "correctness_reason": quality["correctness_reason"],
        "faithfulness_reason": quality["faithfulness_reason"],

        "latency_seconds": round(latency, 3),

        "status": status,
        "error": result.get("error"),

        "evaluation_status": quality["status"],
        "evaluation_error": quality["error"]
    }


def save_results(results, filename):
    """Save evaluation results."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = REPORT_DIR / filename

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    return output_path


def run_evaluation(limit=None):

    dataset = load_dataset()

    if limit is not None:
        dataset = dataset[:limit]

    results = []

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = (
        f"evaluation_results_{timestamp}.json"
        if limit is None
        else f"evaluation_results_limit_{limit}_{timestamp}.json"
    )

    print("\n========== EVIDENCEDESK EVALUATION ==========")
    print(f"Total questions: {len(dataset)}")

    for index, test_case in enumerate(dataset, start=1):

        print("\n" + "=" * 60)

        print(
            f"[{index}/{len(dataset)}] "
            f"{test_case['question']}"
        )

        result = evaluate_question(test_case)

        results.append(result)

        # Save after every question.
        save_results(results, filename)

        print("Status:", result["status"])

        print(
            "Retrieval Precision:",
            result["retrieval_precision"]
        )

        print(
            "Retrieval Recall:",
            result["retrieval_recall"]
        )

        print(
            "Evidence Correct:",
            result["evidence_correct"]
        )

        print(
            "Citation Valid:",
            result["citation_valid"]
        )

        print(
            "Correctness:",
            result["correctness"]
        )

        print(
            "Faithfulness:",
            result["faithfulness"]
        )

        print(
            "Abstention Correct:",
            result["abstention_correct"]
        )

        print(
            "Latency:",
            result["latency_seconds"],
            "seconds"
        )

        if result["error"]:
            print("Pipeline Error:", result["error"])

        if result["evaluation_error"]:
            print(
                "Evaluation Error:",
                result["evaluation_error"]
            )

        # Stop on service errors to avoid repeated
        # unsuccessful API requests.

        if (
            result["status"] == "error"
            or result["evaluation_status"] == "error"
        ):
            print("\nStopping evaluation due to an error.")
            break

    output_path = save_results(results, filename)

    print("\n========== EVALUATION FINISHED ==========")
    print("Questions processed:", len(results))
    print("Results saved to:", output_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of evaluation questions."
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be greater than zero.")

    run_evaluation(limit=args.limit)
