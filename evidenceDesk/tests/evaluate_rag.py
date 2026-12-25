import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from src.rag_pipeline import answer_question, EVIDENCE_DISTANCE_THRESHOLD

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

    accepted_chunks = [chunk for chunk in retrieval_results
                       if chunk["distance"] <= EVIDENCE_DISTANCE_THRESHOLD]
    filtered_precision = retrieval_precision(
        accepted_chunks, test_case["relevant_sources"]
    )
    filtered_recall = retrieval_recall(
        accepted_chunks, test_case["relevant_sources"]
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
        "raw_retrieval_precision": precision,
        "raw_retrieval_recall": recall,
        "filtered_retrieval_precision": filtered_precision,
        "filtered_retrieval_recall": filtered_recall,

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

    temporary_path = output_path.with_suffix(".json.tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_path.replace(output_path)
    return output_path


def run_evaluation(limit=None, resume=None):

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

    if resume is not None:
        resume = Path(resume).resolve()
        if not resume.is_file():
            raise FileNotFoundError(resume)
        with resume.open(encoding="utf-8") as file:
            saved = json.load(file)
        if not isinstance(saved, list):
            raise ValueError("Checkpoint must contain a list.")
        expected = {case["id"]: case for case in dataset}
        seen = set()
        for row in saved:
            case = expected.get(row["id"])
            if case is None or row["id"] in seen:
                raise ValueError("Unexpected or duplicate checkpoint ID.")
            seen.add(row["id"])
            for old, new in (
                ("question", "question"),
                ("expected_answer", "expected_answer"),
                ("expected_sources", "relevant_sources"),
                ("expected_answerable", "answerable"),
                ("category", "category"),
            ):
                if row.get(old) != case[new]:
                    raise ValueError(f"Dataset changed for {row['id']}.")
            if row.get("status") in ("success", "insufficient_evidence") and row.get("evaluation_status") in ("success", "not_applicable"):
                results.append(row)
        filename = resume
        print(f"Resuming: {len(results)} completed questions preserved.")

    completed_ids = {row["id"] for row in results}
    order = {case["id"]: i for i, case in enumerate(dataset)}

    print("\n========== EVIDENCEDESK EVALUATION ==========")
    print(f"Total questions: {len(dataset)}")

    for index, test_case in enumerate(dataset, start=1):

        if test_case["id"] in completed_ids:
            continue

        print("\n" + "=" * 60)

        print(
            f"[{index}/{len(dataset)}] "
            f"{test_case['question']}"
        )

        result = evaluate_question(test_case)

        results.append(result)
        results.sort(key=lambda row: order[row["id"]])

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

    parser.add_argument("--resume", type=Path, default=None)

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be greater than zero.")

    run_evaluation(limit=args.limit, resume=args.resume)
