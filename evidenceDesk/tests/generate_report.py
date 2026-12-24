import argparse
import csv
import json

from pathlib import Path
from statistics import mean, median


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"
DATASET_PATH = PROJECT_ROOT / "data" / "evaluation_dataset.json"


# 1. Load evaluation results
def load_results(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        results = json.load(file)

    if not isinstance(results, list) or not results:
        raise ValueError("Evaluation results must be a non-empty list.")

    return results


# 2. Calculate numerical metrics
def calculate_average(results, metric):

    values = [
        result[metric]
        for result in results
        if result.get(metric) is not None
    ]

    return {
        "value": round(mean(values), 4) if values else None,
        "sample_count": len(values)
    }


# 3. Calculate boolean accuracy
def calculate_accuracy(results, metric):

    values = [
        result[metric]
        for result in results
        if isinstance(result.get(metric), bool)
    ]

    correct = sum(values)

    return {
        "value": round(correct / len(values), 4) if values else None,
        "correct": correct,
        "sample_count": len(values)
    }


# 4. Generate aggregated metrics
def generate_metrics(results):

    latencies = [
        result["latency_seconds"]
        for result in results
        if result.get("latency_seconds") is not None
    ]

    answerable = [
        result for result in results
        if result.get("expected_answerable") is True
    ]

    unanswerable = [
        result for result in results
        if result.get("expected_answerable") is False
    ]

    return {
        "total_questions": len(results),

        "answerable_questions": len(answerable),

        "unanswerable_questions": len(unanswerable),

        "successful_answers": sum(
            result.get("status") == "success"
            for result in results
        ),

        "abstained_questions": sum(
            result.get("status") == "insufficient_evidence"
            for result in results
        ),

        "pipeline_errors": sum(
            result.get("status") == "error"
            for result in results
        ),

        "evaluation_errors": sum(
            result.get("evaluation_status") == "error"
            for result in results
        ),

        "retrieval_precision": calculate_average(
            results, "retrieval_precision"
        ),

        "retrieval_recall": calculate_average(
            results, "retrieval_recall"
        ),

        "evidence_accuracy": calculate_accuracy(
            results, "evidence_correct"
        ),

        "citation_validity": calculate_accuracy(
            results, "citation_valid"
        ),

        "answer_correctness": calculate_average(
            results, "correctness"
        ),

        "faithfulness": calculate_average(
            results, "faithfulness"
        ),

        "abstention_accuracy": calculate_accuracy(
            unanswerable, "abstention_correct"
        ),

        "answerable_acceptance_rate": {
            "value": round(
                sum(r.get("status") == "success" for r in answerable)
                / len(answerable), 4
            ) if answerable else None,
            "sample_count": len(answerable)
        },

        "latency": {
            "average_seconds": round(mean(latencies), 3)
            if latencies else None,

            "median_seconds": round(median(latencies), 3)
            if latencies else None,

            "minimum_seconds": min(latencies)
            if latencies else None,

            "maximum_seconds": max(latencies)
            if latencies else None,

            "sample_count": len(latencies)
        }
    }


# 5. Generate category-wise metrics
def generate_category_metrics(results):

    categories = sorted({
        result.get("category", "unknown")
        for result in results
    })

    return {
        category: generate_metrics([
            result for result in results
            if result.get("category", "unknown") == category
        ])
        for category in categories
    }


# 6. Identify failures and retrieval weaknesses
def identify_failures(results):

    failures = []

    for result in results:

        reasons = []

        if result.get("status") == "error":
            reasons.append("Pipeline error")

        if result.get("evaluation_status") == "error":
            reasons.append("Evaluation error")

        if result.get("evidence_correct") is False:
            reasons.append("Incorrect evidence decision")

        if result.get("citation_valid") is False:
            reasons.append("Invalid citations")

        if result.get("abstention_correct") is False:
            reasons.append("Incorrect abstention")

        for metric in [
            "retrieval_precision",
            "retrieval_recall",
            "correctness",
            "faithfulness"
        ]:
            value = result.get(metric)

            if value is not None and value < 1.0:
                reasons.append(f"{metric}: {value}")

        if reasons:
            failures.append({
                "id": result["id"],
                "question": result["question"],
                "category": result.get("category"),
                "status": result.get("status"),
                "reasons": reasons
            })

    return failures


# 7. Verify evaluation coverage
def check_coverage(results):

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    expected_ids = {item["id"] for item in dataset}
    actual_ids = {item["id"] for item in results}

    return {
        "expected_questions": len(expected_ids),
        "evaluated_questions": len(actual_ids),
        "missing_ids": sorted(expected_ids - actual_ids),
        "unexpected_ids": sorted(actual_ids - expected_ids),
        "duplicate_count": len(results) - len(actual_ids),
        "complete": (
            expected_ids == actual_ids
            and len(results) == len(actual_ids)
        )
    }


# 8. Save JSON report
def save_json_report(report, output_path):

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)


# 9. Export question-wise CSV
def save_csv_report(results, output_path):

    fieldnames = list(dict.fromkeys(
        key
        for result in results
        for key in result
    ))

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)


# 10. Format percentages
def format_percentage(metric):

    value = metric["value"]

    if value is None:
        return "N/A"

    return f"{value * 100:.2f}%"


# 11. Generate Markdown summary
def save_markdown_report(report, output_path):

    metrics = report["overall_metrics"]
    coverage = report["coverage"]

    lines = [
        "# EvidenceDesk Evaluation Report",
        "",
        f"Source: {report['source_file']}",
        "",
        f"- Questions evaluated: {metrics['total_questions']}",
        f"- Complete evaluation: {coverage['complete']}",
        f"- Pipeline errors: {metrics['pipeline_errors']}",
        f"- Evaluation errors: {metrics['evaluation_errors']}",
        "",
        "## Overall Performance",
        "",
        "| Metric | Score | Samples |",
        "|---|---:|---:|"
    ]

    metric_names = [
        "retrieval_precision",
        "retrieval_recall",
        "evidence_accuracy",
        "citation_validity",
        "answer_correctness",
        "faithfulness",
        "abstention_accuracy",
        "answerable_acceptance_rate"
    ]

    for name in metric_names:

        metric = metrics[name]
        label = name.replace("_", " ").title()

        lines.append(
            f"| {label} | "
            f"{format_percentage(metric)} | "
            f"{metric['sample_count']} |"
        )

    lines.extend([
        "",
        "## Latency",
        "",
        f"- Average: {metrics['latency']['average_seconds']} seconds",
        f"- Median: {metrics['latency']['median_seconds']} seconds",
        "",
        "## Failures and Improvement Opportunities",
        ""
    ])

    if not report["failure_analysis"]:
        lines.append("No issues identified by the recorded metrics.")

    for failure in report["failure_analysis"]:

        lines.append(
            f"### {failure['id']} — {failure['question']}"
        )

        for reason in failure["reasons"]:
            lines.append(f"- {reason}")

        lines.append("")

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# 12. Main report generation
def generate_report(file_path):

    results = load_results(file_path)

    report = {
        "source_file": file_path.name,
        "coverage": check_coverage(results),
        "overall_metrics": generate_metrics(results),
        "category_metrics": generate_category_metrics(results),
        "failure_analysis": identify_failures(results)
    }

    output_dir = REPORT_DIR / f"{file_path.stem}_report"
    output_dir.mkdir(parents=True, exist_ok=True)

    save_json_report(
        report,
        output_dir / "evaluation_report.json"
    )

    save_csv_report(
        results,
        output_dir / "evaluation_results.csv"
    )

    save_markdown_report(
        report,
        output_dir / "evaluation_summary.md"
    )

    print("\n========== EVIDENCEDESK REPORT ==========")

    metrics = report["overall_metrics"]

    print(f"Questions evaluated: {metrics['total_questions']}")
    print(f"Complete evaluation: {report['coverage']['complete']}")

    for name, value in metrics.items():

        if isinstance(value, dict) and "value" in value:

            label = name.replace("_", " ").title()

            print(
                f"{label}: {format_percentage(value)} "
                f"(n={value['sample_count']})"
            )

    print(f"Average latency: {metrics['latency']['average_seconds']}s")
    print(f"Pipeline errors: {metrics['pipeline_errors']}")
    print(f"Evaluation errors: {metrics['evaluation_errors']}")
    print(f"Questions flagged: {len(report['failure_analysis'])}")

    print(f"\nReports saved to: {output_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate EvidenceDesk evaluation reports."
    )

    parser.add_argument(
        "file",
        type=Path,
        help="Path to the evaluation results JSON file."
    )

    args = parser.parse_args()

    generate_report(args.file)