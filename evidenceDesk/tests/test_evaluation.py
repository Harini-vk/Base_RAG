
from src.evaluation import (
    retrieval_precision,
    retrieval_recall,
    evaluate_evidence,
    evaluate_citations
)


retrieved_chunks = [
    {"source": "embeddings_notes.txt"},
    {"source": "sample.txt"}
]

relevant_sources = ["embeddings_notes.txt"]


precision = retrieval_precision(
    retrieved_chunks,
    relevant_sources
)

recall = retrieval_recall(
    retrieved_chunks,
    relevant_sources
)

print("\n========== EVALUATION METRICS ==========")

print("Retrieval Precision:", precision)
print("Retrieval Recall:", recall)

assert precision == 0.5
assert recall == 1.0

assert retrieval_precision([], relevant_sources) == 0.0
assert retrieval_recall([], relevant_sources) == 0.0

assert retrieval_precision(retrieved_chunks, []) is None
assert retrieval_recall(retrieved_chunks, []) is None

print("PASS: Retrieval metrics")

assert evaluate_evidence(True, True) is True
assert evaluate_evidence(False, False) is True
assert evaluate_evidence(True, False) is False
assert evaluate_evidence(False, True) is False
assert evaluate_evidence(True, None) is None

print("PASS: Evidence evaluation")

assert evaluate_citations({
    "status": "insufficient_evidence"
}) is None

assert evaluate_citations({
    "status": "success",
    "citations": [],
    "retrieved_chunks": []
}) is False

print("PASS: Citation evaluation edge cases")

print("\nALL TESTS PASSED")
print("========================================")
