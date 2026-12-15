
import json

from types import SimpleNamespace
from unittest.mock import patch

from src.evaluation import evaluate_answer_quality
from src.error_handling import LLMRateLimitError


question = "What are embeddings?"

expected_answer = (
    "Embeddings are numerical representations of text."
)

generated_answer = (
    "Embeddings represent text numerically."
)

retrieved_chunks = [
    {
        "source": "embeddings_notes.txt",
        "text": "Embeddings are numerical representations of text."
    }
]


def mock_response(data):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(data)
                )
            )
        ]
    )


print("\n========== ANSWER QUALITY TEST ==========")


# Test 1: Valid evaluation response

with patch(
    "src.evaluation.create_completion",
    return_value=mock_response({
        "correctness": 1.0,
        "faithfulness": 1.0,
        "correctness_reason": "Answer matches expected meaning.",
        "faithfulness_reason": "All claims are supported."
    })
):
    result = evaluate_answer_quality(
        question,
        expected_answer,
        generated_answer,
        retrieved_chunks
    )

    assert result["status"] == "success"
    assert result["correctness"] == 1.0
    assert result["faithfulness"] == 1.0

    print("PASS: Valid evaluation response")


# Test 2: Invalid evaluation score

with patch(
    "src.evaluation.create_completion",
    return_value=mock_response({
        "correctness": 5.0,
        "faithfulness": 1.0
    })
):
    result = evaluate_answer_quality(
        question,
        expected_answer,
        generated_answer,
        retrieved_chunks
    )

    assert result["status"] == "error"
    assert result["correctness"] is None

    print("PASS: Invalid score rejected")


# Test 3: API failure

with patch(
    "src.evaluation.create_completion",
    side_effect=LLMRateLimitError("Rate limit exceeded.")
):
    result = evaluate_answer_quality(
        question,
        expected_answer,
        generated_answer,
        retrieved_chunks
    )

    assert result["status"] == "error"
    assert result["correctness"] is None
    assert result["faithfulness"] is None

    print("PASS: API failure handled")


print("\nALL TESTS PASSED")
print("=========================================")
