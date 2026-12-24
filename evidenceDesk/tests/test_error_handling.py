
import pytest
import httpx

from types import SimpleNamespace
from unittest.mock import Mock

from groq import (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    APIStatusError,
)

from src import llm
from src import evidence_checker
from src import rag_pipeline

from src.error_handling import (
    LLMRateLimitError,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMTimeoutError,
    LLMRequestError,
    LLMServiceError,
    EvidenceCheckError,
)


# ==========================================
# TEST HELPERS
# ==========================================

REQUEST = httpx.Request(
    "POST",
    "https://api.groq.com/openai/v1/chat/completions"
)

MESSAGES = [
    {"role": "user", "content": "Test question"}
]

CHUNKS = [
    {
        "source": "test_document.txt",
        "text": "Embeddings are numerical representations of text.",
        "distance": 0.0,
    }
]


def mock_response(content):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content)
            )
        ]
    )


def http_response(status_code):
    return httpx.Response(
        status_code,
        request=REQUEST
    )


# ==========================================
# 1. AUTHENTICATION TEST
# ==========================================

def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(LLMAuthenticationError):
        llm.get_groq_client()


# ==========================================
# 2. API FAILURE TESTS
# ==========================================

@pytest.mark.parametrize(
    "api_error, expected_error",
    [
        pytest.param(
            RateLimitError(
                "Rate limit exceeded",
                response=http_response(429),
                body=None,
            ),
            LLMRateLimitError,
            id="rate_limit",
        ),
        pytest.param(
            APITimeoutError(request=REQUEST),
            LLMTimeoutError,
            id="timeout",
        ),
        pytest.param(
            APIConnectionError(request=REQUEST),
            LLMConnectionError,
            id="connection_failure",
        ),
        pytest.param(
            AuthenticationError(
                "Invalid API key",
                response=http_response(401),
                body=None,
            ),
            LLMAuthenticationError,
            id="authentication_failure",
        ),
        pytest.param(
            BadRequestError(
                "Bad request",
                response=http_response(400),
                body=None,
            ),
            LLMRequestError,
            id="bad_request",
        ),
        pytest.param(
            APIStatusError(
                "Internal server error",
                response=http_response(500),
                body=None,
            ),
            LLMServiceError,
            id="server_error",
        ),
    ],
)
def test_api_failures(
    monkeypatch,
    api_error,
    expected_error
):
    client = Mock()

    client.chat.completions.create.side_effect = api_error

    monkeypatch.setattr(
        llm,
        "get_groq_client",
        lambda: client
    )

    with pytest.raises(expected_error):
        llm.create_completion(MESSAGES)

    client.chat.completions.create.assert_called_once()


# ==========================================
# 3. EMPTY LLM RESPONSE TESTS
# ==========================================

def test_empty_choices(monkeypatch):
    monkeypatch.setattr(
        llm,
        "create_completion",
        lambda **kwargs: SimpleNamespace(choices=[])
    )

    with pytest.raises(LLMServiceError):
        llm.generate_answer("Test prompt")


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_answer(monkeypatch, content):
    monkeypatch.setattr(
        llm,
        "create_completion",
        lambda **kwargs: mock_response(content)
    )

    with pytest.raises(LLMServiceError):
        llm.generate_answer("Test prompt")


# ==========================================
# 4. MALFORMED EVIDENCE RESPONSE TESTS
# ==========================================

@pytest.mark.parametrize(
    "content",
    [
        "This is not JSON",
        '{"is_sufficient": true',
        "[]",
        "null",
        "{}",
        '{"is_sufficient": "yes"}',
        '{"is_sufficient": 1}',
        "",
        None,
    ],
)
def test_malformed_evidence_response(
    monkeypatch,
    content
):
    monkeypatch.setattr(
        evidence_checker,
        "create_completion",
        lambda **kwargs: mock_response(content)
    )

    with pytest.raises(EvidenceCheckError):
        evidence_checker.check_evidence(
            "What are embeddings?",
            CHUNKS
        )


def test_empty_evidence_choices(monkeypatch):
    monkeypatch.setattr(
        evidence_checker,
        "create_completion",
        lambda **kwargs: SimpleNamespace(choices=[])
    )

    with pytest.raises(EvidenceCheckError):
        evidence_checker.check_evidence(
            "What are embeddings?",
            CHUNKS
        )


# ==========================================
# 5. PIPELINE ERROR HANDLING TESTS
# ==========================================

@pytest.mark.parametrize(
    "error_class",
    [
        LLMRateLimitError,
        LLMTimeoutError,
        LLMConnectionError,
        LLMAuthenticationError,
        LLMRequestError,
        LLMServiceError,
        EvidenceCheckError,
    ],
)
@pytest.mark.parametrize(
    "failure_stage",
    ["evidence_check", "answer_generation"]
)
def test_pipeline_handles_errors(
    monkeypatch,
    error_class,
    failure_stage
):
    monkeypatch.setattr(
        rag_pipeline,
        "search_documents",
        lambda *args, **kwargs: CHUNKS
    )

    monkeypatch.setattr(
        rag_pipeline,
        "EVIDENCE_DISTANCE_THRESHOLD",
        1.0
    )

    monkeypatch.setattr(
        rag_pipeline,
        "build_prompt",
        lambda *args, **kwargs: "Test prompt"
    )

    def raise_error(*args, **kwargs):
        raise error_class("Simulated failure")

    if failure_stage == "evidence_check":
        monkeypatch.setattr(
            rag_pipeline,
            "check_evidence",
            raise_error
        )
    else:
        monkeypatch.setattr(
            rag_pipeline,
            "check_evidence",
            lambda *args, **kwargs: {
                "is_sufficient": True,
                "reason": "Evidence is sufficient."
            }
        )

        monkeypatch.setattr(
            rag_pipeline,
            "generate_answer",
            raise_error
        )

    result = rag_pipeline.answer_question(
        "What are embeddings?"
    )

    assert result["status"] == "error"
    assert result["error_type"] == error_class.__name__
    assert result["citations"] == []
    assert result["sources"] == []
    assert result["retrieved_chunks"] == []
    assert result["evidence_sufficient"] is None
    assert result["answer"]


# ==========================================
# 6. SUCCESSFUL RESPONSE TESTS
# ==========================================

def test_successful_completion(monkeypatch):
    client = Mock()
    response = mock_response("Test answer")

    client.chat.completions.create.return_value = response

    monkeypatch.setattr(
        llm,
        "get_groq_client",
        lambda: client
    )

    assert llm.create_completion(MESSAGES) is response


def test_successful_answer(monkeypatch):
    monkeypatch.setattr(
        llm,
        "create_completion",
        lambda **kwargs: mock_response(
            "  Embeddings represent text numerically.  "
        )
    )

    answer = llm.generate_answer("Test prompt")

    assert answer == "Embeddings represent text numerically."


@pytest.mark.parametrize("decision", [True, False])
def test_valid_evidence_response(monkeypatch, decision):
    import json

    content = json.dumps({
        "is_sufficient": decision,
        "reason": "Test explanation."
    })

    monkeypatch.setattr(
        evidence_checker,
        "create_completion",
        lambda **kwargs: mock_response(content)
    )

    result = evidence_checker.check_evidence(
        "What are embeddings?",
        CHUNKS
    )

    assert result["is_sufficient"] is decision
    assert result["reason"] == "Test explanation."
