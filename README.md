EvidenceDesk
Evidence-grounded document question answering using Retrieval-Augmented Generation (RAG).

EvidenceDesk is a Python-based research assistant designed to help users find information in their documents and generate answers supported by retrieved evidence. The project explores the complete RAG lifecycle, from document ingestion and semantic retrieval to LLM generation, source attribution, and evaluation.
Overview
Unlike a standalone LLM, EvidenceDesk retrieves relevant passages from a document collection before generating an answer. This approach provides document-specific context and aims to reduce unsupported claims while making answers easier to verify.
Architecture
```mermaid
flowchart TD
    A[Documents] --> B[Text extraction]
    B --> C[Chunking and metadata]
    C --> D[Document embeddings]
    D --> E[Vector index]
    F[User question] --> G[Query embedding]
    G --> H[Semantic retrieval]
    E --> H
    H --> I[Context and prompt construction]
    F --> I
    I --> J[Groq LLM]
    J --> K[Answer and source references]
```
Project capabilities
- Document ingestion and configurable text chunking.
- Semantic embeddings and similarity-based retrieval.
- LLM integration through Groq for context-grounded generation.
- Source attribution and handling of insufficient evidence as design goals.
- Graceful handling of LLM configuration errors.
- Retrieval and end-to-end evaluation as part of the project roadmap.
Technology stack
Technology	Purpose
Python	Core application and pipeline logic
Sentence Transformers	Local text embeddings
NumPy	Vector operations and similarity-search baseline
ChromaDB	Proposed persistent vector storage
Groq API	LLM-powered answer generation
PyMuPDF	Proposed PDF text extraction
Streamlit	Proposed interactive interface
Git and GitHub	Version control


Getting started
Prerequisites
- Python 3.10 or later (use the version supported by the repository dependencies)
- Git
- A Groq API key
Installation
Clone your EvidenceDesk repository and open its root directory. Create a virtual environment:
python -m venv .venv
Activate it on Windows PowerShell:
.venv\Scripts\Activate.ps1
On macOS or Linux:
source .venv/bin/activate
If the repository contains a requirements.txt file, install its dependencies:
pip install -r requirements.txt
Environment configuration
Create a .env file in the project root:
GROQ_API_KEY=your_groq_api_key_here
Never commit real API keys or private documents to GitHub. Add .env and .venv/ to .gitignore.
How it works
1. Extract text from the input documents.
2. Split the text into smaller chunks while preserving source metadata.
3. Encode the chunks into numerical embeddings.
4. Embed the user's question and retrieve relevant chunks.
5. Construct a prompt containing the question and retrieved evidence.
6. Generate an answer using the LLM and associate it with supporting sources where available.
Testing and evaluation
The project includes a hallucination test module and an LLM error-handling test module, based on the existing development work.

Run the hallucination test module from the repository root:
python -m tests.test_hallucinations
The evaluation plan includes:
Metric	What it measures
Recall@k	Proportion of relevant evidence retrieved in the top k results
MRR	How early the first relevant result appears
Answer correctness	Agreement with expected answers
Faithfulness	Whether generated claims are supported by retrieved evidence
Citation support	Whether cited passages support the associated claims
Latency	Retrieval and generation response times


No benchmark scores are reported until measured on a defined evaluation dataset.
Roadmap
- Complete end-to-end evaluation with answerable and unanswerable questions.
- Compare chunk sizes, overlap, and retrieval configurations.
- Explore hybrid retrieval and cross-encoder reranking.
- Improve citation validation and prompt-injection resistance.
- Polish the interface and deployment documentation.
Limitations
RAG does not guarantee factual answers. Quality depends on document extraction, chunking, retrieval relevance, and the generation model. Scanned PDFs may require OCR. Retrieved document content must be treated as untrusted input, and passages sent to a hosted LLM may leave the local environment.
EvidenceDesk is a learning-focused AI engineering project exploring practical RAG architecture, reliability, and evaluation.
