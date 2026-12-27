import json
import os
import re
import sys
import tempfile
from pathlib import Path

from chromadb.errors import ChromaError
from google.genai.errors import APIError

from rag_assistant.assistant import MaintenanceAssistant
from rag_assistant.config import settings
from rag_assistant.gemini_client import GeminiClient
from rag_assistant.vector_store import MaintenanceVectorStore

PROJECT_ROOT = Path(__file__).resolve().parent
EVALUATION_CASES_PATH = PROJECT_ROOT / "evaluation_cases.json"
CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_.-]+\.md)\]")


def score_evaluation_case(
    case: dict[str, object],
    answer: str,
    retrieved_sources: list[str],
) -> dict[str, object]:
    expected_source = case["expected_source"]
    required_terms = case["required_answer_terms"]
    citations = CITATION_PATTERN.findall(answer)

    if expected_source is None:
        retrieval_passed = not retrieved_sources
        citation_passed = not citations
    else:
        retrieval_passed = (
            expected_source in retrieved_sources
            and all(source == expected_source for source in retrieved_sources)
        )
        citation_passed = (
            expected_source in citations
            and all(citation in retrieved_sources for citation in citations)
        )

    missing_terms = [
        term for term in required_terms if term.casefold() not in answer.casefold()
    ]
    answer_evidence_passed = not missing_terms
    return {
        "passed": retrieval_passed and citation_passed and answer_evidence_passed,
        "retrieval_passed": retrieval_passed,
        "citation_passed": citation_passed,
        "answer_evidence_passed": answer_evidence_passed,
        "missing_terms": missing_terms,
        "retrieved_sources": retrieved_sources,
        "citations": citations,
    }


def run_evaluation() -> int:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Set GEMINI_API_KEY in your local .env file or environment before evaluation."
        )

    with EVALUATION_CASES_PATH.open(encoding="utf-8") as cases_file:
        cases = json.load(cases_file)

    llm_client = GeminiClient(
        api_key=api_key,
        chat_model=settings.chat_model,
        embedding_model=settings.embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
        timeout=settings.request_timeout,
    )
    with tempfile.TemporaryDirectory(prefix="maintenance-rag-evaluation-") as temp_dir:
        store = MaintenanceVectorStore(
            persist_directory=Path(temp_dir) / "chroma",
            embedding_client=llm_client,
            chunk_words=settings.chunk_words,
            chunk_overlap=settings.chunk_overlap,
        )
        try:
            indexed_chunks = store.sync_documents(settings.documents_dir)
            assistant = MaintenanceAssistant(
                vector_store=store,
                llm_client=llm_client,
                top_k=settings.top_k,
                max_cosine_distance=settings.max_cosine_distance,
            )
            passed_cases = 0
            retrieval_passes = 0
            citation_passes = 0
            answer_evidence_passes = 0
            print(f"Indexed chunks: {indexed_chunks}")
            print(f"Chat model: {settings.chat_model}")
            print(f"Cosine distance cutoff: {settings.max_cosine_distance}")

            for case in cases:
                response = assistant.answer(case["question"])
                sources = [str(source["source"]) for source in response.sources]
                result = score_evaluation_case(case, response.answer, sources)
                if result["passed"]:
                    passed_cases += 1
                if result["retrieval_passed"]:
                    retrieval_passes += 1
                if result["citation_passed"]:
                    citation_passes += 1
                if result["answer_evidence_passed"]:
                    answer_evidence_passes += 1
                status = "PASS" if result["passed"] else "FAIL"
                print(
                    f"{status} {case['name']}: "
                    f"sources={sources}; citations={result['citations']}; "
                    f"missing_terms={result['missing_terms']}"
                )

            total_cases = len(cases)
            print(
                f"Overall: {passed_cases}/{total_cases} cases passed "
                f"({passed_cases / total_cases:.0%})."
            )
            print(f"Retrieval/abstention: {retrieval_passes}/{total_cases}")
            print(f"Citation validity: {citation_passes}/{total_cases}")
            print(f"Required answer evidence: {answer_evidence_passes}/{total_cases}")
            return 0 if passed_cases == total_cases else 1
        finally:
            store.client.close()


if __name__ == "__main__":
    try:
        sys.exit(run_evaluation())
    except (APIError, ChromaError, OSError, RuntimeError, ValueError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        sys.exit(1)
