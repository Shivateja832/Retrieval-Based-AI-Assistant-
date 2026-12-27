import gc
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from google.genai.types import ThinkingLevel

from evaluate_rag import score_evaluation_case
from rag_assistant.assistant import MaintenanceAssistant
from rag_assistant.chunking import split_into_chunks
from rag_assistant.gemini_client import GeminiClient
from rag_assistant.vector_store import MaintenanceVectorStore


class FakeEmbeddingClient:
    def embed(self, texts):
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, query):
        return [float(len(query)), 1.0]


class FakeVectorStore:
    def __init__(self, matches):
        self.matches = matches
        self.last_query = None

    def search(self, query, limit, max_cosine_distance):
        self.last_query = (query, limit, max_cosine_distance)
        return self.matches


class FakeLLM:
    def __init__(self):
        self.calls = []
        self.response = (
            '{"quotes":[{"source":"air_conditioner.md",'
            '"text":"Clean the filter according to the manual."}]}'
        )

    def generate(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return self.response


class ChunkingTests(unittest.TestCase):
    def test_chunks_have_configured_overlap_and_complete_coverage(self):
        chunks = split_into_chunks("one two three four five six", chunk_words=4, overlap_words=2)
        self.assertEqual([chunk.text for chunk in chunks], ["one two three four", "three four five six"])

    def test_empty_document_has_no_chunks(self):
        self.assertEqual(split_into_chunks(" \n ", chunk_words=4, overlap_words=1), [])


class GeminiClientTests(unittest.TestCase):
    @patch("rag_assistant.gemini_client.genai.Client")
    def test_document_embeddings_use_retrieval_document_task(self, gemini_constructor):
        client_instance = gemini_constructor.return_value
        client_instance.models.embed_content.return_value.embeddings = [
            SimpleNamespace(values=[1.0, 2.0]),
            SimpleNamespace(values=[2.0, 3.0]),
        ]
        client = GeminiClient(
            "test-key",
            "chat-model",
            "embedding-model",
            embedding_dimensions=2,
        )

        embeddings = client.embed(["first", "second"])

        self.assertEqual(embeddings, [[1.0, 2.0], [2.0, 3.0]])
        call = client_instance.models.embed_content.call_args.kwargs
        self.assertEqual(call["contents"], ["first", "second"])
        self.assertEqual(call["config"].task_type, "RETRIEVAL_DOCUMENT")
        self.assertEqual(call["config"].output_dimensionality, 2)

    @patch("rag_assistant.gemini_client.genai.Client")
    def test_query_embedding_uses_retrieval_query_task(self, gemini_constructor):
        client_instance = gemini_constructor.return_value
        client_instance.models.embed_content.return_value.embeddings = [
            SimpleNamespace(values=[1.0, 2.0]),
        ]
        client = GeminiClient(
            "test-key",
            "chat-model",
            "embedding-model",
            embedding_dimensions=2,
        )

        embedding = client.embed_query("query")

        self.assertEqual(embedding, [1.0, 2.0])
        self.assertEqual(
            client_instance.models.embed_content.call_args.kwargs["config"].task_type,
            "RETRIEVAL_QUERY",
        )

    @patch("rag_assistant.gemini_client.genai.Client")
    def test_chat_response_is_trimmed(self, gemini_constructor):
        client_instance = gemini_constructor.return_value
        client_instance.models.generate_content.return_value.text = "  Grounded answer  "
        client = GeminiClient("test-key", "chat-model", "embedding-model")

        answer = client.generate("system", "user")

        self.assertEqual(answer, "Grounded answer")
        call = client_instance.models.generate_content.call_args.kwargs
        self.assertEqual(call["contents"], "user")
        self.assertEqual(call["config"].system_instruction, "system")
        self.assertEqual(call["config"].response_mime_type, "application/json")
        self.assertEqual(call["config"].max_output_tokens, 512)
        self.assertEqual(call["config"].thinking_config.thinking_level, ThinkingLevel.LOW)

    @patch("rag_assistant.gemini_client.genai.Client")
    def test_invalid_embedding_count_is_rejected(self, gemini_constructor):
        gemini_constructor.return_value.models.embed_content.return_value.embeddings = []
        client = GeminiClient("test-key", "chat-model", "embedding-model")

        with self.assertRaisesRegex(ValueError, "invalid embedding response"):
            client.embed(["document"])

    @patch("rag_assistant.gemini_client.genai.Client")
    def test_embedding_dimension_mismatch_is_rejected(self, gemini_constructor):
        gemini_constructor.return_value.models.embed_content.return_value.embeddings = [
            SimpleNamespace(values=[1.0, 2.0]),
        ]
        client = GeminiClient(
            "test-key",
            "chat-model",
            "embedding-model",
            embedding_dimensions=3,
        )

        with self.assertRaisesRegex(ValueError, "invalid embedding response"):
            client.embed(["document"])

    def test_empty_api_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
            GeminiClient(" ", "chat-model", "embedding-model")


class AssistantTests(unittest.TestCase):
    def test_answer_uses_and_returns_retrieved_chunks(self):
        matches = [
            {
                "text": "Clean the filter according to the manual.",
                "source": "air_conditioner.md",
                "chunk_index": 0,
                "distance": 0.12,
            }
        ]
        store = FakeVectorStore(matches)
        llm = FakeLLM()
        assistant = MaintenanceAssistant(store, llm, top_k=3, max_cosine_distance=0.35)

        response = assistant.answer("How do I restore airflow?")

        self.assertEqual(response.sources, matches)
        self.assertEqual(response.answer, "Clean the filter according to the manual. [air_conditioner.md]")
        self.assertIn("air_conditioner.md", llm.calls[0][1])
        self.assertIn("verbatim", llm.calls[0][0])
        self.assertEqual(store.last_query, ("How do I restore airflow?", 3, 0.35))

    def test_answer_from_sources_uses_supplied_chunks_without_searching_again(self):
        matches = [
            {
                "text": "Clean the filter according to the manual.",
                "source": "air_conditioner.md",
                "chunk_index": 0,
                "distance": 0.12,
            }
        ]
        store = FakeVectorStore([])
        llm = FakeLLM()
        assistant = MaintenanceAssistant(store, llm, top_k=3, max_cosine_distance=0.35)

        response = assistant.answer_from_sources("How do I restore airflow?", matches)

        self.assertEqual(response.sources, matches)
        self.assertIsNone(store.last_query)
        self.assertIn("air_conditioner.md", llm.calls[0][1])

    def test_unverified_generated_claim_is_not_shown(self):
        source = {
            "text": "Clean the filter according to the manual.",
            "source": "air_conditioner.md",
            "chunk_index": 0,
            "distance": 0.12,
        }
        llm = FakeLLM()
        llm.response = (
            '{"quotes":[{"source":"air_conditioner.md",'
            '"text":"Replace the filter every month."}]}'
        )
        assistant = MaintenanceAssistant(
            FakeVectorStore([source]),
            llm,
            top_k=3,
            max_cosine_distance=0.35,
        )

        response = assistant.answer_from_sources("How often should I replace it?", [source])

        self.assertIn("could not verify", response.answer)
        self.assertNotIn("Replace the filter every month", response.answer)
        self.assertEqual(response.sources, [source])

    def test_malformed_model_output_is_not_shown(self):
        source = {
            "text": "Clean the filter according to the manual.",
            "source": "air_conditioner.md",
            "chunk_index": 0,
            "distance": 0.12,
        }
        llm = FakeLLM()
        llm.response = "Clean the filter every month."
        assistant = MaintenanceAssistant(
            FakeVectorStore([source]),
            llm,
            top_k=3,
            max_cosine_distance=0.35,
        )

        response = assistant.answer_from_sources("How often should I replace it?", [source])

        self.assertIn("No generated maintenance steps are shown", response.answer)
        self.assertNotIn("every month", response.answer)

    def test_no_relevant_chunks_does_not_call_llm(self):
        llm = FakeLLM()
        assistant = MaintenanceAssistant(FakeVectorStore([]), llm, top_k=3, max_cosine_distance=0.35)

        response = assistant.answer("Question outside the knowledge base")

        self.assertEqual(response.sources, [])
        self.assertIn("does not provide enough information", response.answer)
        self.assertEqual(llm.calls, [])

    def test_empty_question_is_rejected(self):
        assistant = MaintenanceAssistant(FakeVectorStore([]), FakeLLM(), top_k=3, max_cosine_distance=0.35)
        with self.assertRaisesRegex(ValueError, "Enter a maintenance question"):
            assistant.answer("  ")


class EvaluationTests(unittest.TestCase):
    def test_supported_answer_passes_source_citation_and_evidence_checks(self):
        case = {
            "expected_source": "air_conditioner.md",
            "required_answer_terms": ["cooling mode", "filter"],
        }

        result = score_evaluation_case(
            case,
            "Check cooling mode and the filter [air_conditioner.md].",
            ["air_conditioner.md"],
        )

        self.assertTrue(result["passed"])

    def test_wrong_source_or_missing_evidence_fails_evaluation(self):
        case = {
            "expected_source": "air_conditioner.md",
            "required_answer_terms": ["filter"],
        }

        result = score_evaluation_case(
            case,
            "Check the drain hose [washing_machine.md].",
            ["washing_machine.md"],
        )

        self.assertFalse(result["passed"])
        self.assertFalse(result["retrieval_passed"])
        self.assertFalse(result["citation_passed"])
        self.assertEqual(result["missing_terms"], ["filter"])

    def test_out_of_scope_answer_passes_only_when_it_abstains(self):
        case = {
            "expected_source": None,
            "required_answer_terms": ["does not provide enough information"],
        }

        result = score_evaluation_case(
            case,
            "The knowledge base does not provide enough information.",
            [],
        )
        self.assertTrue(result["passed"])

        result = score_evaluation_case(
            case,
            "The knowledge base does not provide enough information.",
            ["air_conditioner.md"],
        )
        self.assertFalse(result["passed"])


class VectorStoreTests(unittest.TestCase):
    def test_search_excludes_chunks_outside_distance_threshold(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = MaintenanceVectorStore(
                Path(temporary_directory) / "chroma",
                FakeEmbeddingClient(),
                4,
                1,
            )
            collection = store.collection
            store.collection = Mock()
            store.collection.query.return_value = {
                "documents": [["Relevant excerpt", "Unrelated excerpt"]],
                "metadatas": [
                    [
                        {"source": "air_conditioner.md", "chunk_index": 0},
                        {"source": "washing_machine.md", "chunk_index": 0},
                    ]
                ],
                "distances": [[0.269, 0.413]],
            }
            try:
                matches = store.search(
                    "air conditioner not cooling",
                    limit=4,
                    max_cosine_distance=0.35,
                )

                self.assertEqual(len(matches), 1)
                self.assertEqual(matches[0]["source"], "air_conditioner.md")
                self.assertEqual(matches[0]["text"], "Relevant excerpt")
            finally:
                store.collection = collection
                store.client.close()
                del store
                gc.collect()

    def test_sync_indexes_changed_documents_and_removes_deleted_chunks(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            docs = root / "docs"
            docs.mkdir()
            document = docs / "manual.md"
            document.write_text("filter airflow cleaning", encoding="utf-8")
            store = MaintenanceVectorStore(root / "chroma", FakeEmbeddingClient(), 4, 1)

            try:
                first_count = store.sync_documents(docs)
                second_count = store.sync_documents(docs)
                document.write_text("filter airflow cleaning safely", encoding="utf-8")
                third_count = store.sync_documents(docs)
                document.unlink()
                final_count = store.sync_documents(docs)

                self.assertEqual(first_count, 1)
                self.assertEqual(second_count, 1)
                self.assertEqual(third_count, 1)
                self.assertEqual(final_count, 0)
                self.assertEqual(store.collection.count(), 0)
            finally:
                store.client.close()
                del store
                gc.collect()


if __name__ == "__main__":
    unittest.main()
