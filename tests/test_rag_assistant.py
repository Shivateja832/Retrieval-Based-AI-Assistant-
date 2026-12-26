import gc
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rag_assistant.assistant import MaintenanceAssistant
from rag_assistant.chunking import split_into_chunks
from rag_assistant.openai_client import OpenAIClient
from rag_assistant.vector_store import MaintenanceVectorStore


class FakeEmbeddingClient:
    def embed(self, texts):
        return [[float(len(text)), 1.0] for text in texts]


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

    def generate(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return "Clean the filter according to the manual. [air_conditioner.md]"


class ChunkingTests(unittest.TestCase):
    def test_chunks_have_configured_overlap_and_complete_coverage(self):
        chunks = split_into_chunks("one two three four five six", chunk_words=4, overlap_words=2)
        self.assertEqual([chunk.text for chunk in chunks], ["one two three four", "three four five six"])

    def test_empty_document_has_no_chunks(self):
        self.assertEqual(split_into_chunks(" \n ", chunk_words=4, overlap_words=1), [])


class OpenAIClientTests(unittest.TestCase):
    @patch("rag_assistant.openai_client.OpenAI")
    def test_embeddings_are_returned_in_input_order(self, openai_constructor):
        client_instance = openai_constructor.return_value
        client_instance.embeddings.create.return_value.data = [
            SimpleNamespace(index=1, embedding=[2.0, 3.0]),
            SimpleNamespace(index=0, embedding=[1.0, 2.0]),
        ]
        client = OpenAIClient("test-key", "chat-model", "embedding-model")

        embeddings = client.embed(["first", "second"])

        self.assertEqual(embeddings, [[1.0, 2.0], [2.0, 3.0]])
        client_instance.embeddings.create.assert_called_once_with(
            model="embedding-model",
            input=["first", "second"],
        )

    @patch("rag_assistant.openai_client.OpenAI")
    def test_chat_response_is_trimmed(self, openai_constructor):
        client_instance = openai_constructor.return_value
        client_instance.chat.completions.create.return_value.choices = [
            SimpleNamespace(message=SimpleNamespace(content="  Grounded answer  "))
        ]
        client = OpenAIClient("test-key", "chat-model", "embedding-model")

        answer = client.generate("system", "user")

        self.assertEqual(answer, "Grounded answer")
        client_instance.chat.completions.create.assert_called_once()

    def test_empty_api_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            OpenAIClient(" ", "chat-model", "embedding-model")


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
        assistant = MaintenanceAssistant(store, llm, top_k=3, max_cosine_distance=0.65)

        response = assistant.answer("How do I restore airflow?")

        self.assertEqual(response.sources, matches)
        self.assertEqual(response.answer, "Clean the filter according to the manual. [air_conditioner.md]")
        self.assertIn("air_conditioner.md", llm.calls[0][1])
        self.assertEqual(store.last_query, ("How do I restore airflow?", 3, 0.65))

    def test_no_relevant_chunks_does_not_call_llm(self):
        llm = FakeLLM()
        assistant = MaintenanceAssistant(FakeVectorStore([]), llm, top_k=3, max_cosine_distance=0.65)

        response = assistant.answer("Question outside the knowledge base")

        self.assertEqual(response.sources, [])
        self.assertIn("does not provide enough information", response.answer)
        self.assertEqual(llm.calls, [])

    def test_empty_question_is_rejected(self):
        assistant = MaintenanceAssistant(FakeVectorStore([]), FakeLLM(), top_k=3, max_cosine_distance=0.65)
        with self.assertRaisesRegex(ValueError, "Enter a maintenance question"):
            assistant.answer("  ")


class VectorStoreTests(unittest.TestCase):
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
