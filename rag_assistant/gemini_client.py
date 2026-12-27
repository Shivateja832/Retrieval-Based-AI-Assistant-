from google import genai
from google.genai import types


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        chat_model: str,
        embedding_model: str,
        embedding_dimensions: int = 768,
        timeout: int = 120,
    ) -> None:
        if not api_key.strip():
            raise ValueError("GEMINI_API_KEY must not be empty.")
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.embedding_id = f"{embedding_model}:{embedding_dimensions}"
        self.embedding_dimensions = embedding_dimensions
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout * 1000),
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, query: str) -> list[float]:
        embeddings = self._embed([query], task_type="RETRIEVAL_QUERY")
        if len(embeddings) != 1:
            raise ValueError("Gemini did not return one query embedding.")
        return embeddings[0]

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.models.embed_content(
            model=self.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.embedding_dimensions,
            ),
        )
        embeddings = [
            embedding.values
            for embedding in response.embeddings or []
        ]
        if (
            len(embeddings) != len(texts)
            or any(
                not embedding
                or len(embedding) != self.embedding_dimensions
                or any(not isinstance(value, (int, float)) for value in embedding)
                for embedding in embeddings
            )
        ):
            raise ValueError("Gemini returned an invalid embedding response.")
        return embeddings

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.chat_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0,
                response_mime_type="application/json",
                max_output_tokens=512,
                thinking_config=types.ThinkingConfig(thinking_level="low"),
            ),
        )
        content = response.text
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Gemini returned an empty or invalid chat response.")
        return content.strip()
