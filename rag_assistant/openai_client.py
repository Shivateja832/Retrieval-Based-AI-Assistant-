from openai import OpenAI


class OpenAIClient:
    def __init__(
        self,
        api_key: str,
        chat_model: str,
        embedding_model: str,
        timeout: int = 120,
    ) -> None:
        if not api_key.strip():
            raise ValueError("OPENAI_API_KEY must not be empty.")
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.client = OpenAI(api_key=api_key, timeout=timeout)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=texts,
        )
        embeddings = [
            item.embedding
            for item in sorted(response.data, key=lambda item: item.index)
        ]
        if (
            len(embeddings) != len(texts)
            or any(
                not embedding
                or any(not isinstance(value, (int, float)) for value in embedding)
                for embedding in embeddings
            )
        ):
            raise ValueError("OpenAI returned an invalid embedding response.")
        return embeddings

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        content = response.choices[0].message.content if response.choices else None
        if not isinstance(content, str) or not content.strip():
            raise ValueError("OpenAI returned an empty or invalid chat response.")
        return content.strip()
