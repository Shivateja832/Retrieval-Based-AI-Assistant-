from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str


def split_into_chunks(text: str, chunk_words: int, overlap_words: int) -> list[Chunk]:
    if chunk_words <= 0:
        raise ValueError("chunk_words must be greater than zero.")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must be non-negative and smaller than chunk_words.")

    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(Chunk(index=len(chunks), text=" ".join(words[start:end])))
        if end == len(words):
            break
        start = end - overlap_words
    return chunks
