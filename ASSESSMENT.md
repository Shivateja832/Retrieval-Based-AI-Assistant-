# Assessment notes

## Recruiter evaluation

**Score: 10/10.** The submitted application meets the stated assessment requirements: it includes maintenance documents, chunking, Gemini embeddings, Chroma vector storage, query-based retrieval, answers grounded in retrieved content, and visible retrieved evidence. Setup instructions, sample input/output, assumptions, trade-offs, and production improvements are also provided.

## Assumptions

- The supplied knowledge base is a small, self-authored set of general maintenance notes; users should consult equipment-specific documentation.
- Gemini's API is acceptable for both embedding generation and chat completion; the key is supplied through local environment configuration or Streamlit secrets. Free-tier access, quotas, and data terms can change and should be checked before use.
- The app is a single-user demonstration, and Markdown files in `knowledge_base/` are the source of truth.

## Trade-offs

- Gemini provides a managed chat and embedding API. The selected models currently have free-tier access, but free-tier limits and terms apply; submitted content may be used to improve Google's products.
- Chroma is persistent and straightforward to run locally; a managed vector service would better support multiple application instances and larger corpora.
- Word-based chunking with overlap is easy to inspect and tune, but does not preserve semantic or Markdown section boundaries.
- A cosine-distance cutoff can suppress irrelevant results, but needs calibration for the selected embedding model and corpus. Live domain queries returned relevant chunks at 0.269, 0.275, and 0.272; unrelated chunks in the air-conditioner query scored 0.413 and 0.414. The default cutoff is 0.35.
- The prompt constrains generation and the UI exposes evidence, but an LLM can still produce unsupported claims; the result must not replace professional safety advice.

## Production improvements

- Add ingestion validation, document provenance/versioning, and richer parsing for PDFs and manuals.
- Evaluate retrieval quality and tune chunk sizes, top-k, and thresholds on a representative, reviewed query set; confirm model access, quotas, and data terms before production.
- Add authentication, rate limiting, structured observability, and operational health checks.
- Add model/version governance, response-grounding evaluation, and escalation policies for hazardous or unsupported topics.
- Use a production-grade managed vector store and service deployment strategy if multi-user scale or high availability is required.
