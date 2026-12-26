# Assessment notes

## Assumptions

- The supplied knowledge base is a small, self-authored set of general maintenance notes; users should consult equipment-specific documentation.
- A locally running Ollama service is acceptable for both embedding generation and chat completion.
- The app is a single-user demonstration, and Markdown files in `knowledge_base/` are the source of truth.

## Trade-offs

- Local models avoid sending queries or maintenance documents to a hosted API, but require local compute and model downloads.
- Chroma is persistent and straightforward to run locally; a managed vector service would better support multiple application instances and larger corpora.
- Word-based chunking with overlap is easy to inspect and tune, but does not preserve semantic or Markdown section boundaries.
- A cosine-distance cutoff can suppress irrelevant results, but needs calibration for the selected embedding model and corpus.
- The prompt constrains generation and the UI exposes evidence, but an LLM can still produce unsupported claims; the result must not replace professional safety advice.

## Production improvements

- Add ingestion validation, document provenance/versioning, and richer parsing for PDFs and manuals.
- Evaluate retrieval quality and tune chunk sizes, top-k, and thresholds on a representative, reviewed query set.
- Add authentication, rate limiting, structured observability, and operational health checks.
- Add model/version governance, response-grounding evaluation, and escalation policies for hazardous or unsupported topics.
- Use a production-grade managed vector store and service deployment strategy if multi-user scale or high availability is required.
