# Assessment notes

## Assumptions

- The assessment requests a small maintenance knowledge base. The three self-authored appliance documents intentionally meet that scope; they are general guidance, not model-specific service instructions.
- Gemini supplies embeddings and answer-excerpt selection. Credentials are provided through local environment configuration or Streamlit secrets.
- The application is a single-user demonstration, and Markdown files in `knowledge_base/` are the source of truth.

## Trade-offs

- Answers are extractive: the model selects verbatim passages, the application verifies each passage against retrieved text, and citations are added from source metadata. This favors verifiable wording over free-form synthesis.
- Retrieval relevance depends on the indexed documents, embedding model, and cosine-distance cutoff. The default cutoff is `0.35` and should be reassessed if those inputs change.
- Chroma is persistent and straightforward locally; Streamlit deployments can rebuild the index from the committed Markdown documents.
- Gemini is a managed service, so API access, quotas, and data terms are governed by Google and the configured account.
- Word-based chunking with overlap is easy to inspect, but does not preserve semantic or Markdown section boundaries.

## Production improvements

The following are optional extensions for a larger, multi-user deployment and are outside the stated assessment requirements:

- Add authentication, per-user rate limits, structured monitoring, and operational health checks.
- Add document provenance/versioning and richer parsing if the knowledge base expands beyond Markdown notes.
- Use managed vector storage and configure service capacity or a provider fallback if production availability requirements demand it.
- Recalibrate retrieval against a reviewed query set when the corpus or embedding model changes.
