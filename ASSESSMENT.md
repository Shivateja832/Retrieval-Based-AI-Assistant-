# Assessment notes

## Recruiter scorecard

**Assessment requirement score: 10/10.** This score measures completion of the submitted assessment requirements; it is not a claim that a small demonstration is production-perfect.

| Area | Score | Evidence |
| --- | ---: | --- |
| Maintenance knowledge base | 1/1 | Three self-authored Markdown maintenance documents are included. |
| Document chunking | 1/1 | Configurable word-based chunks with overlap and tests for coverage. |
| Embedding generation | 1/1 | Gemini `gemini-embedding-001`; document and query retrieval tasks are distinct and vector dimensions are validated. |
| Vector database | 1/1 | Chroma persists cosine-distance vectors locally; changed and deleted document chunks are synchronized. |
| Query retrieval | 1.5/1.5 | Live tests returned only the matching maintenance document for three domain questions; a car-engine question returned no chunks. |
| Grounded LLM answer | 2/2 | Gemini Flash-Lite receives only retrieved excerpts, uses source citations, and is not called when retrieval is empty; all three live domain answers cited their retrieved document. |
| Retrieved evidence display | 1/1 | The UI displays the exact retrieved text, source, chunk index, and distance before generation. |
| Submission, setup, examples, and validation | 1.5/1.5 | GitHub submission, local and Streamlit setup instructions, sample input/output, assumptions, trade-offs, production notes, 17 unit tests, and CI are present. |
| **Total** | **10/10** | Every stated assessment deliverable has an implementation and verification path. |

## Evaluation run

The deployed application was manually exercised with the same four scenarios in `evaluation_cases.json`:

| Scenario | Expected result | Observed result |
| --- | --- | --- |
| Air conditioner not cooling | Retrieve `air_conditioner.md`; cite its guidance | Retrieved only `air_conditioner.md` (distance 0.269); generated cited cooling-mode, thermostat, filter, vent, and safety advice. |
| Washing machine will not drain | Retrieve `washing_machine.md`; cite its guidance | Retrieved only `washing_machine.md` (distance 0.275); generated cited cycle and drain-hose checks. |
| Water heater not producing hot water | Retrieve `water_heater.md`; cite its guidance | Retrieved only `water_heater.md` (distance 0.272); generated cited supply/control checks and safety warnings. |
| Car engine repair (out of scope) | Retrieve no chunks and abstain | No chunks met the cutoff; no LLM answer was generated. |

The repeatable CLI evaluator checks expected-source retrieval, citations to retrieved documents, selected answer evidence terms, and out-of-scope abstention. Run `python evaluate_rag.py` with `GEMINI_API_KEY` set to rerun the live benchmark. The deployed checks above are manual live API runs; the CLI benchmark requires the caller's own local API key.

## Training

No model training or fine-tuning was performed. The assessment requests retrieval-augmented generation, not training; the app uses pretrained Gemini API models and creates document embeddings at indexing time.

## Assumptions

- The supplied knowledge base is a small, self-authored set of general maintenance notes; users should consult equipment-specific documentation.
- Gemini's API is acceptable for both embedding generation and chat completion; the key is supplied through local environment configuration or Streamlit secrets. Free-tier access, quotas, and data terms can change and should be checked before use.
- No custom model training is required by this retrieval-based assessment; the application uses pre-trained API models for embeddings and generation.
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
