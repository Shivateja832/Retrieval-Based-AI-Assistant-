# Maintenance RAG Assistant

A small, local-first retrieval-augmented assistant for maintenance questions. It chunks the included maintenance documents, creates embeddings with Ollama, stores vectors in a persistent Chroma database, retrieves relevant excerpts, and asks an Ollama chat model to answer only from those excerpts. The Streamlit UI displays every retrieved excerpt used for an answer.

## Requirements

- Python 3.10 or newer
- Ollama running locally (or an Ollama-compatible service)
- A chat model and embedding model available in Ollama

Example model setup:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

## Setup (Windows PowerShell)

From the project directory:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

If PowerShell prevents environment activation, run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The default configuration expects Ollama at `http://localhost:11434`, with `llama3.2` for chat and `nomic-embed-text` for embeddings. Change the corresponding values in `.env` to use different installed models or an Ollama-compatible endpoint. Ollama must be running when the app indexes documents and answers questions.

## Use

1. Start Ollama and make sure both configured models are available.
2. Launch the Streamlit app using the command above.
3. Enter a maintenance question and select **Get answer**.
4. Review the answer and expand **Retrieved chunks used** to inspect the exact text and source filenames supplied to the LLM.
5. Add or edit Markdown documents in `knowledge_base/`, then select **Refresh document index**.

The vector index is persisted under `data/chroma/`. Documents are indexed by filename and chunk number; unchanged chunks are reused and deleted/changed chunks are synchronized when the index is refreshed.

## Sample input and output

**Question**

> What can I check if my room air conditioner is not cooling well?

**Example response** (wording may vary by model)

> Confirm it is set to cooling mode and the thermostat target is below the room temperature. Check that the filter is not blocked and that the vents and outdoor unit have clear airflow. Follow the equipment manual for filter cleaning or replacement. [air_conditioner.md]

The UI also shows the source chunk(s) used. If no chunk is within the configured relevance threshold, the app returns a knowledge-base limitation message without calling the LLM.

## Design and safety notes

- **Chunking:** Markdown text is split into word-based chunks (220 words by default) with a 40-word overlap.
- **Embeddings and vector database:** Ollama supplies embeddings; Chroma persists vectors locally and uses cosine distance for nearest-neighbor search.
- **Grounding:** Only retrieved chunks are passed as evidence. The system prompt instructs the model not to use outside knowledge, requests filename citations, and directs it to state when the evidence is insufficient. A configurable relevance threshold avoids generating an answer when nothing sufficiently relevant was retrieved.
- **Visibility:** Source filename, chunk index, cosine distance, and exact retrieved text are displayed for each answer.
- **Knowledge base:** The included Markdown documents are concise, self-authored, general maintenance guidance—not a substitute for equipment-specific manuals or a qualified technician.

## Tests

Run the focused unit tests without Ollama:

```powershell
python -m unittest discover -s tests -v
```

The tests cover chunk overlap, empty input, retrieval-grounded prompt construction, the no-match path, document synchronization, and invalid questions. End-to-end answers require a running Ollama service and the configured models.

## Assumptions, trade-offs, and production improvements

See [ASSESSMENT.md](ASSESSMENT.md) for the requested short assessment document.
