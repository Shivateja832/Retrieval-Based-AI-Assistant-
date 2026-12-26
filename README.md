# Maintenance RAG Assistant

A Streamlit application that answers maintenance questions using only a small, local Markdown knowledge base. It chunks documents, creates embeddings with OpenAI, persists them in Chroma, retrieves the most relevant excerpts, and asks an OpenAI chat model to answer from those excerpts. The UI shows the exact retrieved text, source, chunk index, and similarity distance used for each answer.

## Features

- Markdown document ingestion with configurable word-based chunking and overlap.
- OpenAI embeddings stored in a persistent Chroma cosine-similarity collection.
- OpenAI chat completion constrained to retrieved knowledge-base excerpts.
- Source filenames requested as citations; no-match queries do not call the chat model.
- Streamlit UI with retrieved evidence visible alongside every answer.
- Safe maintenance guidance and an explicit knowledge-base limitation response.

## Run locally

Requirements: Python 3.11 recommended and an OpenAI API key with access to the configured models.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env` (never commit the real key), then run:

```powershell
streamlit run app.py
```

Alternatively, keep the API key in `.streamlit/secrets.toml`:

```toml
OPENAI_API_KEY = "your-openai-api-key"
```

That secrets file is excluded from Git. `OPENAI_CHAT_MODEL` defaults to `gpt-4o-mini` and `OPENAI_EMBEDDING_MODEL` defaults to `text-embedding-3-small`; the other chunking, retrieval, and timeout options are in `.env.example`.

## Deploy to Streamlit Community Cloud

The repository is prepared for Streamlit Community Cloud:

- Entry point: `app.py` in the repository root.
- Dependencies: root `requirements.txt`.
- Knowledge base: committed Markdown files in `knowledge_base/`.
- Python: select **3.11** in Community Cloud's **Advanced settings**.
- Secret: set `OPENAI_API_KEY` in the app's Streamlit secrets (never in GitHub).

Deployment steps:

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that can access this repository.
2. Choose **Create app** and select `Shivateja832/Retrieval-Based-AI-Assistant-`, branch `main`, and file `app.py`.
3. In **Advanced settings**, choose Python **3.11** and add this TOML secret:

   ```toml
   OPENAI_API_KEY = "your-openai-api-key"
   ```

4. Select **Deploy**. Wait for the build and open the app URL. If the app was deployed before adding the key, add the secret under the app's settings and reboot the app.

The Streamlit deployment must be able to reach the OpenAI API. The Chroma index is local to the running app instance and can be rebuilt from the committed Markdown documents; Community Cloud should not be treated as durable vector-database storage across restarts.

## Use and refresh documents

1. Enter a question, for example: **What should I check if my air conditioner is not cooling?**
2. Select **Get answer**.
3. Review the answer and expand each item under **Retrieved chunks used** to inspect its evidence.
4. Add/edit `.md` files in `knowledge_base/` and select **Refresh document index**.

The first index sync embeds new or changed chunks; unchanged chunks are reused. Removed document chunks are deleted. The app automatically re-embeds the collection if the configured embedding model changes.

## Sample input and output

**Question:** What should I check if my air conditioner is not cooling?

**Example response** (the exact wording depends on the model):

> Confirm that the unit is in cooling mode and that the thermostat target is below room temperature. Check that the filter is not blocked and the vents have clear airflow. Follow the equipment manual for filter cleaning or replacement. [air_conditioner.md]

The matching source excerpt is displayed in the UI. If no excerpt is within the configured cosine-distance threshold, the app reports that the knowledge base lacks sufficient information without asking the chat model to answer.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The unit tests cover chunking, OpenAI response validation, retrieval-grounded prompt construction, the no-match path, document synchronization, and invalid questions. Tests use mocked OpenAI responses and do not need a real API key. End-to-end usage requires a valid key and API access.

## Knowledge-base safety

The included self-authored documents cover air conditioners, washing machines, and storage water heaters. They are general guidance, not equipment-specific service instructions. The assistant is instructed to avoid unsupported maintenance claims and to recommend a manual or qualified technician when the retrieved content is insufficient. AI output should not replace professional safety advice.

See [ASSESSMENT.md](ASSESSMENT.md) for assumptions, trade-offs, and production improvements.
