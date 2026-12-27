# Maintenance RAG Assistant

A Streamlit application that answers maintenance questions using only a small, local Markdown knowledge base. It chunks documents, creates embeddings with Gemini, persists them in Chroma, retrieves the most relevant excerpts, and asks a Gemini chat model to answer from those excerpts. The UI shows the exact retrieved text, source, chunk index, and similarity distance used for each answer.

## Features

- Markdown document ingestion with configurable word-based chunking and overlap.
- Gemini `gemini-embedding-001` embeddings stored in a persistent Chroma cosine-similarity collection, using document/query retrieval task types.
- Gemini `gemini-3.1-flash-lite` selects verbatim answer excerpts from retrieved knowledge-base chunks.
- Every generated excerpt is checked against its retrieved source; the app adds citations itself and rejects malformed or non-verbatim output.
- No-match queries do not call the chat model.
- Streamlit UI shows retrieved evidence before generation, including when the chat provider fails.
- Safe maintenance guidance and an explicit knowledge-base limitation response.

## Run locally

Requirements: Python 3.11 recommended and a Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey). The documented default chat and embedding models currently have free-tier access; Google may change model access, quotas, or terms.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` in `.env` (never commit the real key), then run:

```powershell
streamlit run app.py
```

Alternatively, keep the API key in `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your-gemini-api-key"
```

That secrets file is excluded from Git. `GEMINI_CHAT_MODEL` defaults to `gemini-3.1-flash-lite`; `GEMINI_EMBEDDING_MODEL` defaults to `gemini-embedding-001`, and `GEMINI_EMBEDDING_DIMENSIONS` defaults to `768`. The default cosine-distance cutoff is `0.35`; tune it against representative queries when changing the corpus or embedding model. The other chunking, retrieval, and timeout options are in `.env.example`.

The Gemini free tier may use submitted content to improve Google's products. Review the current [Gemini API terms](https://ai.google.dev/gemini-api/terms) before sending non-public material.

## Deploy to Streamlit Community Cloud

The repository is prepared for Streamlit Community Cloud:

- Entry point: `app.py` in the repository root.
- Dependencies: root `requirements.txt`.
- Knowledge base: committed Markdown files in `knowledge_base/`.
- Python: select **3.11** in Community Cloud's **Advanced settings**.
- Secret: set `GEMINI_API_KEY` in the app's Streamlit secrets (never in GitHub).

Deployment steps:

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that can access this repository.
2. Choose **Create app** and select `Shivateja832/Retrieval-Based-AI-Assistant-`, branch `main`, and file `app.py`.
3. In **Advanced settings**, choose Python **3.11** and add this TOML secret:

   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   ```

4. Select **Deploy**. Wait for the build and open the app URL. If the app was deployed before adding the key, add the secret under the app's settings and reboot the app.

The Streamlit deployment must be able to reach the Gemini API. The Chroma index is local to the running app instance and can be rebuilt from the committed Markdown documents; Community Cloud should not be treated as durable vector-database storage across restarts.

## Use and refresh documents

1. Enter a question, for example: **What should I check if my air conditioner is not cooling?**
2. Select **Get answer**.
3. Review the answer and expand each item under **Retrieved chunks** to inspect its evidence.
4. Add/edit `.md` files in `knowledge_base/` and select **Refresh document index**.

The first index sync embeds new or changed chunks; unchanged chunks are reused. Removed document chunks are deleted. The app automatically re-embeds the collection if the configured embedding model or dimensions change.

## Sample input and output

The following ten examples use only topics covered by the included knowledge base. Answer text is copied verbatim from its source; the application adds the source citation. The exact excerpt selected may vary.

### Air conditioner

1. **Question:** What should I check if my air conditioner is not cooling?

   **Sample answer:** If the unit is not cooling well, confirm that it is set to cooling mode and that the thermostat target is below the room temperature. Make sure the air filter is not blocked. Check that supply and return vents are unobstructed and that the outdoor unit, if present, has clear airflow. [air_conditioner.md]

2. **Question:** What should I do if my air conditioner is leaking water indoors?

   **Sample answer:** If water leaks indoors, turn the unit off. Check only for an accessible, visibly blocked condensate drain; do not dismantle the unit. If the leak continues, or if you see ice, smell burning, hear unusual electrical noises, or the breaker trips, stop using the unit and contact a qualified HVAC technician. [air_conditioner.md]

3. **Question:** What should I do if my air conditioner has ice or smells like burning?

   **Sample answer:** If the leak continues, or if you see ice, smell burning, hear unusual electrical noises, or the breaker trips, stop using the unit and contact a qualified HVAC technician. [air_conditioner.md]

### Washing machine

4. **Question:** What should I check if my washing machine will not drain?

   **Sample answer:** If the washer will not drain, check that the selected cycle has completed and that the drain hose is not visibly kinked or crushed. Clean a user-accessible pump filter only as described in the washer's manual; water may spill, so follow the manual's draining instructions. [washing_machine.md]

5. **Question:** What should I check if my washing machine vibrates excessively?

   **Sample answer:** If the washer vibrates excessively, confirm that the load is balanced and that the appliance is level. [washing_machine.md]

6. **Question:** What should I do if my washing machine inlet hose is cracked or leaking?

   **Sample answer:** If a hose is damaged or leaking, turn off the supply valves and arrange a suitable replacement. [washing_machine.md]

### Water heater

7. **Question:** What should I check if my water heater is not producing hot water?

   **Sample answer:** If there is no hot water, check whether the home has a power or gas supply interruption and whether the heater's external user controls are set as described in its manual. [water_heater.md]

8. **Question:** What should I do if my water heater is leaking?

   **Sample answer:** If water is leaking from the tank or connections, keep clear of hot water and contact a qualified plumber or service technician. [water_heater.md]

9. **Question:** What should I do if I smell gas near my water heater?

   **Sample answer:** If a gas odor is present, do not operate electrical switches or flames; leave the area and contact the local gas emergency service from a safe location. [water_heater.md]

### Out-of-scope question

10. **Question:** How do I repair a car engine?

    **Sample answer:** The knowledge base does not provide enough information to answer that question. Consult the equipment's manual or a qualified technician. No LLM-generated repair steps are provided.

If a query has no retrieved chunks within the configured cosine-distance threshold, the app reports that the knowledge base lacks sufficient information without asking Gemini to answer.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The unit tests cover chunking, Gemini embedding task types and response validation, retrieval cutoff, verbatim-answer validation, rejection of malformed or unsupported model output, the no-match path, document synchronization, evaluation scoring, and invalid questions. Tests use mocked Gemini responses and do not need a real API key.

## Evaluate retrieval and answers

Run the ten-case evaluation against the configured Gemini models:

```powershell
python evaluate_rag.py
```

The evaluation indexes documents into a temporary Chroma store, checks nine in-scope maintenance questions and one out-of-scope question, and scores expected-source retrieval, answer citations, and required evidence terms. It exits non-zero if a case fails. Set `GEMINI_API_KEY` in `.env` or the environment first. The app only displays answer text copied verbatim from a retrieved excerpt; if it cannot validate the model's selected text, it abstains.

## Knowledge-base safety

The assessment calls for a small document set; the included self-authored documents cover air conditioners, washing machines, and storage water heaters. They are general guidance, not equipment-specific service instructions. Answers contain only verified verbatim excerpts, and the assistant recommends a manual or qualified technician when the retrieved content is insufficient. AI output should not replace professional safety advice.

See [ASSESSMENT.md](ASSESSMENT.md) for assumptions, trade-offs, and production improvements.
