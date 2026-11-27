# MockPal AI

A mock interviewer that uses retrieval-augmented generation (RAG). You upload your resume and paste a job description. MockPal finds the most relevant questions in a bank of 4,055 real interview questions, then has GPT-4o-mini rewrite them into an interview tailored to you.

This is a personal learning project. It runs locally and isn't deployed.

## How it works

There are two flows, and both run as [Inngest](https://www.inngest.com/) functions served by FastAPI.

**1. Ingest the question bank** (event `rag/questions_ingest`)

1. Load `data/mockpal-question-bank/questions.json`.
2. Embed the questions in batches of 200 with OpenAI `text-embedding-3-large`. Each batch is its own Inngest step, so a failure only retries that batch.
3. Upsert them into a Qdrant collection called `questions`, one point per question.

Each question's ID is a UUIDv5 of its normalized text, and that ID is used as the Qdrant point ID. Running the ingest again updates the existing points instead of adding duplicates.

**2. Generate an interview** (event `rag/interview_start`)

1. The Streamlit page saves the resume PDF and sends an event with its path and the job description.
2. The backend reads the PDF and splits it into small chunks with LlamaIndex's `SentenceSplitter`.
3. It embeds each resume chunk and the job description, and searches Qdrant (cosine similarity) once for each.
4. It merges the results and keeps the 30 questions with the highest scores.
5. GPT-4o-mini receives the resume, the job description and those 30 questions. It returns JSON with one tailored question for each bank question, along with that question's ID.
6. Any question whose ID wasn't in the retrieved set is dropped.
7. Streamlit checks the Inngest API until the run finishes, then shows the questions.

```
Streamlit ──event──▶ Inngest dev server ──▶ FastAPI (/api/inngest)
    ▲                                          │
    └──── polls run status/output ─────────────┤
                                                ├─ OpenAI (embeddings, gpt-4o-mini)
                                                └─ Qdrant (questions)
```

## Stack

Python 3.11, FastAPI, Inngest (Python SDK + dev server), Qdrant, OpenAI API, LlamaIndex, Streamlit, uv.

## Running it locally

You need [uv](https://docs.astral.sh/uv/), Docker, Node.js (for the Inngest dev server) and an OpenAI API key.

```bash
# 1. Install dependencies
uv sync

# 2. Add your key
echo "OPENAI_API_KEY=sk-..." > .env
```

Start each of these in its own terminal, from the project root:

```bash
# Qdrant
docker run -p 6333:6333 -p 6334:6334 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant

# Backend
uv run uvicorn main:app --reload

# Inngest dev server (UI at http://localhost:8288)
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest

# Frontend
uv run streamlit run streamlit_app.py
```

Load the question bank once (embedding all 4,055 questions takes a few minutes and costs a small amount on your OpenAI account):

```bash
curl -X POST http://localhost:8288/e/test \
  -H "Content-Type: application/json" \
  -d '{"name": "rag/questions_ingest", "data": {"file_path": "data/mockpal-question-bank/questions.json"}}'
```

Check that it worked:

```bash
curl -X POST http://localhost:6333/collections/questions/points/count \
  -H "Content-Type: application/json" -d '{"exact": true}'
```

Then open the Streamlit page, upload a resume PDF, paste a job description and click **Start interview**.

## Project layout

| File | What it does |
|---|---|
| `main.py` | FastAPI app and the Inngest functions |
| `data_loader.py` | PDF reading, resume chunking, OpenAI embeddings, loading the question file |
| `vector_db.py` | Small wrapper around the Qdrant client |
| `custom_types.py` | Pydantic models for step inputs and outputs |
| `streamlit_app.py` | The UI, plus polling the Inngest API for the result |
| `data/mockpal-question-bank/` | The question bank, its sources and licences, and the scripts that built it |

## Question bank

4,055 questions collected from 23 openly licensed GitHub repositories: 3,628 technical, 243 behavioural, 116 coding and 68 system design. See [`data/mockpal-question-bank/README.md`](data/mockpal-question-bank/README.md) for how it was built, and [`ATTRIBUTION.md`](data/mockpal-question-bank/ATTRIBUTION.md) for every source and its licence. Some sources are GPL-licensed, so check `ATTRIBUTION.md` before reusing the bank elsewhere.

## Limitations

- **Local only.** No authentication, no deployment, and it uses the Inngest dev server.
- **Questions only.** MockPal writes the interview but doesn't take your answers or give feedback yet.
- **Grounding is checked by ID, not by meaning.** The code makes sure every generated question points to a retrieved bank question. It doesn't check that the rewritten wording stays faithful to the original.
- **Polling.** The UI checks the run status every 0.5 seconds and gives up after 120 seconds. If a step fails, Inngest retries it, and the page can time out before the run finishes.
- **Bank quality.** The bank is mostly technical (web and backend heavy), with fewer behavioural questions. Some near-duplicates remain because of spelling variants (e.g. "React" vs "ReactJS").
- **Leftover code.** `main.py` still contains the PDF Q&A functions from the earlier version of this project (`rag/pdf_ingest`, `rag/query_pdf_ai`).

## Next steps

- Interview loop: answer each question, get follow-ups and feedback
- Better balance between behavioural and technical questions
- Docker Compose for one-command setup
