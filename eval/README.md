# Retrieval evaluation (Precision@10)

This measures how many of the top 10 questions MockPal retrieves are relevant to a resume/JD pair, and compares that with 10 random questions from the same bank. Nothing in here changes the app.

## What exactly is measured

`app_retrieval.py` loads `_load` and `_retrieve` straight out of `rag_interview` in `main.py` and runs them unchanged:
1. The resume PDF is read and split into chunks (`SentenceSplitter`, 120 tokens with 20 overlap).
2. Each chunk and the JD are embedded with `text-embedding-3-large`.
3. Qdrant is searched once per vector (cosine similarity, top 10 each).
4. The results are merged, keeping each question's best score, and sorted.

The app sends the top 30 of that list to GPT-4o-mini. This eval scores the **first 10** of that same list.

## Setup

Put each pair in its own folder (this folder is git-ignored because resumes are personal):

```
eval/pairs/
  pair01/resume.pdf
  pair01/jd.txt
  pair02/resume.pdf
  pair02/jd.txt
  ...
```

Qdrant must be running with the `questions` collection fully ingested (the script checks that the count is 4,055). `OPENAI_API_KEY` must be in `.env`.

## Run (from the repo root)

```bash
uv run python eval/run_retrieval.py   # top 10 per pair + random baseline -> results/*.csv
uv run python eval/judge.py           # LLM pre-judgment -> results/review.csv
# open results/review.csv, set human_label to 1/0 (borderline rows are first; check those at minimum)
uv run python eval/report.py          # P@10 table -> results/summary.md
```

## How relevance is judged

- The rubric in `RUBRIC.md` was written before any judging.
- `judge.py` uses **gpt-4o at temperature 0** with a fixed seed and a fixed prompt that includes the rubric verbatim.
- The judge is blind: it doesn't see the rank, the score, or which list a question came from, and retrieved and random questions are shuffled together.
- The LLM label is only a first pass. Your `human_label` in `review.csv` overrides it, and `report.py` says how many labels are still LLM-only.
- Temperature 0 with a seed is close to deterministic but not guaranteed, so the raw judgments are saved in `results/judgments.jsonl` and never re-requested.

## Files

| File | Purpose |
|---|---|
| `RUBRIC.md` | Relevance rubric |
| `app_retrieval.py` | Runs the app's own retrieval functions from `main.py` |
| `run_retrieval.py` | Writes `retrieved.csv` and `random.csv` (pair_id, rank, question, score, question_id) |
| `judge.py` | LLM pre-judgment and `review.csv` for hand review |
| `report.py` | Precision@10 per pair, mean, min and max, against the baseline |
