"""Step 1: retrieve the top 10 questions per pair (as the app ranks them) plus a random baseline.

Run from the repo root, with Qdrant running and the `questions` collection already ingested:
    uv run python eval/run_retrieval.py

Input:  eval/pairs/<pair_id>/resume.pdf and eval/pairs/<pair_id>/jd.txt
Output: eval/results/retrieved.csv  (pair_id, rank, question, score, question_id)
        eval/results/random.csv     (pair_id, rank, question, score, question_id)  score is blank
        eval/results/pairs_meta.csv (pair_id, resume_chunks, jd_chars)
"""
import csv
import json
import random
import sys
from pathlib import Path

from qdrant_client import QdrantClient

EVAL_DIR = Path(__file__).resolve().parent
PAIRS_DIR = EVAL_DIR / "pairs"
RESULTS_DIR = EVAL_DIR / "results"
BANK_PATH = EVAL_DIR.parent / "data" / "mockpal-question-bank" / "questions.json"
TOP_N = 10
RANDOM_SEED = 20261127


def load_pairs() -> list[tuple[str, Path, str]]:
    if not PAIRS_DIR.is_dir():
        sys.exit(f"No {PAIRS_DIR}. Add eval/pairs/<pair_id>/resume.pdf and jd.txt first.")
    pairs = []
    for d in sorted(p for p in PAIRS_DIR.iterdir() if p.is_dir()):
        resume, jd = d / "resume.pdf", d / "jd.txt"
        if not resume.exists() or not jd.exists():
            sys.exit(f"{d.name}: needs both resume.pdf and jd.txt")
        jd_text = jd.read_text(encoding="utf-8").strip()
        if not jd_text:
            sys.exit(f"{d.name}: jd.txt is empty")
        pairs.append((d.name, resume, jd_text))
    if not pairs:
        sys.exit("No pairs found in eval/pairs/")
    return pairs


def check_collection(expected: int, collection: str) -> None:
    # Checked directly, because QdrantStorage() would silently CREATE an empty collection if missing.
    client = QdrantClient(url="http://localhost:6333", timeout=30)
    if not client.collection_exists(collection):
        sys.exit(f"Qdrant has no '{collection}' collection. Run the ingest first.")
    count = client.count(collection, exact=True).count
    if count != expected:
        sys.exit(f"Qdrant '{collection}' has {count} points but the bank has {expected}. Re-run the ingest.")
    print(f"Qdrant '{collection}': {count} points, matches the bank.")


def main() -> None:
    pairs = load_pairs()
    bank = json.loads(BANK_PATH.read_text(encoding="utf-8"))

    from app_retrieval import FINAL_QUESTIONS, QUESTIONS_COLLECTION, retrieve_for_pair

    check_collection(len(bank), QUESTIONS_COLLECTION)
    RESULTS_DIR.mkdir(exist_ok=True)

    fields = ["pair_id", "rank", "question", "score", "question_id"]
    with open(RESULTS_DIR / "retrieved.csv", "w", newline="", encoding="utf-8") as f_ret, \
         open(RESULTS_DIR / "random.csv", "w", newline="", encoding="utf-8") as f_rand, \
         open(RESULTS_DIR / "pairs_meta.csv", "w", newline="", encoding="utf-8") as f_meta:
        ret_w = csv.DictWriter(f_ret, fieldnames=fields)
        rand_w = csv.DictWriter(f_rand, fieldnames=fields)
        meta_w = csv.DictWriter(f_meta, fieldnames=["pair_id", "resume_chunks", "jd_chars", "app_list_length"])
        for w in (ret_w, rand_w, meta_w):
            w.writeheader()

        for pair_id, resume_pdf, jd_text in pairs:
            resume, ranked = retrieve_for_pair(resume_pdf, jd_text)
            # The app sends its top FINAL_QUESTIONS to the LLM; we score the first 10 of that same list.
            for rank, q in enumerate(ranked[:TOP_N], start=1):
                ret_w.writerow({"pair_id": pair_id, "rank": rank, "question": q.question,
                                "score": f"{q.score:.4f}", "question_id": q.id})

            rng = random.Random(f"{RANDOM_SEED}:{pair_id}")
            for rank, q in enumerate(rng.sample(bank, TOP_N), start=1):
                rand_w.writerow({"pair_id": pair_id, "rank": rank, "question": q["question"],
                                 "score": "", "question_id": q["id"]})

            meta_w.writerow({"pair_id": pair_id, "resume_chunks": len(resume.chunks),
                             "jd_chars": len(jd_text), "app_list_length": len(ranked)})
            print(f"{pair_id}: {len(resume.chunks)} resume chunks, top score {ranked[0].score:.3f}")

    print(f"Wrote {RESULTS_DIR / 'retrieved.csv'} and {RESULTS_DIR / 'random.csv'} "
          f"({len(pairs)} pairs; app keeps top {FINAL_QUESTIONS}, eval scores top {TOP_N}).")


if __name__ == "__main__":
    main()
