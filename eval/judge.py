"""Step 2: LLM pre-judgment of every retrieved and random question, for you to review by hand.

    uv run python eval/judge.py

- Judge model: gpt-4o, temperature 0, fixed seed, JSON output. The prompt embeds RUBRIC.md verbatim.
- Each question is judged on its own, against the pair's JD and resume text.
- The judge is blind: it never sees the rank, the similarity score, or whether the question came from
  the retrieved list or the random baseline. Questions for a pair are shuffled together before judging.
- A question that appears in both lists is judged once and the label is reused.
- Already-judged rows in results/judgments.jsonl are skipped, so re-running only fills gaps.

Output: eval/results/judgments.jsonl (raw) and eval/results/review.csv (for your hand review;
        borderline rows first; fill in the human_label column with 1 or 0).
"""
import csv
import json
import random
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
PAIRS_DIR = EVAL_DIR / "pairs"
RUBRIC = (EVAL_DIR / "RUBRIC.md").read_text(encoding="utf-8")

JUDGE_MODEL = "gpt-4o"
JUDGE_SEED = 20261127
SHUFFLE_SEED = 20261127

SYSTEM_PROMPT = (
    "You are grading a retrieval system for mock interview questions. "
    "Apply the rubric below exactly. Judge the question as written. "
    "Do not reward questions for being good questions in general; only relevance to this JD and resume counts.\n\n"
    "=== RUBRIC ===\n" + RUBRIC
)

USER_TEMPLATE = (
    "JOB DESCRIPTION:\n{jd}\n\n"
    "CANDIDATE RESUME:\n{resume}\n\n"
    "INTERVIEW QUESTION TO JUDGE:\n{question}\n\n"
    "Return JSON only, in this shape:\n"
    '{{"relevant": 1 or 0, "borderline": true or false, '
    '"rubric_rule": "jd_skill" | "jd_responsibility" | "resume_experience" | "behavioural_emphasized" | "none", '
    '"matched_text": "<short phrase from the JD or resume that it matches, or empty>", '
    '"reason": "<one sentence>"}}'
)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def resume_text(pair_id: str) -> str:
    sys.path.insert(0, str(EVAL_DIR.parent))
    from data_loader import read_pdf_text  # same PDF reader the app uses
    return read_pdf_text(str(PAIRS_DIR / pair_id / "resume.pdf"))


def judge_one(client: OpenAI, jd: str, resume: str, question: str) -> dict:
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0,
        seed=JUDGE_SEED,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(jd=jd, resume=resume, question=question)},
        ],
    )
    out = json.loads(resp.choices[0].message.content)
    rel = int(out.get("relevant", 0))
    if rel not in (0, 1):
        raise ValueError(f"bad label {out!r}")
    return {
        "llm_label": rel,
        "llm_borderline": bool(out.get("borderline", False)),
        "rubric_rule": out.get("rubric_rule", ""),
        "matched_text": out.get("matched_text", ""),
        "llm_reason": out.get("reason", ""),
        "system_fingerprint": resp.system_fingerprint or "",
    }


def main() -> None:
    load_dotenv(EVAL_DIR.parent / ".env")
    retrieved = read_csv(RESULTS_DIR / "retrieved.csv")
    rand = read_csv(RESULTS_DIR / "random.csv")
    for r in retrieved:
        r["list"] = "retrieved"
    for r in rand:
        r["list"] = "random"
    rows = retrieved + rand

    cache_path = RESULTS_DIR / "judgments.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            cache[(rec["pair_id"], rec["question_id"])] = rec

    client = OpenAI()
    pair_ids = sorted({r["pair_id"] for r in rows})
    with open(cache_path, "a", encoding="utf-8") as cache_f:
        for pair_id in pair_ids:
            jd = (PAIRS_DIR / pair_id / "jd.txt").read_text(encoding="utf-8").strip()
            resume = resume_text(pair_id)
            # Unique questions for this pair, shuffled so retrieved and random are interleaved.
            unique = {}
            for r in rows:
                if r["pair_id"] == pair_id:
                    unique.setdefault(r["question_id"], r["question"])
            order = sorted(unique.items())
            random.Random(f"{SHUFFLE_SEED}:{pair_id}").shuffle(order)
            todo = [(qid, q) for qid, q in order if (pair_id, qid) not in cache]
            print(f"{pair_id}: {len(order)} unique questions, {len(todo)} to judge")
            for qid, question in todo:
                rec = {"pair_id": pair_id, "question_id": qid, "question": question,
                       "judge_model": JUDGE_MODEL, **judge_one(client, jd, resume, question)}
                cache[(pair_id, qid)] = rec
                cache_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache_f.flush()

    # Build review.csv, keeping any human labels you've already entered.
    review_path = RESULTS_DIR / "review.csv"
    existing = {}
    if review_path.exists():
        for r in read_csv(review_path):
            existing[(r["pair_id"], r["question_id"])] = (r.get("human_label", ""), r.get("human_note", ""))

    out_rows = []
    for (pair_id, qid), rec in cache.items():
        lists = sorted({r["list"] for r in rows if r["pair_id"] == pair_id and r["question_id"] == qid})
        if not lists:
            continue
        human_label, human_note = existing.get((pair_id, qid), ("", ""))
        out_rows.append({
            "pair_id": pair_id, "question_id": qid, "question": rec["question"],
            "llm_label": rec["llm_label"], "llm_borderline": int(rec["llm_borderline"]),
            "rubric_rule": rec["rubric_rule"], "matched_text": rec["matched_text"],
            "llm_reason": rec["llm_reason"], "human_label": human_label, "human_note": human_note,
            # Which list(s) it came from. Kept at the end so you can review blind if you hide this column.
            "list": "+".join(lists),
        })
    out_rows.sort(key=lambda r: (-r["llm_borderline"], r["pair_id"], r["question_id"]))

    with open(review_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    n_border = sum(r["llm_borderline"] for r in out_rows)
    print(f"Wrote {review_path}: {len(out_rows)} judged questions, {n_border} flagged borderline (listed first).")


if __name__ == "__main__":
    main()
