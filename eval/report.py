"""Step 3: Precision@10 per pair and overall, for the app's retrieval vs. a random baseline.

    uv run python eval/report.py

Final label per question = human_label from results/review.csv if you filled it in, otherwise llm_label.
The report says how many labels are still LLM-only, so you know whether the numbers are final.
Output: eval/results/summary.md (also printed).
"""
import csv
from pathlib import Path
from statistics import mean

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
TOP_N = 10


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    review = read_csv(RESULTS_DIR / "review.csv")
    labels, source = {}, {}
    overrides = agree = human_count = 0
    for r in review:
        key = (r["pair_id"], r["question_id"])
        llm = int(r["llm_label"])
        human = r["human_label"].strip()
        if human in ("0", "1"):
            human_count += 1
            agree += int(human) == llm
            overrides += int(human) != llm
            labels[key], source[key] = int(human), "human"
        else:
            labels[key], source[key] = llm, "llm"

    lists = {"retrieved": read_csv(RESULTS_DIR / "retrieved.csv"), "random": read_csv(RESULTS_DIR / "random.csv")}
    pair_ids = sorted({r["pair_id"] for r in lists["retrieved"]})

    per_pair = {name: {} for name in lists}
    llm_only = {name: 0 for name in lists}
    for name, rows in lists.items():
        for pid in pair_ids:
            top = [r for r in rows if r["pair_id"] == pid and int(r["rank"]) <= TOP_N]
            if len(top) != TOP_N:
                raise SystemExit(f"{name} {pid}: expected {TOP_N} rows, found {len(top)}")
            missing = [r for r in top if (pid, r["question_id"]) not in labels]
            if missing:
                raise SystemExit(f"{name} {pid}: {len(missing)} questions not judged yet; run judge.py")
            per_pair[name][pid] = sum(labels[(pid, r["question_id"])] for r in top) / TOP_N
            llm_only[name] += sum(source[(pid, r["question_id"])] == "llm" for r in top)

    def stats(d):
        v = list(d.values())
        return mean(v), min(v), max(v)

    lines = ["# Retrieval evaluation: Precision@10", ""]
    lines.append(f"Pairs (N): {len(pair_ids)}")
    total = len(pair_ids) * TOP_N
    for name in lists:
        lines.append(f"Labels still LLM-only ({name}): {llm_only[name]} of {total}")
    if human_count:
        lines.append(f"Human-reviewed questions: {human_count}; LLM agreed on {agree} "
                     f"({agree / human_count:.0%}), you overrode {overrides}")
    lines += ["", "| Pair | MockPal P@10 | Random P@10 |", "|---|---|---|"]
    for pid in pair_ids:
        lines.append(f"| {pid} | {per_pair['retrieved'][pid]:.0%} | {per_pair['random'][pid]:.0%} |")
    for label, fn in (("Mean", 0), ("Min", 1), ("Max", 2)):
        r, b = stats(per_pair["retrieved"])[fn], stats(per_pair["random"])[fn]
        lines.append(f"| **{label}** | **{r:.0%}** | **{b:.0%}** |")

    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    if any(llm_only.values()):
        print("NOTE: some labels are still the LLM's. Review results/review.csv before using these numbers.")


if __name__ == "__main__":
    main()
