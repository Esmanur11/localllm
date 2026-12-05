"""Re-score stored answers after a reference answer in test_set.jsonl was corrected.

    python -m src.eval.rescore --input results/benchmark_results.csv

No model is called: every answer is already in the CSV. Only the columns `score`,
`reference_answer` and `extracted_answer` are recomputed from the current test set;
timings, token counts and the answers themselves stay exactly as measured.
"""
import argparse
import csv
import json

from src.eval.scoring import extract_final, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/benchmark_results.csv")
    ap.add_argument("--test-set", default="src/eval/test_set.jsonl")
    args = ap.parse_args()

    with open(args.test_set, encoding="utf-8") as f:
        items = {json.loads(l)["id"]: json.loads(l) for l in f if l.strip()}
    with open(args.input, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)

    changed = 0
    for r in rows:
        item = items.get(r["prompt_id"])
        if item is None or r["error"]:
            continue
        new = score(r["response"], item)
        new = "" if new is None else str(new)
        if new != r["score"]:
            changed += 1
            print(f"{r['model_key']:<18} {r['prompt_id']:<13} score {r['score'] or '-'} -> {new or '-'}")
        r["score"] = new
        r["reference_answer"] = json.dumps(item.get("gold_display", item["reference_answer"]), ensure_ascii=False)
        r["extracted_answer"] = extract_final(r["response"])[:200]

    with open(args.input, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{changed} scores changed. Next: python -m src.eval.summarize")


if __name__ == "__main__":
    main()
