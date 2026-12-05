"""Append a fixed random subset of the public GSM8K test split to test_set.jsonl.

GSM8K: Cobbe et al., 2021, "Training Verifiers to Solve Math Word Problems",
arXiv:2110.14168. Data: https://github.com/openai/grade-school-math (MIT licence).

    python -m src.eval.add_gsm8k_subset --n 20

Running it again replaces the old GSM8K rows, so the file never gets duplicates.
The seed is fixed, so the same 20 questions are selected every time.
"""
import argparse
import json
import random
import urllib.request
from pathlib import Path

GSM8K_TEST_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/"
                  "master/grade_school_math/data/test.jsonl")
TEST_SET = Path(__file__).parent / "test_set.jsonl"

# Reference answers we found to be wrong in the official data, checked by hand.
# Line 1309: the official solution adds Maryam's difference (400) instead of Sarah's 300,
# so it gets 2280; the correct total is 750 + 430 + 700 + 300 = 2180.
CORRECTIONS = {1309: (2180, "the official solution adds 400 instead of Sarah's 300 (750 + 430 + 700 + 300 = 2180)")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with urllib.request.urlopen(GSM8K_TEST_URL, timeout=60) as r:
        gsm8k = [json.loads(line) for line in r.read().decode("utf-8").splitlines() if line.strip()]
    indices = sorted(random.Random(args.seed).sample(range(len(gsm8k)), args.n))

    rows = [json.loads(l) for l in TEST_SET.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if not r["id"].startswith("gsm8k_")]  # drop an old subset

    for i in indices:
        ex = gsm8k[i]
        # Every GSM8K answer ends with "#### <final number>"
        gold = ex["answer"].split("####")[-1].strip().replace(",", "")
        source = f"GSM8K test split, line {i} (Cobbe et al., 2021, MIT licence)"
        if i in CORRECTIONS:
            fixed, why = CORRECTIONS[i]
            source += f"; reference corrected from {gold} to {fixed}: {why}"
            gold = str(fixed)
        rows.append({
            "id": f"gsm8k_{i:04d}",
            "lang": "en",
            "category": "math_public",
            "difficulty": "medium",
            "question": ex["question"],
            "reference_answer": float(gold) if "." in gold else int(gold),
            "aliases": [],
            "scoring": "numeric",
            "source": source,
        })

    with TEST_SET.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"test_set.jsonl now has {len(rows)} items; GSM8K lines used: {indices}")


if __name__ == "__main__":
    main()
