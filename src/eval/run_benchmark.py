"""Benchmark: run the test set on every model and log quality + speed per request.

Run from the repo root (the -m is needed so that `from src...` imports work):

    python -m src.eval.run_benchmark --models qwen2.5-7b-q8_0 qwen2.5-7b-q4_k_m openai \
        --test-set src/eval/test_set.jsonl --output results/benchmark_results.csv

    python -m src.eval.run_benchmark --models qwen2.5-7b-awq \
        --test-set src/eval/test_set.jsonl --output results/benchmark_results.csv

Both runs append to the same CSV (Ollama and vLLM do not fit on the T4 together).
The script is resumable: questions that already have a successful row are skipped,
so after a Colab crash you just run the same command again.

How one row is produced:
    1. generate(model_key, prompt, prompt_id) from src/serving  -> (text, record)
       The record holds the speed metrics measured by RequestTimer (src/metrics/logger.py):
       ttft_s, total_s, tokens_per_s, input/output tokens, GPU/RAM memory.
    2. scoring.score(text, item) compares the answer with the reference answer -> 1 / 0
    3. Our evaluation columns are added to the record and append_to_csv() writes it.
"""
import argparse
import csv
import json
import os
from datetime import datetime, timezone

from src.eval.scoring import extract_final, score
from src.metrics.logger import append_to_csv
from src.serving import MODELS, generate

# The same instruction is appended to every question, for every model, so the
# comparison is fair and the final answer can be found automatically.
# generate() only takes a prompt, so the instruction is part of the prompt.
ANSWER_INSTRUCTION = {
    "tr": "Kısa ve doğru cevap ver. Cevabının son satırına 'Final answer: <cevap>' yaz.",
    "en": "Answer briefly and correctly. On the last line write 'Final answer: <answer>'.",
}

# Logger fields (same order as RequestTimer.finish()) + our evaluation fields.
# Every row must have exactly these keys, because append_to_csv takes the header from the first row.
LOGGER_FIELDS = ["timestamp", "model_name", "backend", "prompt_id", "ttft_s", "total_s",
                 "tokens_per_s", "input_tokens", "output_tokens", "token_count_method",
                 "gpu_mem_used_mb", "ram_used_mb"]
EVAL_FIELDS = ["model_key", "repeat", "lang", "category", "difficulty", "scoring", "score",
               "reference_answer", "extracted_answer", "error", "response"]


def build_prompt(item):
    """Question + answer-format instruction (format tasks keep their own instruction)."""
    if item.get("wrap", True):
        return f"{item['question']}\n\n{ANSWER_INSTRUCTION[item['lang']]}"
    return item["question"]


def load_test_set(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def done_keys(path):
    """(model_key, prompt_id, repeat) of rows that already succeeded, for resuming."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["model_key"], r["prompt_id"], r["repeat"]) for r in csv.DictReader(f) if not r["error"]}


def make_row(model_key, item, repeat, record=None, text="", error=""):
    """Merge the logger record with our evaluation columns into one CSV row."""
    if record is None:  # the request failed: keep the row so the error is visible
        record = {k: None for k in LOGGER_FIELDS}
        record.update(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      model_name=model_key, backend=MODELS[model_key][0], prompt_id=item["id"])
    row = {k: record.get(k) for k in LOGGER_FIELDS}
    row.update({
        "model_key": model_key,
        "repeat": repeat,
        "lang": item["lang"],
        "category": item["category"],
        "difficulty": item["difficulty"],
        "scoring": item["scoring"],
        "score": None if error else score(text, item),
        "reference_answer": json.dumps(item.get("gold_display", item["reference_answer"]), ensure_ascii=False),
        "extracted_answer": "" if error else extract_final(text)[:200],
        "error": error,
        "response": text,
    })
    return row


def warm_up(model_key, prompt, n):
    """Untimed requests: the first request also loads the model into GPU memory.
    Returns False if the model cannot be reached at all, so it is skipped."""
    for i in range(n):
        try:
            generate(model_key, prompt, prompt_id="warmup")
        except Exception as e:  # noqa: BLE001
            print(f"  warm-up {i + 1} failed: {type(e).__name__}: {e}")
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description="LocalLLM benchmark (Evaluation & Testing)")
    ap.add_argument("--models", nargs="+", required=True, choices=list(MODELS),
                    help="model keys from src/serving/client.py")
    ap.add_argument("--test-set", default="src/eval/test_set.jsonl")
    ap.add_argument("--output", default="results/benchmark_results.csv")
    ap.add_argument("--repeats", type=int, default=1, help="runs per question")
    ap.add_argument("--warmup", type=int, default=2, help="untimed requests per model (not written)")
    ap.add_argument("--limit", type=int, help="only the first N questions (quick test)")
    args = ap.parse_args()

    items = load_test_set(args.test_set)[: args.limit]
    done = done_keys(args.output)
    print(f"{len(items)} questions, models: {args.models}, repeats: {args.repeats}")

    for model_key in args.models:
        print(f"\n=== {model_key} ===")
        if not warm_up(model_key, build_prompt(items[0]), args.warmup):
            print(f"  SKIPPED {model_key}: server or API not reachable (see error above).")
            continue

        for repeat in range(1, args.repeats + 1):
            for item in items:
                if (model_key, item["id"], str(repeat)) in done:
                    continue
                try:
                    text, record = generate(model_key, build_prompt(item), prompt_id=item["id"])
                    row = make_row(model_key, item, repeat, record, text)
                except Exception as e:  # noqa: BLE001 - log the error and continue
                    row = make_row(model_key, item, repeat, error=f"{type(e).__name__}: {e}"[:300])
                append_to_csv(row, args.output)

                s = row["score"]
                print(f"  [{repeat}] {item['id']:<14} score={'-' if s is None else int(s)} "
                      f"ttft={row['ttft_s']} tok/s={row['tokens_per_s']} {row['error']}")

    print(f"\nDone. Results in {args.output}. Next: python -m src.eval.summarize")


if __name__ == "__main__":
    main()
