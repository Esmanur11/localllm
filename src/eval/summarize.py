"""Turn results/benchmark_results.csv into the tables for the report (Section 5).

    python -m src.eval.summarize

Writes:
    results/benchmark_summary.csv  one row per model (for the cost calculation and the README)
    results/benchmark_summary.md   the same as a Markdown table, ready for the report
    results/failure_examples.md    questions a self-hosted model got wrong (for Section 7)
"""
import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path


def num(x):
    return float(x) if x not in ("", None, "None") else None


def pct(values, q):
    """q-th percentile with linear interpolation (q in 0..100)."""
    v = sorted(values)
    if not v:
        return None
    k = (len(v) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def med(values):
    return st.median(values) if values else None


def f(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def summarize_model(rows):
    ok = [r for r in rows if not r["error"]]
    timed = [r for r in ok if r["category"] != "long"]  # latency: short answers only

    def col(rs, name):
        return [num(r[name]) for r in rs if num(r[name]) is not None]

    def acc(pred=lambda r: True):
        s = [num(r["score"]) for r in ok if num(r["score"]) is not None and pred(r)]
        return 100 * sum(s) / len(s) if s else None

    return {
        "model_key": rows[0]["model_key"],
        "model_name": rows[0]["model_name"],
        "backend": rows[0]["backend"],
        "n_requests": len(rows),
        "n_errors": len(rows) - len(ok),
        "n_scored": len([r for r in ok if num(r["score"]) is not None]),
        "accuracy_pct": acc(),
        "accuracy_tr_pct": acc(lambda r: r["lang"] == "tr"),
        "accuracy_en_pct": acc(lambda r: r["lang"] == "en"),
        "accuracy_hard_pct": acc(lambda r: r["difficulty"] == "hard"),
        "accuracy_format_pct": acc(lambda r: r["category"] == "format"),
        "ttft_median_s": med(col(ok, "ttft_s")),
        "ttft_p95_s": pct(col(ok, "ttft_s"), 95),
        "latency_median_s": med(col(timed, "total_s")),
        "latency_p95_s": pct(col(timed, "total_s"), 95),
        "tokens_per_s_median": med(col(ok, "tokens_per_s")),
        "input_tokens_mean": st.mean(col(ok, "input_tokens")) if col(ok, "input_tokens") else None,
        "output_tokens_mean": st.mean(col(ok, "output_tokens")) if col(ok, "output_tokens") else None,
        "gpu_mem_max_mb": max(col(ok, "gpu_mem_used_mb")) if col(ok, "gpu_mem_used_mb") else None,
        "token_count_method": ",".join(sorted({r["token_count_method"] for r in ok if r["token_count_method"]})),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/benchmark_results.csv")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    with open(args.input, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model_key"]].append(r)
    summary = [summarize_model(rs) for rs in by_model.values()]

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "benchmark_summary.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        for s in summary:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})

    md = ["| Model | Backend | Accuracy (%) | TR (%) | EN (%) | Hard (%) | Format (%) | TTFT median (s) | "
          "TTFT p95 (s) | Latency median (s) | Latency p95 (s) | Tokens/s (median) | GPU mem max (MB) | Errors |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        md.append(f"| {s['model_key']} | {s['backend']} | {f(s['accuracy_pct'], 1)} | {f(s['accuracy_tr_pct'], 1)} | "
                  f"{f(s['accuracy_en_pct'], 1)} | {f(s['accuracy_hard_pct'], 1)} | {f(s['accuracy_format_pct'], 1)} | "
                  f"{f(s['ttft_median_s'])} | {f(s['ttft_p95_s'])} | {f(s['latency_median_s'])} | "
                  f"{f(s['latency_p95_s'])} | {f(s['tokens_per_s_median'], 1)} | {f(s['gpu_mem_max_mb'], 0)} | "
                  f"{s['n_errors']} |")
    md.append("\nAccuracy and latency exclude the 4 long-generation prompts (used only for tokens/s). "
              "GPU memory is the whole GPU as seen by nvidia-ml-py (empty for the commercial API's own servers).")
    (out / "benchmark_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    fails = ["# Failure examples (auto-extracted from benchmark_results.csv)\n"]
    for r in rows:
        if num(r["score"]) == 0 and r["backend"] != "openai":
            fails.append(f"## {r['model_key']} – {r['prompt_id']} ({r['category']}, {r['difficulty']}, {r['lang']})\n"
                         f"- Reference: {r['reference_answer']}\n- Extracted: {r['extracted_answer']}\n"
                         f"- Full response:\n\n```\n{r['response'][:800]}\n```\n")
    (out / "failure_examples.md").write_text("\n".join(fails), encoding="utf-8")

    print("\n".join(md))
    print(f"\nWrote {out / 'benchmark_summary.csv'}, {out / 'benchmark_summary.md'}, {out / 'failure_examples.md'}")


if __name__ == "__main__":
    main()
