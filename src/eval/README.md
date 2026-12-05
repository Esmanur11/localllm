# src/eval – Evaluation & Testing

| File | What it does |
|---|---|
| `test_set.jsonl` | 74 questions: 54 team-written (27 Turkish, 27 English) + 20 from GSM8K |
| `add_gsm8k_subset.py` | Adds the GSM8K subset (fixed seed 42) from the official GSM8K repo. Already run; re-running gives the same 20 questions |
| `scoring.py` | Automatic quality scoring against `reference_answer` |
| `run_benchmark.py` | Sends every question to every model through `generate()`, scores it, writes `results/benchmark_results.csv` |
| `rescore.py` | Re-scores the stored answers after a reference answer is corrected (no model is run again) |
| `summarize.py` | Builds `results/benchmark_summary.{csv,md}` and `results/failure_examples.md` |

## Test set

One JSON object per line:
`{"id", "lang": "tr"|"en", "category", "difficulty", "question", "reference_answer", "aliases", "scoring", "source"}`

| Category | n | Scoring | Purpose |
|---|---|---|---|
| factual | 24 (12 TR, 12 EN) | exact / keywords_all / numeric | General knowledge |
| math | 12 (6 TR, 6 EN) | numeric | Arithmetic word problems |
| reasoning | 8 (4 TR, 4 EN) | exact / numeric | Hard "trick" questions |
| format | 6 (3 TR, 3 EN) | regex / json_set / json_fields | Instruction following (exact output format) |
| long | 4 (2 TR, 2 EN) | not scored | ~150-word answers, used only for tokens/s |
| math_public | 20 (EN) | numeric | GSM8K test split (Cobbe et al., 2021, arXiv:2110.14168, MIT licence); the wrong official reference of line 1309 (2280) is corrected to 2180 |

No personal or confidential data.

## Quality metric

**Accuracy** = share of scored questions answered correctly. Every question (except format tasks) gets the
same instruction appended: *"Answer briefly … On the last line write 'Final answer: <answer>'"*. The scorer
takes the text after the last `Final answer:` (or the whole answer if the model did not write it) and checks:

- `exact`: the reference (or an alias, e.g. "Atatürk") appears as a whole word/phrase, case- and accent-insensitive
- `keywords_all`: all keywords appear (e.g. "Karadeniz" and "Marmara")
- `numeric`: the last number equals the reference; both `180.000` / `180,000` and `3,5` / `3.5` readings are tried
- `json_set`, `json_fields`, `regex`: the raw output must be valid JSON / match the exact format

We chose automatic accuracy instead of LLM-as-judge because it is reproducible, free, and does not depend on
another model's judgment. Limitation: a correct answer written in an unexpected form can be scored as wrong;
`failure_examples.md` is checked by hand for such cases before the report is written.

## Running

```bash
# 1) Ollama variants + OpenAI baseline (the commercial API does not need the GPU)
python -m src.eval.run_benchmark --models qwen2.5-7b-q8_0 qwen2.5-7b-q4_k_m openai \
    --test-set src/eval/test_set.jsonl --output results/benchmark_results.csv
# 2) AWQ on vLLM, appended to the same CSV
python -m src.eval.run_benchmark --models qwen2.5-7b-awq \
    --test-set src/eval/test_set.jsonl --output results/benchmark_results.csv
# 3) Tables for the report
python -m src.eval.summarize
```

Options: `--repeats N` (runs per question, default 1), `--warmup N` (untimed requests per model, default 2,
not written to the CSV), `--limit N` (first N questions, for a quick test).

- Resumable: rows that already succeeded are skipped, so after a crash run the same command again.
- A model whose server/API cannot be reached in the warm-up is skipped with a message (e.g. no `OPENAI_API_KEY`).
- Generation settings (temperature, max tokens) are the server defaults used by `generate()`, the same as in the app.

## CSV columns

Logger fields from `RequestTimer.finish()` (`timestamp … ram_used_mb`, see CLAUDE.md 4.2) + `model_key`, `repeat`,
`lang`, `category`, `difficulty`, `scoring`, `score` (1/0, empty for long prompts), `reference_answer`,
`extracted_answer`, `error`, `response`. For the commercial API, `model_name` is the `OPENAI_MODEL` name and `model_key` is `openai`.

## Tests

```bash
python -m pytest tests/ -q                       # scoring unit tests
python tests/mock_openai_server.py --port 9999   # FAKE server, only to test the code
```

Numbers produced against the fake server are meaningless and must never be reported.
