# 5. Implementation and Results

> Draft (Evaluation & Testing). Every `TODO` is filled from `results/benchmark_summary.md` and
> `results/failure_examples.md` after the Colab run. No number is written from memory, a paper,
> a model card or an AI answer.

## 5.1 Data and test set

All systems are evaluated on the same test set of 74 questions (`src/eval/test_set.jsonl`):

- **54 questions written by the team**, half in Turkish (27) and half in English (27): general knowledge (24),
  arithmetic word problems (12), "trick" reasoning questions (8) and instruction-following tasks that require an
  exact output format such as a JSON object (6), plus 4 prompts that ask for a ~150-word answer and are used only
  to measure generation speed.
- **20 questions from the public GSM8K test split** (Cobbe et al., 2021), selected with a fixed random seed (42)
  so the subset can be reproduced (`src/eval/add_gsm8k_subset.py`).

Every scored question has a short reference answer, so quality is measured automatically and in the same way for
every model. The test set contains no personal or confidential data.

## 5.2 Implementation

`src/eval/run_benchmark.py` sends every question to every model through the shared `generate()` client — the same
code path the Gradio app uses — so the app and the benchmark measure exactly the same thing. The two GGUF variants
(Q8_0, Q4_K_M) are served by Ollama and the AWQ INT4 variant by vLLM, one after the other on the same Colab T4 GPU
(16 GB), because both servers do not fit in GPU memory together; the OpenAI baseline (`gpt-5.6-luna`, reasoning effort `none`) is called
through its API. Each model first receives two untimed warm-up requests, because the first request also loads the
model into GPU memory. Each question is run `TODO` time(s) per model. Generation uses the servers' default settings.

## 5.3 Metrics

| Metric | Definition |
|---|---|
| Accuracy | % of scored questions answered correctly. The answer after "Final answer:" is compared with the reference: whole-word match (with aliases), all-keywords match, numeric match (Turkish and English number formats), or a JSON / exact-format check for instruction-following tasks |
| TTFT | Time from sending the request to the first generated token (s) |
| Latency | Time from sending the request to the last token (s), median and 95th percentile, short-answer questions only |
| Tokens/s | Output tokens ÷ (latency − TTFT): decoding speed after the first token |
| GPU memory | Peak GPU memory in use during the run (MB), self-hosted variants only |

Timings are measured with `time.perf_counter()` by `RequestTimer` (`src/metrics/logger.py`). Token counts come from
the server's usage report when available, otherwise from the number of streamed chunks (`token_count_method`).

## 5.4 Results

TODO: paste `results/benchmark_summary.md`.

TODO: 3–4 sentences describing only what the table shows: accuracy of Q4_K_M and AWQ compared with Q8_0 and with
the commercial API, the Turkish vs. English difference, and the speed difference between the variants.

**Difficult case.** TODO: one question from `failure_examples.md` (e.g. a reasoning question), its reference answer,
and what each model answered.
