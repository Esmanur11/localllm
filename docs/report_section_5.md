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
model into GPU memory. Each question is run once per model. Generation uses the servers' default settings. The
benchmark ran in one Colab session on 4 December 2026 (74 questions × 4 models = 296 requests, no errors). Disk size
and GPU memory per variant were measured separately with `src/quantization/measure_variants.py` on 5 December 2026.

## 5.3 Metrics

| Metric | Definition |
|---|---|
| Accuracy | % of scored questions answered correctly. The answer after "Final answer:" is compared with the reference: whole-word match (with aliases), all-keywords match, numeric match (Turkish and English number formats), or a JSON / exact-format check for instruction-following tasks |
| TTFT | Time from sending the request to the first generated token (s) |
| Latency | Time from sending the request to the last token (s), median and 95th percentile, short-answer questions only |
| Tokens/s | Output tokens ÷ (latency − TTFT): decoding speed after the first token |
| GPU memory | Memory of one variant loaded alone (measured separately, Table 5.2) |

Timings are measured with `time.perf_counter()` by `RequestTimer` (`src/metrics/logger.py`). Token counts come from
the server's usage report when available, otherwise from the number of streamed chunks (`token_count_method`).

## 5.4 Results

> Draft prepared with AI help (Claude) from `results/benchmark_summary.csv`. Evaluation & Testing: check every number
> against the files in `results/` and rewrite the text in your own words.

*Table 5.1 – Quality and speed (70 scored questions per model; latency: short-answer questions only)*

| Model | Accuracy | TR | EN | Hard | Format | TTFT median (s) | TTFT p95 (s) | Latency median (s) | Latency p95 (s) | Tokens/s (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| GGUF Q8_0 (reference) | 84.3 % | 64.0 % | 95.6 % | 80.0 % | 83.3 % | 0.08 | 0.11 | 0.84 | 5.34 | 30.4 |
| GGUF Q4_K_M | 80.0 % | 56.0 % | 93.3 % | 80.0 % | 66.7 % | 0.07 | 0.11 | 0.74 | 4.58 | 34.0 |
| AWQ INT4 | 84.3 % | 64.0 % | 95.6 % | 80.0 % | 100.0 % | 0.08 | 0.10 | 0.56 | 3.69 | 45.1 |
| OpenAI `gpt-5.6-luna` | 98.6 % | 100.0 % | 97.8 % | 100.0 % | 100.0 % | 0.76 | 1.32 | 1.01 | 1.58 | 131.9 |

*Table 5.2 – Model size (`results/variant_measurements.csv`, `results/vllm_awq_log.txt`)*

| Model | Disk | GPU memory |
|---|---|---|
| GGUF Q8_0 | 8.1 GB | 7,532 MiB (Ollama: weights + KV cache) |
| GGUF Q4_K_M | 4.68 GB | 4,535 MiB (Ollama: weights + KV cache) |
| AWQ INT4 | 5.58 GB | 5.29 GiB (vLLM: weights only) |

The Ollama and vLLM memory values measure different things and are not directly comparable.

**Quality.** AWQ INT4 reaches the same overall accuracy as the Q8_0 reference (84.3 %), while Q4_K_M is 4.3 percentage
points lower (80.0 %). The commercial API answers 98.6 % of the questions correctly. All three self-hosted variants are
much weaker in Turkish than in English (56.0–64.0 % vs. 93.3–95.6 %), while the commercial API scores 100.0 % in Turkish.
On the exact-format tasks AWQ and the API answer all 6 correctly, Q8_0 5 and Q4_K_M 4.

**Speed.** The self-hosted variants start answering about ten times faster than the API (median TTFT 0.07–0.08 s vs.
0.76 s), because they run on the same machine and there is no network round trip. After the first token, the API
generates faster (131.9 tokens/s). Among the self-hosted variants AWQ INT4 on vLLM is the fastest (45.1 tokens/s,
median latency 0.56 s), followed by Q4_K_M (34.0) and Q8_0 (30.4).

**Size.** Q4_K_M needs about 42 % less disk space and 40 % less GPU memory on Ollama than Q8_0.

**Corrected GSM8K reference.** All four models answered 2180 to GSM8K test line 1309. The official solution adds Maryam's
$400 difference instead of Sarah's $300, so its reference (2280) is wrong; 2180 is correct (750 + 430 + 700 + 300).
We corrected the reference in `src/eval/test_set.jsonl` (and in `add_gsm8k_subset.py`, so it is reproducible) and
re-scored the stored answers with `src/eval/rescore.py`; no model was run again and no timing changed.

**Difficult case.** *"Bir kalem 12 TL, bir defter 25 TL'dir. Ali 3 kalem ve 2 defter alırsa toplam kaç TL öder?"*
(reference: 86 TL = 3 × 12 + 2 × 25). The commercial API answered 86 TL. Q8_0 and Q4_K_M both answered 101 TL and
AWQ INT4 answered 129 TL. All three self-hosted variants gave only a final number without any calculation, which shows
that a simple two-step Turkish word problem is already difficult for the 7B model under our short-answer instruction.
