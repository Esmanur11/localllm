# CLAUDE.md – LocalLLM working guide

Working guide for the team and for AI assistants (Claude, ChatGPT, Copilot, …) on this repo.
Read it before changing code or writing report text. Keep it up to date when a decision changes.

## 1. Project

- **Course:** SWE015 Final Project · **Group 15** · **Team LocalLLM**
- **Topic:** T5 – Self-Hosted LLM Serving Platform
- **Title:** Self-Hosted Quantized LLM Serving: Quality, Latency and Cost vs. a Commercial API
- **Submission:** Sunday, 6 December 2026, 23:59. Report PDF, presentation PDF, 2-minute video link and repo link, **uploaded by every student individually**. Presentations: weeks 13–14, everyone attends.
- **Grading:** 0 / 50 / 100 only.

**Problem.** An organization that cannot send its data to a commercial API (for example a university IT unit or a small company) asks: *"If we run an LLM on our own hardware, how much quality do we lose, how fast is it, and what does one query cost?"*

**Goal.** Self-host an open-source LLM, compare quantization formats, benchmark them against a commercial API on quality, latency and cost, and show this live in an app.

**Success criteria (from the roadmap).** Show with our own measurements that a quantized self-hosted model keeps quality at an acceptable level (compared with the reference variant and the commercial API), lowers the cost per query, and keeps the data inside the organization.

**The assignment requires (T5):** a model served with vLLM or Ollama; a comparison of quantization formats; a benchmark against a commercial API on quality, latency and cost; and an app that serves users from the self-hosted model and shows latency and cost metrics.

## 2. Tech stack and decisions

| Topic | Decision |
|---|---|
| Model | Qwen2.5-7B-Instruct (open source) |
| Variants | GGUF Q8_0 (reference), GGUF Q4_K_M, AWQ INT4 |
| Serving | Ollama for GGUF (`http://localhost:11434/v1`), vLLM **0.34.0** for AWQ (`http://localhost:8000/v1`, tested on Colab T4). Both are OpenAI-compatible. |
| Hardware | One Google Colab T4 (16 GB). Nobody has an NVIDIA GPU, so **all measurements run on Colab** for a fair comparison. Ollama and vLLM do not fit together, so they run one after the other. |
| Commercial API | OpenAI `gpt-5.6-luna` (cost-sensitive, nano-like tier). Its default reasoning effort is `medium`; `commercial_api.py` sends `reasoning_effort="none"` so no hidden reasoning tokens distort TTFT and token counts. |
| UI | Gradio (`app.py`) |
| Setup | `notebooks/colab_setup.ipynb` (Run all) for measurements; optional `Dockerfile` for the Gradio app (Ollama stays on the host). |
| Language | Python 3.10+. Code, comments, README and report are in English. |

Model sources: `qwen2.5:7b-instruct-q8_0`, `qwen2.5:7b-instruct-q4_K_M` (Ollama library) and `Qwen/Qwen2.5-7B-Instruct-AWQ` (Hugging Face).

## 3. Repository structure

| Path | Must contain | Role |
|---|---|---|
| `app.py` | Gradio chat app: model selector, answer, live metrics panel (TTFT, tokens/s, total time, cost per query), side-by-side mode. It must start with `python app.py`. | Frontend / UI Developer |
| `README.md` | Description, architecture, setup, single run command, benchmark, results, roles, notes | DevOps / Deployment |
| `CLAUDE.md` | This guide | DevOps / Deployment |
| `requirements.txt` | Python packages (vLLM is installed only in the notebook) | DevOps / Deployment |
| `.env.example` | Variable names only, no real keys | DevOps / Deployment |
| `.gitignore` | `.env`, model weights (`*.gguf`, `*.safetensors`, …), caches | DevOps / Deployment |
| `notebooks/colab_setup.ipynb` | One-click Colab setup: GPU check → Drive → clone → Ollama → benchmark → vLLM → benchmark → copy results → app | DevOps / Deployment |
| `src/serving/` | Server config + `generate()` client | Backend Developer |
| `src/quantization/` | Notes per variant (source, how it is loaded, disk size, memory) + config mapping `model_name` → backend/model id | Model / Retrieval Engineer |
| `src/metrics/logger.py` | `RequestTimer`, `append_to_csv` | DevOps / Deployment |
| `src/baseline/commercial_api.py` | Commercial API call with streaming and token usage | Team Leader / Project Manager |
| `src/cost/cost_calculator.py` | Cost-per-query function + price assumptions with source and date | Team Leader / Project Manager |
| `src/eval/test_set.jsonl` | 50–100 questions (Turkish + English) with reference answers, at least one hard case. Public data subsets are cited. | Evaluation & Testing |
| `src/eval/run_benchmark.py` | Runs all variants + API on the test set and writes `results/benchmark_results.csv` | Evaluation & Testing |
| `results/` | `benchmark_results.csv`, `cost_comparison.csv` (only from real runs) | Evaluation & Testing, Team Leader / Project Manager |
| `docs/architecture.png` | Final architecture diagram that matches the code (R3) | Backend Developer |

## 4. Shared interfaces

Shared functions live in **one place** and are imported, never copied. Signatures marked *proposed* are not final until the owning role confirms them here.

### 4.1 `generate(model_name, prompt, prompt_id=None)` – `src/serving/` (implemented)

```python
from src.serving import generate, MODELS
text, record = generate("qwen2.5-7b-q4_k_m", "What is quantization?", prompt_id=None)
```

- The single entry point to every model. `app.py` and `run_benchmark.py` call only this function.
- `model_name` keys (confirmed by Backend Developer, `MODELS` in `src/serving/client.py`):

| Key | Backend | Model id on the server |
|---|---|---|
| `qwen2.5-7b-q8_0` | Ollama | `qwen2.5:7b-instruct-q8_0` |
| `qwen2.5-7b-q4_k_m` | Ollama | `qwen2.5:7b-instruct-q4_K_M` |
| `qwen2.5-7b-awq` | vLLM | `Qwen/Qwen2.5-7B-Instruct-AWQ` |
| `openai` | OpenAI API | `OPENAI_MODEL`, handled by `src/baseline/commercial_api.py` |

- Calls the backend with `stream=True` and `stream_options={"include_usage": True}` so TTFT and token counts can be measured, and measures the call with `RequestTimer`.
- Returns `(answer_text, record)`, where `record` is the logger record (section 4.2).
- Unknown keys raise `ValueError`. Server errors (e.g. server not running) are raised as `openai` exceptions; the caller decides how to show them.

### 4.2 Logger – `src/metrics/logger.py` (implemented)

```python
timer = RequestTimer(model_name, backend, prompt_id=None)   # backend: "ollama" | "vllm" | "openai"
timer.start()                       # right before sending the request
timer.mark_first_token()            # on every text chunk; only the first call counts
timer.count_chunk()                 # on every text chunk; fallback token count
record = timer.finish(output_tokens=None, input_tokens=None)   # from the API usage field
append_to_csv(record, "results/benchmark_results.csv")
```

Record fields: `timestamp`, `model_name`, `backend`, `prompt_id`, `ttft_s`, `total_s`, `tokens_per_s`, `input_tokens`, `output_tokens`, `token_count_method` (`"usage"` or `"chunks"`), `gpu_mem_used_mb`, `ram_used_mb`.

- `tokens_per_s = output_tokens / (total_s - ttft_s)`, i.e. the decode speed after the first token.
- Memory fields are `None` when there is no GPU or when `psutil` / `nvidia-ml-py` are missing.
- Durations use `time.perf_counter()`, not `time.time()`.

### 4.3 Cost per query – `src/cost/cost_calculator.py`

- `cost_per_query(record) -> float | None` (USD). `record` is the record returned by `generate()`. It is used by `app.py` and the cost comparison.
- Prices are filled in with source and date (4 Dec 2026): `gpt-5.6-luna` $0.20 / $1.20 per 1M input / output tokens (OpenAI pricing page); self-hosted $0.5619636 per hour = Colab Enterprise T4 + 2 N1 vCPU + 13 GiB N1 memory, us-central1 (cloud.google.com/colab/pricing). The "Price" column already includes the management fee (confirmed by the Team Leader / Project Manager from the page footnote).
- Commercial API: token count × the API's current token price.
- Self-hosted: hourly hardware cost ÷ questions answered per hour (throughput comes from our benchmark).
- Every price (API token price, Colab / GPU hourly price) is written with its source and date. These are the only external numbers allowed.

### 4.4 Environment variables

Defined in `.env.example` (local), set by the notebook (Colab) and passed with `-e` / `--env-file` (Docker). Code reads them with `os.getenv(...)`; do not use other names.

| Variable | Default | Read by |
|---|---|---|
| `OPENAI_API_KEY` | – (secret) | `src/baseline/commercial_api.py` |
| `OPENAI_MODEL` | `gpt-5.6-luna` | `src/baseline/commercial_api.py` |
| `OPENAI_REASONING_EFFORT` | `none` | `src/baseline/commercial_api.py` |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` (Docker: `http://host.docker.internal:11434/v1`) | `src/serving/` |
| `VLLM_BASE_URL` | `http://localhost:8000/v1` | `src/serving/` |
| `HF_TOKEN` | – (optional) | model downloads |

`OLLAMA_HOST` is **not** used by our code. It is Ollama's own server setting (for example `OLLAMA_HOST=0.0.0.0 ollama serve`).

### 4.5 Commands

- Benchmark: `python -m src.eval.run_benchmark --models <keys> --test-set src/eval/test_set.jsonl --output results/benchmark_results.csv [--repeats N] [--warmup 2] [--limit N]`, run from the repo root. `-m` is needed so `from src.… import …` works. Then `python -m src.eval.summarize` builds `results/benchmark_summary.md` and `results/failure_examples.md`.
- Quality = accuracy of automatic scoring against `reference_answer` (exact / keyword / numeric / JSON / regex checks, see `src/eval/scoring.py`). No LLM-as-judge.
- Scoring tests: `python -m pytest tests/ -q`
- App: `python app.py`. For Colab, `app.py` defines a module-level Gradio object named `demo` and only calls `demo.launch()` under `if __name__ == "__main__":`.

## 5. Roles

Role names and descriptions are copied **exactly** from the Excel registration (Members sheet). The report's role table (section 8, R9) must use the same text. Do not rename roles.

| Role | Technical component | Report section | Video / presentation |
|---|---|---|---|
| Team Leader / Project Manager | Commercial API baseline integration (e.g. OpenAI GPT / Anthropic Claude) and cost-per-query calculation for self-hosted vs. commercial API; team coordination and submission management | 6. Gain and Value; 8. Team and Roles | Gain/value and conclusion (1:40–2:00 in video); team roles slide |
| Backend Developer | System architecture design and self-hosted model serving with vLLM/Ollama (OpenAI-compatible API server, model selection and configuration) | 1. Problem and Scope; 4. Technical Architecture (architecture diagram) | Problem intro and technical architecture (0:00–0:15 and 0:30–0:50 in video) |
| DevOps / Deployment | Deployment setup (Docker, GPU/server environment), latency and throughput logging (TTFT, tokens/s), GitHub repository with README, requirements.txt and single run command | 2. Literature Review (at least 5 verified academic sources) | Literature review (0:15–0:30 in video, literature part) |
| Model / Retrieval Engineer | Preparing and running quantized model variants (GGUF, AWQ, INT8/INT4) and comparing them in the serving setup | 3. Alternative Methods (comparison table, model choice justification) | Alternative methods comparison (0:15–0:30 in video, alternatives part) |
| Evaluation & Testing | Test set construction and benchmark scripts measuring quality, latency and throughput for each quantization format and the commercial API (src/eval/) | 5. Implementation and Results (test set, metrics, results table) | Results presentation (measured metrics and results table) |
| Frontend / UI Developer | Gradio web app: chat interface connected to the self-hosted model (vLLM/Ollama API), live latency/throughput and cost metrics panel, side-by-side comparison of quantized models and the commercial API (app.py) | 7. Limitations and Future Work; 9. References & AI Usage Statement | Live demo / UI part (0:50–1:40 in video); AI usage slide |


## 6. TODO checklist per role

Deadlines come from the roadmap calendar (2026). Items dated 1–2 Dec are already overdue.

**Team Leader / Project Manager**
- [ ] 1 Dec · API account + `src/baseline/commercial_api.py` (streaming, token usage, uses the logger)
- [ ] 1 Dec · Choose the commercial model name and write it in section 2
- [ ] 3 Dec · `src/cost/cost_calculator.py` + `results/cost_comparison.csv`, prices with source and date
- [ ] 4 Dec · Draft of report sections 6 and 8
- [ ] 5 Dec · Merge report and slides
- [ ] 6 Dec · Check that all 6 members uploaded the submission

**Backend Developer**
- [x] 4 Dec · `generate()` in `src/serving/client.py`, model keys as in section 4.1 (tested locally against a fake OpenAI-compatible server)
- [ ] First real run of `generate()` on Colab against Ollama and vLLM
- [x] 4 Dec · `docs/architecture.png` that matches the code (generated by `docs/make_architecture.py`)
- [x] 4 Dec · Report sections 1 and 4 (`docs/report_sections_1_4.md`)

**DevOps / Deployment**
- [x] 1 Dec · Repo skeleton, `requirements.txt`, `.env.example`, `.gitignore`
- [x] 2 Dec · `src/metrics/logger.py`
- [x] Colab notebook draft
- [x] Colab test: Ollama + both GGUF models and vLLM 0.34.0 + AWQ start on T4 (3 Dec)
- [ ] Check whether Ollama returns token `usage` when streaming
- [ ] 3 Dec · Open and verify the literature sources (section 8)
- [ ] 4 Dec · Draft of report section 2
- [ ] 6 Dec · Fresh setup test following the README

**Model / Retrieval Engineer**
- [x] 4 Dec · Notes and config in `src/quantization/` (`README.md`, `variants.py`)
- [x] Disk size Q8_0 = 8.1 GB, Q4_K_M = 4.7 GB (`ollama list` on Colab)
- [x] 5 Dec · Disk size + GPU memory of all variants (`results/variant_measurements.csv`, AWQ weights from `results/vllm_awq_log.txt`)
- [x] 4 Dec · Report section 3 (`docs/report_section_3.md`)

**Evaluation & Testing**
- [x] 4 Dec · Final `src/eval/test_set.jsonl`: 74 questions (54 team-written, 27 TR + 27 EN, and 20 from the GSM8K test split, seed 42)
- [x] 4 Dec · `src/eval/run_benchmark.py`, `src/eval/scoring.py`, `src/eval/summarize.py` (tested against a fake OpenAI-compatible server through the real `generate()`)
- [ ] Run on Colab on all variants + API → `results/benchmark_results.csv`
- [ ] 3 Dec · Pick at least one hard case and one failure example (for section 7)
- [ ] 4 Dec · Draft of report section 5 with the results table

**Frontend / UI Developer**
- [ ] 1 Dec · Gradio skeleton with mock answers
- [ ] 2 Dec · Connected to `generate()`
- [ ] 3 Dec · Metrics panel + cost + side-by-side mode
- [ ] 4 Dec · Collect everyone's AI usage notes
- [ ] 4 Dec · Draft of report sections 7 and 9
- [ ] 5 Dec · Record the demo for the video

**Everyone**
- [ ] 5 Dec · Own slide + own part of the video narration
- [ ] 6 Dec · Upload the full submission from your own account, preferably before 20:00

## 7. Current repo status

Status on 5 Dec 2026.

**Done:** all code, the Colab benchmark (4 Dec, 296 requests, no errors; GSM8K line 1309 reference corrected and re-scored), per-variant disk and GPU memory (5 Dec), README results, `app.py` tested on a MacBook with Ollama, report drafts for Sections 2 and 5–9 in `docs/`. Ollama does return token `usage` when streaming (`token_count_method = usage` for every row). A Dockerfile exists, matching the Excel DevOps component.

**Missing:**
- Section owners check and rewrite their drafts in `docs/` and remove the draft boxes
- Section 3: replace the "strongest … upper baseline" wording (the baseline is the low-cost `gpt-5.6-luna`)
- Section 8: names and student IDs; Section 9: every member's AI usage notes
- Video (script + recording) and the video / report links in the README
- 6 Dec: fresh setup test following the README; every member uploads the submission

## 8. Literature (Section 2 of the report)

The roadmap lists these 5 papers as a starting point. DevOps / Deployment must open each one, read it, and describe it in their own words. Any new source must also be opened and checked before it is used.

1. Kwon et al., 2023 – Efficient Memory Management for LLM Serving with PagedAttention (vLLM), SOSP 2023
2. Lin et al., 2023 – AWQ: Activation-aware Weight Quantization
3. Frantar et al., 2022 – GPTQ (ICLR 2023)
4. Dettmers et al., 2022 – LLM.int8()
5. Xiao et al., 2022 – SmoothQuant (ICML 2023)

## 9. Project rules

Breaking these rules means a grade of 0 or at most 50.

1. **No invented numbers.** Every number in the README, report, slides and video comes from our own runs. Numbers from an AI answer, a paper or a model card count as fabricated results (grade 0). The only exception is external prices (API token price, GPU hourly price), and they are written with their source and date.
2. **Verified references only.** Every reference is opened and checked. A paper that does not exist, or does not say what we claim, counts as fabricated (grade 0).
3. **No secrets or weights in the repo.** API keys live only in `.env` (git-ignored) or in Colab Secrets. Model weights are never committed; link to Ollama or Hugging Face instead.
4. **Every AI use is logged.** For each use, record: tool, what it was used for, file or report section, team member, and how the output was checked. Give the notes to the Frontend / UI Developer role, who builds the AI Usage Statement table (report section 9 + one slide). Undeclared AI use means at most 50.
5. **Everyone can explain everything.** Any member may be asked about any part of the project in class.
6. **No personal or confidential data** in AI tools or in the test set.
7. **No copying** code, text or slides from other teams or sources.

## 10. Instructions for AI assistants

- Follow sections 4 and 9. Do not rename shared functions, model keys or file paths without updating this file.
- Never write benchmark results, performance numbers, prices or references that you have not seen in this repo's `results/` files or in a source the user has verified. Use `TODO` instead.
- Never put API keys in code. Read them from environment variables.
- Write code, comments and docs in English. Keep code simple enough for its owner to explain in class.
- At the end of each session, summarize in 2–3 sentences what you helped with, for the AI Usage Statement.
