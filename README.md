# LocalLLM – Self-Hosted Quantized LLM Serving

**SWE015 Final Project · Group 15 · Topic T5 – Self-Hosted LLM Serving Platform**

Self-hosted quantized LLM serving: quality, latency and cost compared with a commercial API.

- 🎥 Demo video: `TODO: video link`
- 📄 Report: `TODO: link or "see submission"`

## 1. What is this project?

Organizations that cannot send their data to a commercial API ask: *"If we run an LLM on our own hardware, how much quality do we lose, how fast is it, and what does one query cost?"*

This project answers that question with measured numbers. We host an open-source LLM (**Qwen2.5-7B-Instruct**) ourselves with **Ollama** and **vLLM**, compare several quantization formats of the same model, and benchmark them against a commercial API. A **Gradio** web app lets users chat with the self-hosted model and shows latency and cost metrics live.

| Variant | Format | Served with |
|---|---|---|
| Reference | GGUF Q8_0 | Ollama |
| Quantized | GGUF Q4_K_M | Ollama |
| Quantized | AWQ INT4 | vLLM |
| Baseline | Commercial API (OpenAI GPT) | OpenAI API |

## 2. Architecture

![Architecture](docs/architecture.png)

`TODO: one-paragraph description once the diagram is final.`

## 3. Repository structure

| Path | Content | Owner (role) |
|---|---|---|
| `app.py` | Gradio web app | Frontend / UI Developer |
| `src/serving/` | Model server config + shared `generate()` client | Backend Developer |
| `src/quantization/` | Quantized variant notes and config | Model / Quantization Engineer |
| `src/metrics/logger.py` | TTFT, tokens/s, total latency, memory logging | DevOps / Deployment |
| `src/baseline/commercial_api.py` | Commercial API baseline | Team Leader / Project Manager |
| `src/cost/cost_calculator.py` | Cost-per-query calculation | Team Leader / Project Manager |
| `src/eval/` | `test_set.jsonl`, `run_benchmark.py` | Evaluation & Testing |
| `notebooks/` | Google Colab setup notebook | DevOps / Deployment |
| `results/` | Benchmark and cost CSV files | Evaluation & Testing |
| `docs/` | Architecture diagram | Backend Developer |

### 3.1 Shared interfaces

Three functions connect the parts of the system. Every other component talks to the model, the metrics, and the cost logic only through them.

| Interface | Location | Used by |
|---|---|---|
| `generate(model_name, prompt)` | `src/serving/` | `app.py`, `src/eval/run_benchmark.py` |
| `RequestTimer` + `append_to_csv(record, path)` | `src/metrics/logger.py` | `src/serving/`, `app.py`, `src/eval/run_benchmark.py` |
| Cost-per-query function | `src/cost/cost_calculator.py` | `app.py`, `src/eval/run_benchmark.py` |

> Signatures marked *(proposed)* below are a starting point. The owning role finalizes them and updates this section.

### 3.2 Component details

#### `app.py`
- **Purpose:** The Gradio web app. A user types a question, picks a model, and sees the answer together with live speed and cost metrics.
- **Contents:**
  - A Gradio interface with a model selector (Q8_0, Q4_K_M, AWQ INT4, commercial API), a question box, an answer area, and a metrics panel (TTFT, tokens/s, total time, memory, cost per query).
  - A handler that calls `generate(model_name, prompt)`, then passes the token counts and timing to the cost function and shows everything on screen.
  - On Colab, launched with `share=True` so a public `gradio.live` link is printed.
- **Depends on:** `src/serving/` (`generate`), `src/metrics/logger.py` (metrics shown in the panel), `src/cost/cost_calculator.py` (cost per query).
- **Used by:** End users; started from `notebooks/`.
- **Owner:** Frontend / UI Developer

#### `README.md`
- **Purpose:** The entry point of the repository. Explains what the project is, how to run it, and where each part lives.
- **Contents:** Project summary, architecture, repository structure, run instructions (Colab and local), results table (filled in only from our own measured CSV files), team roles, and notes.
- **Depends on:** All components. It must be updated when an interface or run command changes.
- **Used by:** Team members, instructors, and anyone who clones the repo.
- **Owner:** DevOps / Deployment

#### `requirements.txt`
- **Purpose:** Lists the Python packages needed to run the project, so everyone installs the same set.
- **Contents:** Packages for the UI (Gradio), the commercial API client, HTTP calls to Ollama / vLLM, environment variables, and result analysis. vLLM is installed only in the Colab notebook because it needs an NVIDIA GPU.
- **Depends on:** The imports used in `app.py` and `src/`.
- **Used by:** `pip install -r requirements.txt` (local) and `notebooks/` (Colab).
- **Owner:** DevOps / Deployment

#### `.env.example`
- **Purpose:** A template that shows which secrets and settings the project needs, without containing any real values.
- **Contents:** Placeholder entries for `OPENAI_API_KEY`, the commercial model name, the Ollama and vLLM server URLs, and an optional Hugging Face token.
- **Depends on:** Nothing.
- **Used by:** Each developer copies it to `.env` and fills in their own values. `src/baseline/commercial_api.py` and `src/serving/` read those values at runtime.
- **Owner:** DevOps / Deployment
- **Note:** Real API keys live **only** in `.env` (or in Colab Secrets). `.env` is in `.gitignore` and is never committed.

#### `.gitignore`
- **Purpose:** Tells Git which files must never be committed.
- **Contents:** `.env`, virtual environments, Python caches, notebook checkpoints, OS/editor files, and **model weight files** (`*.gguf`, `*.safetensors`, `*.bin`, `models/`, etc.).
- **Depends on:** Nothing.
- **Used by:** Git, for every team member.
- **Owner:** DevOps / Deployment
- **Note:** Model weights are not stored in the repo. They are downloaded from Ollama / Hugging Face when needed.

#### `src/serving/`
- **Purpose:** Runs the self-hosted model variants and gives the rest of the project **one** way to reach them.
- **Contents:**
  - Configuration for the two serving backends: Ollama (GGUF Q8_0, GGUF Q4_K_M) and vLLM (AWQ INT4).
  - `generate(model_name, prompt)`: the single shared entry point.
    - **Takes:** `model_name` (which variant to use), `prompt` (the user question).
    - **Returns** *(proposed)*: the answer text, input and output token counts, and the metrics record returned by `RequestTimer.finish()`.
    - Internally it picks the right backend for `model_name`, streams the response so TTFT can be measured, and measures the call with `RequestTimer` (`start()` before the request, `mark_first_token()` on the first text chunk, `finish()` after the last chunk).
    - *(Proposed)* Commercial model names are forwarded to `src/baseline/commercial_api.py`, so callers use the same function for every model.
- **Depends on:** Ollama and vLLM servers (started in `notebooks/`), `src/quantization/` (model names / variant config), `src/metrics/logger.py`, `src/baseline/commercial_api.py`.
- **Used by:** `app.py`, `src/eval/run_benchmark.py`.
- **Owner:** Backend Developer

#### `src/quantization/`
- **Purpose:** Documents and configures the quantized versions of Qwen2.5-7B-Instruct that we compare.
- **Contents:**
  - Notes for each variant: GGUF Q8_0 (reference), GGUF Q4_K_M, AWQ INT4. Covers the source (Ollama tag or Hugging Face repo), how it is loaded, and which backend serves it.
  - A small config that maps each `model_name` used in `generate()` to its backend and model identifier.
  - Observations on the quality vs. size trade-off, added after the benchmark runs.
- **Depends on:** Ollama / Hugging Face model sources.
- **Used by:** `src/serving/` (which model to load), `notebooks/` (which models to pull), `README.md` (variant table).
- **Owner:** Model / Quantization Engineer

#### `src/metrics/logger.py`
- **Purpose:** A stopwatch for every request. Measures how fast each model answers and how much memory is in use, and returns one record (a dict) per request.
- **Contents:**
  - `RequestTimer(model_name, backend, prompt_id=None)`: one timer per request. `backend` is `"ollama"`, `"vllm"` or `"openai"`.
    - `start()`: call right before sending the request.
    - `mark_first_token()`: call on every text chunk. Only the first call is recorded (TTFT).
    - `count_chunk()`: counts streamed chunks, used as a fallback token count.
    - `finish(output_tokens=None, input_tokens=None)` **returns** a record with: `timestamp`, `model_name`, `backend`, `prompt_id`, `ttft_s`, `total_s`, `tokens_per_s`, `input_tokens`, `output_tokens`, `token_count_method` (`"usage"` or `"chunks"`), `gpu_mem_used_mb`, `ram_used_mb`.
    - `tokens_per_s = output_tokens / (total_s - ttft_s)` (decode speed, i.e. after the first token).
  - `append_to_csv(record, path)`: appends one record to a CSV file and writes the header if the file is new.
- **Depends on:** Python standard library, `psutil` (RAM), `pynvml` from `nvidia-ml-py` (GPU memory). Without a GPU, or without these packages, the memory fields are `None`.
- **Used by:** `src/serving/` (wraps every `generate` call), `src/eval/run_benchmark.py` (benchmark CSV), `app.py` (live metrics panel).
- **Owner:** DevOps / Deployment

#### `src/baseline/commercial_api.py`
- **Purpose:** Sends the same questions to a commercial API (OpenAI GPT) so the self-hosted models have a baseline to compare against.
- **Contents:**
  - A function *(proposed name: `generate_commercial(prompt, model=None)`)* that calls the OpenAI API with streaming.
    - **Takes:** the prompt and, optionally, the model name (default read from `.env`).
    - **Returns:** the same structure as `generate()` (answer text, token counts, metrics), so results can be compared directly.
  - Reads `OPENAI_API_KEY` from `.env` / Colab Secrets. The key is never written in code.
- **Depends on:** `.env`, the `openai` package, `src/metrics/logger.py`.
- **Used by:** `src/serving/` (forwarding commercial model names), `src/eval/run_benchmark.py`, `app.py`.
- **Owner:** Team Leader / Project Manager

#### `src/cost/cost_calculator.py`
- **Purpose:** Calculates how much one question costs, for both the self-hosted models and the commercial API, so they can be compared fairly.
- **Contents:**
  - A cost-per-query function *(proposed name: `cost_per_query(model_name, input_tokens, output_tokens, latency_s)`)*.
    - **Self-hosted models:** cost is based on GPU time, i.e. the GPU hourly price multiplied by the request time.
    - **Commercial API:** cost is based on the provider's per-token prices for input and output tokens.
    - **Returns:** the cost of that single query.
  - A clearly documented place for the price assumptions (GPU hourly price, API token prices), with their source and date. Prices are taken from official pricing pages, not invented.
- **Depends on:** Token counts and latency from the `RequestTimer` record returned with `generate()`.
- **Used by:** `app.py` (live cost in the metrics panel), `src/eval/run_benchmark.py` / `results/cost_comparison.csv`.
- **Owner:** Team Leader / Project Manager

#### `src/eval/`
- **Purpose:** Tests every model variant on the same set of questions and saves the results, so quality and speed can be compared.
- **Contents:**
  - `test_set.jsonl`: the fixed question set, one JSON object per line (e.g. `id`, `category`, `question`, `reference_answer`).
  - `run_benchmark.py`: for every model and every question, calls `generate(model_name, prompt)`, records the metrics, scores answer quality against the reference answer, and writes the results to `results/`. The scoring method is decided and documented by this role.
- **Depends on:** `src/serving/` (`generate`), `src/metrics/logger.py`, `src/cost/cost_calculator.py`.
- **Used by:** `results/` (output), `README.md` and the report (results table).
- **Owner:** Evaluation & Testing

#### `notebooks/`
- **Purpose:** One Google Colab notebook that sets up the whole system on a T4 GPU and runs it from start to finish.
- **Contents:** `colab_setup.ipynb`. It checks the GPU, mounts Google Drive, clones the repo, installs packages, and loads the API key from Colab Secrets. Then it starts Ollama, pulls the GGUF models and benchmarks them, stops Ollama, starts vLLM (in its own virtual environment) for the AWQ model and benchmarks it. Finally it copies `results/*.csv` to Drive and launches `app.py` with a public link. Ollama and vLLM run one after the other because they do not fit into the T4's 16 GB together.
- **Depends on:** `requirements.txt`, `src/quantization/` (model list), `src/serving/`, `src/eval/`, `app.py`.
- **Used by:** Anyone running the project on Colab (Option A in *How to run*).
- **Owner:** DevOps / Deployment

#### `results/`
- **Purpose:** Stores the measured output of the benchmark and cost comparison as CSV files.
- **Contents:** `benchmark_results.csv` (quality and speed per model and question), `cost_comparison.csv` (cost per query per model), and per-request records written with `append_to_csv()`.
- **Depends on:** `src/eval/run_benchmark.py`, `src/metrics/logger.py`, `src/cost/cost_calculator.py`.
- **Used by:** `README.md` (results section), the final report, and any plots.
- **Owner:** Evaluation & Testing + Team Leader / Project Manager
- **Note:** Every number in these files comes from our own runs. Nothing is filled in by hand.

#### `docs/`
- **Purpose:** Holds the architecture diagram that shows how the parts connect.
- **Contents:** `architecture.png`: user → Gradio (`app.py`) → `generate()` → Ollama / vLLM / commercial API, with the logger and cost calculator alongside, and results written to `results/`.
- **Depends on:** The actual design of `src/serving/` and the other components.
- **Used by:** `README.md` (section 2) and the report.
- **Owner:** Backend Developer

## 4. How to run

### Option A – Google Colab (recommended, needs a GPU)

1. Open `notebooks/colab_setup.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Add your OpenAI key in the 🔑 **Secrets** panel as `OPENAI_API_KEY`.
4. Click **Runtime → Run all**.
5. Open the `gradio.live` link printed at the end.

### Option B – Local machine

Requirements: Python 3.10+, [Ollama](https://ollama.com).

```bash
git clone https://github.com/Esmanur11/localllm.git
cd localllm
pip install -r requirements.txt
cp .env.example .env          # then write your own API key into .env

ollama pull qwen2.5:7b-instruct-q8_0
ollama pull qwen2.5:7b-instruct-q4_K_M

python app.py
```

Open http://localhost:7860 in your browser. (The AWQ variant needs an NVIDIA GPU and vLLM, so it is only available in Option A.)

### Run the benchmark

```bash
python -m src.eval.run_benchmark   # TODO: final arguments
```

Results are written to `results/`.

## 5. Results

`TODO: results table (copied from results/benchmark_results.csv and results/cost_comparison.csv). Every number comes from our own runs.`

## 6. Team

| Role | Member |
|---|---|
| Team Leader / Project Manager | TODO |
| Backend Developer | TODO |
| DevOps / Deployment | TODO |
| Model / Quantization Engineer | TODO |
| Evaluation & Testing | TODO |
| Frontend / UI Developer | TODO |

## 7. Notes

- API keys are **never** committed: they live in `.env`, which is listed in `.gitignore`.
- Model weights are **not** stored in this repo. They are downloaded from Ollama / Hugging Face.
- AI tools were used during development. See the AI Usage Statement in the report.