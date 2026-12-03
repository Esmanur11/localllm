# Self-Hosted Quantized LLM Serving: Quality, Latency and Cost vs. a Commercial API

**SWE015 Final Project · Group 15 · Team LocalLLM · Topic T5 – Self-Hosted LLM Serving Platform**

- 🎥 Demo video: `TODO: video link`
- 📄 Report: `TODO: link or "see submission"`

## 1. Description

Many organizations (for example a university IT unit or a small company) cannot send their data to a commercial LLM API. They ask: *"If we run an LLM on our own hardware, how much quality do we lose, how fast is it, and what does one query cost?"*

LocalLLM answers this with measured numbers. We self-host the open-source model **Qwen2.5-7B-Instruct** with **Ollama** and **vLLM**, compare several quantization formats of the same model, and benchmark them against a commercial API on quality, latency and cost per query. A **Gradio** app serves end users from the self-hosted model and shows latency and cost metrics next to every answer.

| Variant | Format | Served with | Weights |
|---|---|---|---|
| Reference | GGUF Q8_0 | Ollama | [ollama.com/library/qwen2.5](https://ollama.com/library/qwen2.5) (`qwen2.5:7b-instruct-q8_0`) |
| Quantized | GGUF Q4_K_M | Ollama | [ollama.com/library/qwen2.5](https://ollama.com/library/qwen2.5) (`qwen2.5:7b-instruct-q4_K_M`) |
| Quantized | AWQ INT4 | vLLM | [huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) |
| Baseline | OpenAI GPT (`TODO: model name`) | OpenAI API | – |

All measurements run on **one Google Colab T4 GPU (16 GB)** session, so every self-hosted variant is measured on the same hardware.

## 2. Architecture

![Architecture](docs/architecture.png)

`TODO: final diagram (docs/architecture.png). It must match the code.`

Draft data flow:

```mermaid
flowchart LR
    U[User] --> A["Gradio app<br/>app.py"]
    A --> G["generate(model_name, prompt)<br/>src/serving/"]
    G --> O["Ollama<br/>GGUF Q8_0 / Q4_K_M"]
    G --> V["vLLM<br/>AWQ INT4"]
    G --> C["Commercial API<br/>src/baseline/"]
    G --> L["Metrics logger<br/>src/metrics/logger.py"]
    L --> K["Cost calculator<br/>src/cost/"]
    K --> A
    B["Benchmark<br/>src/eval/"] --> G
    B --> R[("results/*.csv")]
```

Every request (from the app or from the benchmark) goes through the same `generate()` client. This makes the measurements comparable.

## 3. Repository structure

```
localllm/
├── app.py                          # Gradio app with live metrics panel
├── README.md
├── CLAUDE.md                       # working guide for the team and AI assistants
├── requirements.txt
├── .env.example                    # template for API keys (no real keys)
├── notebooks/colab_setup.ipynb     # one-click setup on Colab
├── src/
│   ├── serving/                    # model server config + generate() client
│   ├── quantization/               # variant notes and config
│   ├── metrics/logger.py           # TTFT, tokens/s, total latency, memory
│   ├── baseline/commercial_api.py  # commercial API baseline
│   ├── cost/cost_calculator.py     # cost per query
│   └── eval/                       # test_set.jsonl, run_benchmark.py
├── results/                        # benchmark and cost CSV files
└── docs/architecture.png           # architecture diagram
```

## 4. How to run

Model weights are **not** in this repo. The models run in **Ollama** (GGUF) or **vLLM** (AWQ), never inside Docker.

> **Note:** The AWQ INT4 variant needs an NVIDIA GPU and vLLM, so it only runs in **Option A**. Option B runs the two GGUF variants and the commercial API.

### Option A – Google Colab (recommended, used for all measurements)

1. Open [`notebooks/colab_setup.ipynb`](notebooks/colab_setup.ipynb) in Google Colab.
2. **Runtime → Change runtime type → T4 GPU**.
3. 🔑 **Secrets** panel (left sidebar) → add `OPENAI_API_KEY` and enable notebook access.
4. **Runtime → Run all**.
5. Open the `gradio.live` link printed by the last cell.

The notebook installs Ollama and vLLM and downloads the models itself. It also runs the benchmark, copies the results to Google Drive and starts the app. Settings (for example skipping the benchmark) are in the first code cell.

### Option B – Local machine

Requirements: Python 3.10+, Git, and enough free disk space for the two GGUF models.

**1. Install Ollama**

| OS | Install |
|---|---|
| macOS | Download the app from [ollama.com/download](https://ollama.com/download), or `brew install ollama` |
| Linux | `curl -fsSL https://ollama.com/install.sh \| sh` |
| Windows | Download the installer from [ollama.com/download](https://ollama.com/download) |

Check the installation:

```bash
ollama --version
```

The Ollama server must be running. The macOS and Windows apps start it automatically, and on Linux the installer sets it up as a service. If it is not running, start it in a separate terminal:

```bash
ollama serve
```

**2. Download the models**

```bash
ollama pull qwen2.5:7b-instruct-q8_0
ollama pull qwen2.5:7b-instruct-q4_K_M
```

**3. Install and start the app**

```bash
git clone https://github.com/Esmanur11/localllm.git
cd localllm
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and write your own `OPENAI_API_KEY`. Then start the app (**single run command**):

```bash
python app.py
```

Open http://localhost:7860 in your browser.

**4. Optional: run the app in Docker**

Ollama stays on the host, outside the container, because it needs direct access to the GPU / Apple Silicon. The container runs only the Gradio app and reaches Ollama through `host.docker.internal`.

```bash
docker build -t localllm .
```

```bash
docker run --rm -p 7860:7860 --env-file .env -e OLLAMA_BASE_URL=http://host.docker.internal:11434/v1 --add-host=host.docker.internal:host-gateway localllm
```

Open http://localhost:7860. On Linux, Ollama must also listen outside localhost: start it with `OLLAMA_HOST=0.0.0.0 ollama serve`.

## 5. Benchmark

```bash
python -m src.eval.run_benchmark          # TODO: final arguments
```

Run it from the repository root. It sends every question in `src/eval/test_set.jsonl` to each model through `generate()` and writes the results to `results/`. On Colab the notebook runs it for you.

## 6. Results

`TODO: results table from results/benchmark_results.csv and results/cost_comparison.csv.`

Every number in this section comes from our own runs. Prices used for the cost calculation (API token prices, GPU hourly price) are written with their source and date.

## 7. Team and roles

| Role | Technical component | Report section | Video / presentation |
|---|---|---|---|
| Team Leader / Project Manager | Commercial API baseline integration (e.g. OpenAI GPT / Anthropic Claude) and cost-per-query calculation for self-hosted vs. commercial API; team coordination and submission management | 6. Gain and Value; 8. Team and Roles | Gain/value and conclusion (1:40–2:00 in video); team roles slide |
| Backend Developer | System architecture design and self-hosted model serving with vLLM/Ollama (OpenAI-compatible API server, model selection and configuration) | 1. Problem and Scope; 4. Technical Architecture (architecture diagram) | Problem intro and technical architecture (0:00–0:15 and 0:30–0:50 in video) |
| DevOps / Deployment | Deployment setup (Docker, GPU/server environment), latency and throughput logging (TTFT, tokens/s), GitHub repository with README, requirements.txt and single run command | 2. Literature Review (at least 5 verified academic sources) | Literature review (0:15–0:30 in video, literature part) |
| Model / Retrieval Engineer | Preparing and running quantized model variants (GGUF, AWQ, INT8/INT4) and comparing them in the serving setup | 3. Alternative Methods (comparison table, model choice justification) | Alternative methods comparison (0:15–0:30 in video, alternatives part) |
| Evaluation & Testing | Test set construction and benchmark scripts measuring quality, latency and throughput for each quantization format and the commercial API (src/eval/) | 5. Implementation and Results (test set, metrics, results table) | Results presentation (measured metrics and results table) |
| Frontend / UI Developer | Gradio web app: chat interface connected to the self-hosted model (vLLM/Ollama API), live latency/throughput and cost metrics panel, side-by-side comparison of quantized models and the commercial API (app.py) | 7. Limitations and Future Work; 9. References & AI Usage Statement | Live demo / UI part (0:50–1:40 in video); AI usage slide |

## 8. Notes

- **API keys are never committed.** They live in `.env` (listed in `.gitignore`) or in Colab Secrets. `.env.example` shows the required variables without real values.
- **Model weights are not stored in this repo.** They are downloaded from Ollama and Hugging Face (links in section 1).
- **AI tools were used** during development. Every use is listed in the AI Usage Statement in the report.
