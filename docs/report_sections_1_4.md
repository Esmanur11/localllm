# Report – Sections 1 and 4

Author role: Backend Developer · SWE015 Final Project · Group 15 · Team LocalLLM

---

## 1. Problem and Scope

### 1.1 Problem

Large language models (LLMs) are now used for everyday tasks such as answering questions, summarizing documents and drafting text. The easiest way to use them is a commercial API: the organization sends each prompt to the provider's servers and receives the answer. For many organizations this is not acceptable. A university IT unit that handles student records, a hospital, a law office or a small company with confidential customer data may not be allowed to send this data to a third party, because of privacy rules, contracts or internal policy.

The alternative is to run an open-source LLM on the organization's own hardware. Then no prompt leaves the organization. However, a 7-billion-parameter model in full 16-bit precision needs more GPU memory than an affordable single GPU offers once the memory for the context (KV cache) is included. Quantization solves this by storing the model weights with fewer bits (for example 8 or 4 bits instead of 16). This makes the model smaller and often faster, but it may lower the quality of the answers.

An organization that considers self-hosting therefore needs answers to three practical questions:

1. **Quality:** How much answer quality do we lose with a quantized self-hosted model compared with a higher-precision version of the same model and with a commercial API?
2. **Latency:** How fast is it for a user — how long until the first word appears, and how fast is the rest of the answer generated?
3. **Cost:** What does one query cost on our own hardware compared with paying a commercial API per token?

These questions are usually answered with numbers from papers or model cards, which are measured on other hardware and other tasks. Our project answers them with **our own measurements** on one fixed, low-cost GPU.

### 1.2 Goal

We build a small self-hosted LLM serving platform and use it to measure the trade-off between quality, latency and cost. Concretely, we:

- serve the open-source model **Qwen2.5-7B-Instruct** on our own GPU with two OpenAI-compatible serving engines, **Ollama** and **vLLM**;
- compare three quantization variants of the same model: **GGUF Q8_0** (reference), **GGUF Q4_K_M** and **AWQ INT4**;
- benchmark these variants against a commercial **OpenAI GPT** model on the same test set;
- provide a **Gradio web app** in which a user can ask questions to the self-hosted model and sees the latency and cost of every answer, also side by side with another variant or the commercial API.

### 1.3 Target users

- **Decision makers** in an organization that cannot use a commercial API (for example an IT manager) who need evidence before they buy hardware.
- **End users** inside the organization who use the chat app and need answers that are fast enough to be useful.
- **Engineers** who want a simple, reproducible template for serving and measuring a quantized model.

### 1.4 Scope

**In scope**

| Area | What we do |
|---|---|
| Model | One model family and size: Qwen2.5-7B-Instruct. Keeping the base model fixed means that differences come from the quantization format and the serving engine, not from a different model. |
| Quantization formats | GGUF Q8_0, GGUF Q4_K_M (served by Ollama) and AWQ INT4 (served by vLLM). We use pre-quantized weights published by Ollama and by the Qwen team on Hugging Face; we do not quantize the model ourselves. |
| Serving | Ollama and vLLM, both exposing the OpenAI-compatible `/v1/chat/completions` endpoint with streaming. |
| Commercial baseline | One OpenAI GPT model, called through the official API with streaming. |
| Hardware | One NVIDIA T4 GPU (16 GB) on Google Colab. Every self-hosted variant is measured on this same GPU. |
| Metrics | Answer quality on our own test set (Turkish and English questions with reference answers), time to first token (TTFT), decode speed (tokens per second), total response time, input and output token counts, GPU and RAM memory use, and cost per query. |
| Application | A Gradio chat app with a model selector, a live metrics panel and a side-by-side comparison mode. |

**Out of scope**

- Training or fine-tuning the model.
- Other model families or sizes, and models that do not fit on a single T4.
- Multi-GPU setups and other GPU types; the comparison is about formats on one fixed GPU, not about hardware.
- Production features such as user accounts, authentication, autoscaling and monitoring.
- Load testing with many concurrent users.
- Retrieval-augmented generation (RAG) over the organization's documents.

### 1.5 Success criteria

The project is successful if our own measurements show whether a quantized self-hosted model:

1. keeps answer quality at an acceptable level compared with the reference variant (Q8_0) and with the commercial API,
2. lowers the cost per query compared with the commercial API, and
3. keeps all data inside the organization,

and if the Gradio app serves users from the self-hosted model and shows the measured latency and cost for each answer.

---

## 4. Technical Architecture

### 4.1 Overview

Figure 1 shows the architecture. The system has four layers:

1. **Clients:** the Gradio app (`app.py`) for end users and the benchmark script (`src/eval/run_benchmark.py`) for the evaluation.
2. **Serving layer:** one function, `generate()` in `src/serving/client.py`, which is the single entry point to every model.
3. **Model servers:** Ollama and vLLM run on the Colab T4 GPU (self-hosted, data stays inside); the OpenAI API runs outside the organization.
4. **Measurement and cost:** `RequestTimer` in `src/metrics/logger.py` measures every request; `src/cost/cost_calculator.py` turns a measurement into a cost per query; benchmark results are written to `results/benchmark_results.csv`.

![Figure 1 – LocalLLM system architecture](architecture.png)

*Figure 1 – LocalLLM system architecture. Green: self-hosted components on the Colab T4 GPU, where data stays inside the organization. Red: the commercial API, where data leaves the organization. The diagram is generated from `docs/make_architecture.py` and uses the same names as the code.*

The most important design decision is that **both clients use the same `generate()` function**. The app and the benchmark therefore send requests in exactly the same way and measure them with exactly the same code. A latency number shown in the app and a latency number in the results table are directly comparable.

### 4.2 Components

| Component | File | Responsibility |
|---|---|---|
| Gradio app | `app.py` | Chat interface: model selection, answer display, live metrics panel (TTFT, tokens/s, total time, cost per query) and side-by-side mode. Calls only `generate()`. |
| Benchmark | `src/eval/run_benchmark.py` | Sends every question in `src/eval/test_set.jsonl` to every model through `generate()` and appends each record to `results/benchmark_results.csv`. |
| Serving client | `src/serving/client.py` | `generate(model_name, prompt, prompt_id=None)` looks up the model in `MODELS`, sends a streaming request to the right server, measures it and returns `(text, record)`. |
| Model registry | `MODELS` in `src/serving/client.py` | Maps each model key to a backend and the model id on that server (Table 4.1). |
| Ollama server | started by the Colab notebook | Serves the two GGUF variants on `OLLAMA_BASE_URL` (`http://localhost:11434/v1`). |
| vLLM server | started by the Colab notebook | Serves the AWQ variant on `VLLM_BASE_URL` (`http://localhost:8000/v1`). |
| Commercial baseline | `src/baseline/commercial_api.py` | `generate_commercial()` sends the prompt to the OpenAI API with streaming and returns the same `(text, record)` format. |
| Metrics logger | `src/metrics/logger.py` | `RequestTimer` measures one request; `append_to_csv()` writes a record to a CSV file. |
| Cost calculator | `src/cost/cost_calculator.py` | Converts a record into a cost per query for self-hosted and commercial models. |

*Table 4.1 – Model keys in `MODELS`*

| Key (`model_name`) | Backend | Model id on the server | Format |
|---|---|---|---|
| `qwen2.5-7b-q8_0` | Ollama | `qwen2.5:7b-instruct-q8_0` | GGUF Q8_0 (reference) |
| `qwen2.5-7b-q4_k_m` | Ollama | `qwen2.5:7b-instruct-q4_K_M` | GGUF Q4_K_M |
| `qwen2.5-7b-awq` | vLLM | `Qwen/Qwen2.5-7B-Instruct-AWQ` | AWQ INT4 |
| `openai` | OpenAI API | value of `OPENAI_MODEL` | commercial baseline |

Adding a new variant only needs one new line in `MODELS`; the app and the benchmark do not change.

### 4.3 Request flow

A single request, for example a user question in the app, goes through these steps:

1. The user types a question and selects a model in the Gradio app.
2. `app.py` calls `generate(model_name, prompt)`.
3. `generate()` looks up `model_name` in `MODELS`. An unknown key raises a `ValueError` with the list of valid keys.
4. If the backend is `openai`, the request is passed to `generate_commercial()` in `src/baseline/commercial_api.py`, which follows the same steps against the OpenAI API.
5. Otherwise `generate()` reads the server address from `OLLAMA_BASE_URL` or `VLLM_BASE_URL` and creates an `openai` client for that address.
6. A `RequestTimer` is created and `start()` is called right before the request is sent.
7. The request is sent to `/v1/chat/completions` with `stream=True` and `stream_options={"include_usage": True}`.
8. For every streamed chunk that contains text, `mark_first_token()` (only the first call is recorded) and `count_chunk()` are called, and the text is collected.
9. The last chunk contains the `usage` field with the exact input and output token counts.
10. `finish(output_tokens, input_tokens)` returns the record, and `generate()` returns `(text, record)`.
11. The app shows the answer, passes the record to the cost calculator and displays TTFT, tokens/s, total time and cost per query. In the benchmark, the record is appended to `results/benchmark_results.csv` instead.

### 4.4 Serving engines and configuration

Both serving engines expose an **OpenAI-compatible API**. This is why one client library (`openai`) and one code path can talk to Ollama, vLLM and the commercial API; only the base URL and the model id change. It also means that an organization could later replace one engine with another without changing the application.

**Ollama (GGUF variants).** Ollama runs GGUF models on top of the llama.cpp runtime and is very easy to install and operate: one command starts the server (`ollama serve`) and one command downloads a model (`ollama pull`). We use it for the two GGUF variants, which are published in the Ollama library. Ollama loads a model into GPU memory on the first request, so the benchmark sends warm-up requests before it starts measuring.

**vLLM (AWQ variant).** vLLM is a high-throughput serving engine built around PagedAttention, which manages the KV cache in small blocks to use GPU memory efficiently. It supports AWQ-quantized models directly, so we use it for the AWQ INT4 variant published by the Qwen team on Hugging Face. vLLM version 0.34.0 was tested on the Colab T4. It is started with these options:

| Option | Value | Reason |
|---|---|---|
| `--quantization` | `awq` | Load the AWQ INT4 weights. |
| `--dtype` | `half` | The T4 does not support bfloat16, so float16 is used. |
| `--max-model-len` | `4096` | A shorter maximum context so that the KV cache fits into the remaining GPU memory. |
| `--gpu-memory-utilization` | `0.90` | Share of GPU memory that vLLM reserves at startup for weights and KV cache. |
| `--port` | `8000` | Matches `VLLM_BASE_URL`. |

vLLM is installed in its own Python virtual environment on Colab, because installing it next to Colab's packages can replace Colab's PyTorch version.

**One server at a time.** vLLM reserves most of the GPU memory at startup, so Ollama and vLLM cannot run on the T4 at the same time. The notebook runs them one after the other: start Ollama → benchmark the GGUF variants → stop Ollama and wait until the GPU memory is free → start vLLM → benchmark the AWQ variant. Because both phases run in the same Colab session on the same GPU, all self-hosted measurements share the same hardware.

### 4.5 Model selection

We chose **Qwen2.5-7B-Instruct** for these reasons:

- **Open weights** that an organization may run on its own hardware.
- **Instruction-tuned and multilingual**, which fits our test set of Turkish and English questions.
- **Size:** a 7B model is large enough to give useful answers, and in quantized form it fits on a single 16 GB T4.
- **Fair comparison:** all three formats we need (GGUF Q8_0, GGUF Q4_K_M and AWQ INT4) are published for exactly this model. So we compare quantization formats of the same base model instead of comparing different models.

**Q8_0 as reference.** The unquantized 16-bit model leaves too little GPU memory for the KV cache on a T4. Q8_0 is the variant with the highest precision that we can run, so it serves as the reference to which the 4-bit variants are compared.

### 4.6 Measurement design

All latency and throughput numbers come from `RequestTimer` and are measured on the client side, inside `generate()`:

- **TTFT (time to first token):** time from just before the request is sent until the first chunk with text arrives. It includes network time, waiting in the server queue and processing the prompt.
- **Total time:** time from sending the request until the last chunk has arrived.
- **Tokens per second:** `output_tokens / (total_s - ttft_s)`. This is the decode speed after the first token; the waiting time before the first token is excluded because it is already reported as TTFT.
- **Token counts:** taken from the `usage` field that the server sends in the last chunk (`token_count_method = "usage"`). If a server does not send it, the number of text chunks is used instead (`token_count_method = "chunks"`); this is marked in every record, so the two cases can be told apart.
- **Memory:** GPU memory in use (via NVIDIA NVML) and system RAM in use (via `psutil`) at the end of each request. The GPU value covers all processes on the GPU, which includes the model server.
- **Clock:** durations use `time.perf_counter()`, a monotonic high-resolution clock, so they are not affected by changes to the system clock.

Because the commercial baseline uses the same `RequestTimer` with the same streaming settings, its numbers are measured in the same way as the self-hosted ones. The difference is that the OpenAI numbers include the network round trip over the internet, while the self-hosted servers run on the same machine as the client.

### 4.7 Deployment and configuration

The whole system runs from one Colab notebook, `notebooks/colab_setup.ipynb`, with *Run all*: GPU check → mount Google Drive → clone the repo and install `requirements.txt` → set environment variables → start Ollama and download the GGUF models → benchmark → stop Ollama → start vLLM → benchmark → copy the results to Google Drive → launch the Gradio app with a public link.

Configuration is read only from environment variables, so the same code runs locally, on Colab and in Docker:

| Variable | Default | Used by |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | `src/serving/client.py` |
| `VLLM_BASE_URL` | `http://localhost:8000/v1` | `src/serving/client.py` |
| `OPENAI_API_KEY` | – (secret) | `src/baseline/commercial_api.py` |
| `OPENAI_MODEL` | – | `src/baseline/commercial_api.py` |

API keys are never stored in the code or the repository. On Colab the key comes from the Secrets panel; locally it comes from a git-ignored `.env` file. Model weights are not stored in the repository either; they are downloaded from the Ollama library and Hugging Face.

### 4.8 Data boundary

The architecture makes the privacy trade-off visible (Figure 1). For the three self-hosted variants, the prompt goes from the app to `generate()` and from there to a server on `localhost`; it never leaves the machine. Only when the user selects the `openai` model does the prompt leave the organization and travel over HTTPS to the OpenAI API. In a real deployment, an organization could simply remove the `openai` entry from `MODELS` to make sure that no request can leave its network.

### 4.9 Design decisions and trade-offs

| Decision | Benefit | Trade-off |
|---|---|---|
| One entry point, `generate()`, for the app and the benchmark | Identical request and measurement path, so app and benchmark numbers are comparable; new models need one line in `MODELS`. | All callers depend on one function, so its interface must stay stable. |
| OpenAI-compatible API for every backend | One client library and one code path for Ollama, vLLM and OpenAI; engines can be swapped. | Engine-specific features outside this API are not used. |
| Streaming (`stream=True`) for every request | TTFT can be measured, and the user sees the answer as it is generated. | Slightly more code than a single blocking call. |
| Two serving engines (Ollama and vLLM) | Each quantization format runs on the engine that supports it best (GGUF on Ollama, AWQ on vLLM). | Format and engine change together for AWQ, so part of the AWQ difference may come from the engine. |
| One server at a time on one T4 | Every variant gets the full GPU and the same hardware. | The app can only offer the variants of the server that is currently running. |
| Client-side measurement | The numbers reflect what a user experiences, including network and queueing. | Server-internal timings (for example pure prompt processing time) are not separated. |
| Configuration through environment variables | The same code runs on Colab, locally and in Docker without changes; secrets stay out of the code. | The variables must be set correctly on each platform. |
