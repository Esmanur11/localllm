# Report – Section 8

Author role: Team Leader / Project Manager · SWE015 Final Project · Group 15 · Team LocalLLM

---

## 8. Team and Roles

| Name | Student ID | Role | Technical component | Report section | Video / presentation |
|---|---|---|---|---|---|
| Melisa Berra Yıkıcı | 220901565 | Team Leader / Project Manager | Commercial API baseline integration (e.g. OpenAI GPT / Anthropic Claude) and cost-per-query calculation for self-hosted vs. commercial API; team coordination and submission management | 6. Gain and Value; 8. Team and Roles | Gain/value and conclusion (1:40–2:00 in video); team roles slide |
| Elif Esma Doğruer | 220901587 | Backend Developer | System architecture design and self-hosted model serving with vLLM/Ollama (OpenAI-compatible API server, model selection and configuration) | 1. Problem and Scope; 4. Technical Architecture (architecture diagram) | Problem intro and technical architecture (0:00–0:15 and 0:30–0:50 in video) |
| Berke Biçer | 220911774 | DevOps / Deployment | Deployment setup (Docker, GPU/server environment), latency and throughput logging (TTFT, tokens/s), GitHub repository with README, requirements.txt and single run command | 2. Literature Review (at least 5 verified academic sources) | Literature review (0:15–0:30 in video, literature part) |
| Elif Aslı Çardakçı | 2309111004 | Model / Retrieval Engineer | Preparing and running quantized model variants (GGUF, AWQ, INT8/INT4) and comparing them in the serving setup | 3. Alternative Methods (comparison table, model choice justification) | Alternative methods comparison (0:15–0:30 in video, alternatives part) |
| Esmanur Tekin | 220911789 | Evaluation & Testing | Test set construction and benchmark scripts measuring quality, latency and throughput for each quantization format and the commercial API (src/eval/) | 5. Implementation and Results (test set, metrics, results table) | Results presentation (measured metrics and results table) |
| Ayşe Zeynep Sertbaş | 220901588 | Frontend / UI Developer | Gradio web app: chat interface connected to the self-hosted model (vLLM/Ollama API), live latency/throughput and cost metrics panel, side-by-side comparison of quantized models and the commercial API (app.py) | 7. Limitations and Future Work; 9. References & AI Usage Statement | Live demo / UI part (0:50–1:40 in video); AI usage slide |

**Files in the repository per role**

| Role | Main files |
|---|---|
| Team Leader / Project Manager | `src/baseline/commercial_api.py`, `src/cost/cost_calculator.py` |
| Backend Developer | `src/serving/client.py`, `docs/architecture.png`, `docs/make_architecture.py` |
| DevOps / Deployment | `README.md`, `requirements.txt`, `.env.example`, `.gitignore`, `Dockerfile`, `src/metrics/logger.py`, `notebooks/colab_setup.ipynb` |
| Model / Retrieval Engineer | `src/quantization/` (`README.md`, `variants.py`, `measure_variants.py`) |
| Evaluation & Testing | `src/eval/` (`test_set.jsonl`, `run_benchmark.py`, `scoring.py`, `summarize.py`), `tests/`, `results/` |
| Frontend / UI Developer | `app.py` |
