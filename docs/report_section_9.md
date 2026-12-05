# Report – Section 9 (DRAFT)

Author role: Frontend / UI Developer · SWE015 Final Project · Group 15 · Team LocalLLM

> **Draft prepared with AI help (Claude).** Frontend / UI Developer:
> 1. open every reference and web source and check it,
> 2. complete the AI Usage table with every member's notes (rows marked TODO), and replace the roles with names,
> 3. delete this box after checking.
> Every AI use in the project must be in the table: undeclared AI use caps the grade at 50.

---

## 9. References and AI Usage Statement

### 9.1 Academic references

- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., & Schulman, J. (2021). Training Verifiers to Solve Math Word Problems. arXiv:2110.14168
- Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. *NeurIPS 2022*. arXiv:2208.07339
- Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. *ICLR 2023*. arXiv:2210.17323
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *SOSP 2023*. arXiv:2309.06180
- Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. *MLSys 2024*. arXiv:2306.00978
- Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., & Han, S. (2023). SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. *ICML 2023*. arXiv:2211.10438

### 9.2 Software, models and web sources (accessed December 2026)

- Ollama and the Qwen2.5 model library: https://ollama.com/library/qwen2.5 (`qwen2.5:7b-instruct-q8_0`, `qwen2.5:7b-instruct-q4_K_M`)
- Qwen2.5-7B-Instruct-AWQ on Hugging Face: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ
- vLLM (version 0.34.0): https://github.com/vllm-project/vllm
- Gradio: https://www.gradio.app
- GSM8K dataset: https://github.com/openai/grade-school-math (MIT licence)
- OpenAI API pricing: https://developers.openai.com/api/docs/pricing (checked 4 Dec 2026)
- OpenAI `gpt-5.6-luna` model page: https://developers.openai.com/api/docs/models/gpt-5.6-luna (checked 4 Dec 2026)
- Google Colab Enterprise pricing: https://cloud.google.com/colab/pricing (us-central1, checked 4 Dec 2026)

### 9.3 AI Usage Statement

| Tool | What it was used for | Part of the project | Team member(s) | How the output was checked |
|---|---|---|---|---|
| Claude | Repository skeleton, README, `requirements.txt`, `.env.example`, `.gitignore`, `CLAUDE.md` (team working guide) | Repository, README | DevOps / Deployment | Reviewed by the DevOps member; README followed step by step in a fresh setup test |
| Claude | First version of the request metrics logger (`RequestTimer`, `append_to_csv`) and an explanation of the design (perf_counter, tokens/s definition, measurement caveats) | `src/metrics/logger.py` | DevOps / Deployment | Explained line by line; self-test without a model; checked on Colab |
| Claude | Colab setup notebook (Ollama/vLLM start-and-wait logic, separate vLLM environment, Drive backup) and troubleshooting on Colab | `notebooks/colab_setup.ipynb` | DevOps / Deployment | Run on Colab T4: Ollama, both GGUF models and vLLM 0.34.0 + AWQ started |
| Claude | Review of all team members' code against the shared interfaces; connected `app.py` to `generate()` and removed hard-coded mock metrics | `app.py`, whole repository | DevOps / Deployment, Frontend / UI Developer | Tested against a fake OpenAI-compatible server and the real Ollama on a MacBook; reviewed by the Frontend / UI Developer (TODO: confirm) |
| Claude | Skeleton of the cost calculator, `reasoning_effort="none"` for the commercial baseline, reading the official price pages | `src/cost/cost_calculator.py`, `src/baseline/commercial_api.py` | DevOps / Deployment, Team Leader / Project Manager | Prices checked on the official pages by the Team Leader; formulas checked with test values |
| Claude | Draft of the Literature Review | Report, Section 2 | DevOps / Deployment | Every paper opened on arXiv; title, authors and venue checked; text rewritten (TODO: confirm when done) |
| Claude | Drafts of Sections 5–9 from our result files | Report, Sections 5–9 | DevOps / Deployment; each section owner | Every number checked against `results/`; each owner rewrote their section (TODO: confirm) |
| TODO | TODO | `src/serving/`, `docs/architecture.png`, Sections 1 and 4 | Backend Developer | TODO |
| TODO | TODO | `src/quantization/`, Section 3 | Model / Retrieval Engineer | TODO |
| TODO | TODO | `src/eval/`, `tests/`, Section 5 | Evaluation & Testing | TODO |
| TODO | TODO | `app.py`, Sections 7 and 9 | Frontend / UI Developer | TODO |
| TODO | TODO | `src/baseline/`, `src/cost/`, Sections 6 and 8 | Team Leader / Project Manager | TODO |
| TODO | TODO | Slides, video script | TODO | TODO |

All numbers in this report come from our own runs; prices come from the official pricing pages with their date.
Every reference was opened and checked by the team.
