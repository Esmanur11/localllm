# Report – Section 3

Author role: Model / Retrieval Engineer · SWE015 Final Project · Group 15 · Team LocalLLM

---

## 3. Alternative Methods

### 3.1 Approaches compared

An organization that wants to answer questions with Qwen2.5-7B-Instruct-level quality has four realistic options:

1. **Commercial API:** send every prompt to a hosted model (here an OpenAI GPT model) and pay per token.
2. **Self-hosted FP16:** run the original, unquantized 16-bit model on its own GPU.
3. **Self-hosted GGUF Q4_K_M:** run a 4-bit GGUF version of the model with Ollama.
4. **Self-hosted AWQ INT4:** run a 4-bit AWQ version of the model with vLLM.

In addition, we run **GGUF Q8_0** as the reference variant: it is the highest-precision version that fits on our GPU, and we use it to see how much the 4-bit variants change quality and speed.

Table 3.1 compares the four approaches on five criteria. Cells marked **(measured)** contain our own measurements on one NVIDIA T4 (16 GB) on Google Colab. Quality and latency are measured for every implemented approach with the same test set and the same `generate()` function; the numbers are reported in Section 5. Cost per query is calculated in Section 6.

*Table 3.1 – Comparison of alternative approaches*

| Criterion | Commercial API | Self-hosted FP16 | Self-hosted GGUF Q4_K_M (Ollama) | Self-hosted AWQ INT4 (vLLM) |
|---|---|---|---|---|
| **Quality** | Strongest large hosted models are available; measured on our test set as the upper baseline (Section 5). | No quantization loss; it is the original model. Not measured: it does not fit on our GPU (see 3.2). | 4 bits per weight can reduce quality. Measured against the Q8_0 reference and the API (Section 5). | 4 bits per weight with activation-aware protection of important weights. Measured against the Q8_0 reference and the API (Section 5). |
| **Latency** | Depends on the provider and the internet connection; includes the network round trip. Measured: TTFT, tokens/s, total time (Section 5). | Would need a larger GPU; on a T4 it cannot run. | Runs fully on the local GPU, no network round trip. Measured: TTFT, tokens/s, total time (Section 5). | Runs fully on the local GPU with an engine built for throughput. Measured: TTFT, tokens/s, total time (Section 5). |
| **Memory / size** | Nothing to store locally. | Weights take almost twice the size of the Q8_0 file (8.1 GB, measured), close to the T4's full 16 GB with no room for the KV cache. | **4.7 GB on disk (measured, `ollama list`)**, 42 % smaller than Q8_0 (8.1 GB, measured). GPU memory: measured (`results/variant_measurements.csv`). | Disk and GPU memory measured (`results/variant_measurements.csv`). vLLM reserves 90 % of GPU memory at startup. |
| **Cost** | Pay per input and output token; grows linearly with the number of queries. Calculated in Section 6. | Needs a more expensive GPU with more memory. | Fixed hourly GPU cost ÷ queries per hour; runs on a low-cost 16 GB GPU. Calculated in Section 6 from our measured throughput. | Fixed hourly GPU cost ÷ queries per hour; runs on a low-cost 16 GB GPU. Calculated in Section 6 from our measured throughput. |
| **Privacy** | Prompts and answers leave the organization and are processed by a third party. | Data stays inside the organization. | Data stays inside the organization. | Data stays inside the organization. |
| **Effort** | Lowest: create an account, set an API key, call the API. | High: needs a GPU with more memory than a T4 and its own serving setup. | Low: one install script, `ollama serve`, `ollama pull <tag>`. | Medium: separate Python environment, several server options (`--quantization`, `--dtype`, `--max-model-len`, `--gpu-memory-utilization`) and a long first start that downloads the model. |

### 3.2 Discussion of the approaches

**Commercial API.** This is the easiest approach and gives access to models that are much larger than anything we can host on one GPU. Its two disadvantages are exactly the reasons for our project: every prompt leaves the organization, and the cost grows with every token. It is therefore our **baseline**: it shows how far the self-hosted variants are from a strong hosted model, and at which query volume self-hosting becomes cheaper.

**Self-hosted FP16.** Running the original model avoids any quantization loss and is the theoretical quality upper bound for self-hosting this model. We measured the Q8_0 file at 8.1 GB. FP16 uses almost twice as many bits per weight, so its weights alone would come close to the T4's full 16 GB, and the server also needs memory for the KV cache and the runtime. FP16 is therefore not practical on our hardware, and we did not implement it. It stays in the table because it is the option an organization with a bigger GPU would consider, and it explains why quantization is needed on affordable hardware.

**Self-hosted GGUF Q4_K_M (Ollama).** GGUF is the model format of the llama.cpp runtime used by Ollama. Q4_K_M stores most weights with about 4 bits and keeps some sensitive tensors at a higher precision. Our measurement shows that it takes 4.7 GB on disk compared with 8.1 GB for Q8_0. It is the simplest self-hosted option to operate: one command downloads it and one command serves it. Because Q8_0 runs on the same server, the comparison Q8_0 vs. Q4_K_M isolates the effect of quantization.

**Self-hosted AWQ INT4 (vLLM).** AWQ (Activation-aware Weight Quantization) also stores weights with 4 bits but uses activation statistics to protect the weights that matter most. It is a GPU format served by vLLM, which uses PagedAttention to manage the KV cache efficiently. It needs more setup than Ollama, but it represents the "production-style" option with an engine built for throughput. Because it runs on a different engine, its difference to the GGUF variants comes from both the format and the engine.

### 3.3 Model choice justification

We use **Qwen2.5-7B-Instruct** for every self-hosted approach:

- **Open weights** that an organization may run on its own hardware.
- **Instruction-tuned and multilingual**, which fits our Turkish and English test set.
- **Size:** a 7B model is large enough for useful answers and fits on one 16 GB T4 when quantized; FP16 does not (Section 3.2).
- **Same base model in every format:** GGUF Q8_0 and Q4_K_M are published in the Ollama library and AWQ INT4 is published by the Qwen team on Hugging Face. We use these published weights and do not quantize the model ourselves. Because all variants come from the same base model, the comparison measures the effect of the quantization format and serving engine, not of a different model.

### 3.4 Chosen approaches

We implement and measure **three self-hosted variants (GGUF Q8_0 as reference, GGUF Q4_K_M, AWQ INT4) and the commercial API**. We do not implement FP16 because it does not fit on our GPU.

This selection covers the questions from Section 1:

- **Q8_0 vs. Q4_K_M** on the same server shows the quality and speed effect of going from 8 to 4 bits.
- **Q4_K_M vs. AWQ INT4** compares two 4-bit approaches with different quantization methods and serving engines.
- **Self-hosted vs. commercial API** shows the quality gap, the latency difference and the cost per query, with the privacy difference shown in the table above.

The recommended approach for an organization follows from the measured results in Sections 5 and 6: among the self-hosted variants whose quality on our test set is acceptable compared with Q8_0 and the API, the one with the lowest latency and lowest cost per query is preferred. If the organization is not allowed to send data outside, the commercial API is excluded regardless of its quality.
