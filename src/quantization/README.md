# Quantization variants

Notes on the three self-hosted variants of **Qwen2.5-7B-Instruct**. The same information is available in code in `variants.py` (`get_variant(model_name)`). Model keys, backends and model ids come from `MODELS` in `src/serving/client.py`.

All numbers below come from our own runs on Google Colab (one NVIDIA T4, 16 GB). GB = 10⁹ bytes, the same unit as `ollama list`.

## Overview

| Model key | Format | Backend | Source | Tag / repo | Disk size | GPU memory |
|---|---|---|---|---|---|---|
| `qwen2.5-7b-q8_0` (reference) | GGUF Q8_0 | Ollama | [ollama.com/library/qwen2.5](https://ollama.com/library/qwen2.5) | `qwen2.5:7b-instruct-q8_0` | 8.1 GB (`ollama list`) | from `results/variant_measurements.csv` |
| `qwen2.5-7b-q4_k_m` | GGUF Q4_K_M | Ollama | [ollama.com/library/qwen2.5](https://ollama.com/library/qwen2.5) | `qwen2.5:7b-instruct-q4_K_M` | 4.7 GB (`ollama list`) | from `results/variant_measurements.csv` |
| `qwen2.5-7b-awq` | AWQ INT4 | vLLM | [huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) | `Qwen/Qwen2.5-7B-Instruct-AWQ` | from `results/variant_measurements.csv` | from `results/variant_measurements.csv` |

The Q4_K_M file is 3.4 GB (about 42 %) smaller than the Q8_0 file on disk.

## How to measure disk size and memory

Run on Colab from the repo root while the matching server is running. Each command appends one row per variant to `results/variant_measurements.csv`:

```bash
# after step 6 of the notebook (Ollama running, both GGUF models pulled)
python -m src.quantization.measure_variants qwen2.5-7b-q8_0 qwen2.5-7b-q4_k_m

# after step 9 of the notebook (vLLM running)
python -m src.quantization.measure_variants qwen2.5-7b-awq
```

| Column | Meaning |
|---|---|
| `disk_size_gb` | Ollama: model size from the Ollama API (same as `ollama list`). vLLM: size of the downloaded files in the Hugging Face cache. |
| `model_vram_mb` | Ollama only: GPU memory used by the loaded model (same as `ollama ps`). Other Ollama models are unloaded first, so each variant is measured alone. |
| `gpu_mem_used_mb` | GPU memory in use on the whole GPU after one request. |
| `ram_used_mb` | System RAM in use after one request. |

**vLLM memory:** vLLM reserves a fixed share of GPU memory at startup (`--gpu-memory-utilization 0.90`) for the weights and the KV cache. Its `gpu_mem_used_mb` therefore shows this reservation, not the smallest amount the model needs. Compare it with the Ollama numbers with this in mind.

The benchmark records (`results/benchmark_results.csv`) also contain `gpu_mem_used_mb` and `ram_used_mb` for every request.

## Variant notes

### GGUF Q8_0 – reference

- **What it is:** GGUF is the model file format of the llama.cpp runtime, which Ollama uses internally. Q8_0 stores the weights with 8 bits each, in blocks with one scale per block.
- **Why reference:** the unquantized 16-bit model uses almost twice as many bits per weight as Q8_0, so its weights alone would take almost twice the 8.1 GB we measured for Q8_0. That is close to the T4's full 16 GB and leaves no room for the KV cache. Q8_0 is the highest precision we can run, so the 4-bit variants are compared with it.
- **How it is loaded:** `ollama pull qwen2.5:7b-instruct-q8_0` downloads it once; Ollama loads it into GPU memory on the first request and keeps it loaded for a while.

### GGUF Q4_K_M

- **What it is:** a 4-bit "k-quant" GGUF format. The weights are stored with about 4 bits in blocks with scales; the "M" (medium) mix keeps some more sensitive tensors at a higher precision.
- **Why:** the most common 4-bit GGUF choice. It shows how much quality and speed change when we go from 8 to about 4 bits within the same format and the same server.
- **How it is loaded:** `ollama pull qwen2.5:7b-instruct-q4_K_M`, served by the same Ollama server as Q8_0.

### AWQ INT4

- **What it is:** Activation-aware Weight Quantization. The weights are stored as 4-bit integers; while quantizing, activation statistics are used to protect the weights that matter most for the output. The quantized model is published by the Qwen team on Hugging Face.
- **Why:** a 4-bit GPU format with a different method than GGUF Q4_K_M, served by vLLM, a serving engine built for high throughput.
- **How it is loaded:** `vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --quantization awq --dtype half --max-model-len 4096 --gpu-memory-utilization 0.90` (see `notebooks/colab_setup.ipynb`, step 9). The first start downloads the model from Hugging Face. `--dtype half` is needed because the T4 has no bfloat16.

## Comparison caveat

Q8_0 and Q4_K_M run on the same server (Ollama), so their difference comes only from the quantization. AWQ runs on vLLM, so its difference to the GGUF variants comes from both the format and the serving engine.
