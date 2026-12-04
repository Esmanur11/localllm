"""
Measures disk size and GPU memory of each self-hosted variant on Colab.

The server of the variant must already be running. Run from the repo root:
    python -m src.quantization.measure_variants qwen2.5-7b-q8_0 qwen2.5-7b-q4_k_m   # Ollama running
    python -m src.quantization.measure_variants qwen2.5-7b-awq                      # vLLM running

One row per variant is appended to results/variant_measurements.csv.

What is measured:
  - disk_size_gb      Ollama: model size from the Ollama API (same as `ollama list`).
                      vLLM:   size of the downloaded files in the Hugging Face cache.
  - model_vram_mb     Ollama only: GPU memory used by the loaded model (`ollama ps`).
  - gpu_mem_used_mb   GPU memory in use on the whole GPU after one request.
                      For vLLM this is mostly the memory it reserves at startup
                      (--gpu-memory-utilization), not what the model needs.
  - ram_used_mb       System RAM in use after one request.
GB = 10**9 bytes, the same unit as `ollama list`.
"""

import os
import sys

import requests

from src.metrics.logger import append_to_csv, get_gpu_mem_used_mb
from src.serving.client import MODELS, generate, get_base_url

OUTPUT = "results/variant_measurements.csv"


def ollama_api_url():
    """Ollama's own API is at the server root, not under /v1."""
    return get_base_url("ollama").removesuffix("/v1").rstrip("/")


def ollama_unload_all():
    """Unload every model from the GPU, so each variant is measured alone."""
    loaded = requests.get(f"{ollama_api_url()}/api/ps", timeout=30).json().get("models", [])
    for model in loaded:
        requests.post(f"{ollama_api_url()}/api/generate",
                      json={"model": model["name"], "keep_alive": 0}, timeout=120)


def ollama_model_info(model_id, endpoint):
    """Return the entry for model_id from /api/tags (disk) or /api/ps (loaded)."""
    models = requests.get(f"{ollama_api_url()}/api/{endpoint}", timeout=30).json().get("models", [])
    for model in models:
        if model["name"] == model_id:
            return model
    return None


def hf_cache_size_gb(model_id):
    """Size of a model's files in the Hugging Face cache, or None if not found."""
    cache = os.getenv("HF_HUB_CACHE") or os.path.join(
        os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    # The cache stores the real files in blobs/; snapshots/ only has links to them.
    blobs = os.path.join(cache, "models--" + model_id.replace("/", "--"), "blobs")
    if not os.path.isdir(blobs):
        return None
    total = sum(os.path.getsize(os.path.join(blobs, f)) for f in os.listdir(blobs))
    return round(total / 1e9, 2)


def measure(model_name):
    backend, model_id = MODELS[model_name]
    disk_size_gb = None
    model_vram_mb = None

    if backend == "ollama":
        ollama_unload_all()
        info = ollama_model_info(model_id, "tags")
        if info is not None:
            disk_size_gb = round(info["size"] / 1e9, 2)
    elif backend == "vllm":
        disk_size_gb = hf_cache_size_gb(model_id)
    else:
        raise ValueError(f"{model_name} is not a self-hosted variant.")

    # One short request loads the model (Ollama loads on the first request).
    _, record = generate(model_name, "Say hello in one sentence.", prompt_id="measure")

    if backend == "ollama":
        loaded = ollama_model_info(model_id, "ps")
        if loaded is not None:
            model_vram_mb = round(loaded["size_vram"] / (1024 * 1024), 1)

    return {
        "timestamp": record["timestamp"],
        "model_name": model_name,
        "backend": backend,
        "model_id": model_id,
        "disk_size_gb": disk_size_gb,
        "model_vram_mb": model_vram_mb,
        "gpu_mem_used_mb": get_gpu_mem_used_mb(),
        "ram_used_mb": record["ram_used_mb"],
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Give one or more model keys, e.g. qwen2.5-7b-q4_k_m")
    for name in sys.argv[1:]:
        row = measure(name)
        append_to_csv(row, OUTPUT)
        print(row)
    print(f"Appended to {OUTPUT}")
