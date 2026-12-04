"""
Quantization variants of Qwen2.5-7B-Instruct.

Notes per variant (source, format, backend, disk size). The model keys and the
backend / model id come from MODELS in src/serving/client.py, so they are never
copied here (CLAUDE.md, section 4).

Measured values are filled in only from our own runs. A value of None means
"not measured yet": run src/quantization/measure_variants.py on Colab.

Usage:
    from src.quantization.variants import get_variant
    info = get_variant("qwen2.5-7b-q4_k_m")
"""

from src.serving.client import MODELS

VARIANTS = {
    "qwen2.5-7b-q8_0": {
        "role": "reference",
        "format": "GGUF Q8_0 (8-bit)",
        "source_url": "https://ollama.com/library/qwen2.5",
        "download": "ollama pull qwen2.5:7b-instruct-q8_0",
        # Measured on Colab with `ollama list`
        "disk_size_gb": 8.1,
        "disk_size_source": "ollama list (Colab)",
    },
    "qwen2.5-7b-q4_k_m": {
        "role": "quantized",
        "format": "GGUF Q4_K_M (4-bit k-quant)",
        "source_url": "https://ollama.com/library/qwen2.5",
        "download": "ollama pull qwen2.5:7b-instruct-q4_K_M",
        # Measured on Colab with `ollama list`
        "disk_size_gb": 4.7,
        "disk_size_source": "ollama list (Colab)",
    },
    "qwen2.5-7b-awq": {
        "role": "quantized",
        "format": "AWQ INT4 (4-bit weights)",
        "source_url": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ",
        "download": "downloaded by `vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ`",
        # Not measured yet: run measure_variants.py on Colab
        "disk_size_gb": None,
        "disk_size_source": None,
    },
}

# Every self-hosted model in MODELS must have notes here, and the other way round.
assert set(VARIANTS) == {key for key, (backend, _) in MODELS.items() if backend != "openai"}


def get_variant(model_name):
    """Return the notes of one variant together with its backend and model id."""
    backend, model_id = MODELS[model_name]
    return {"model_name": model_name, "backend": backend, "model_id": model_id,
            **VARIANTS[model_name]}
