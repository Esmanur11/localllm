"""
Model serving client.

generate(model_name, prompt) is the single entry point to every model.
app.py and src/eval/run_benchmark.py call only this function, so every
request is measured the same way.

Self-hosted models run behind OpenAI-compatible servers:
  - Ollama (GGUF Q8_0, Q4_K_M)  -> OLLAMA_BASE_URL
  - vLLM   (AWQ INT4)           -> VLLM_BASE_URL
The commercial model is sent to src/baseline/commercial_api.py.

Usage:
    from src.serving import generate
    text, record = generate("qwen2.5-7b-q4_k_m", "What is quantization?")

Quick manual test against a running server (from the repo root):
    python -c "from src.serving import generate; print(generate('qwen2.5-7b-q4_k_m', 'Hello'))"
"""

import os

from openai import OpenAI

from src.baseline.commercial_api import generate_commercial
from src.metrics.logger import RequestTimer

# Model key -> (backend, model id on that server).
# The keys are shared with app.py and run_benchmark.py (CLAUDE.md, section 4.1).
MODELS = {
    "qwen2.5-7b-q8_0": ("ollama", "qwen2.5:7b-instruct-q8_0"),
    "qwen2.5-7b-q4_k_m": ("ollama", "qwen2.5:7b-instruct-q4_K_M"),
    "qwen2.5-7b-awq": ("vllm", "Qwen/Qwen2.5-7B-Instruct-AWQ"),
    "openai": ("openai", None),  # model name comes from OPENAI_MODEL
}


def get_base_url(backend):
    """Return the server URL for a self-hosted backend (read from env variables)."""
    if backend == "ollama":
        return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    if backend == "vllm":
        return os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    raise ValueError(f"No base URL for backend: {backend}")


def generate(model_name, prompt, prompt_id=None):
    """Send one prompt to a model and return (text, record).

    Args:
        model_name (str): One of the keys in MODELS.
        prompt (str): User prompt.
        prompt_id (str, optional): ID of the test prompt (used by the benchmark).

    Returns:
        tuple: Generated text and the metrics record from RequestTimer.finish().
    """
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}. Choose one of: {list(MODELS)}")

    backend, model_id = MODELS[model_name]

    # The commercial baseline has its own client and measures itself.
    if backend == "openai":
        return generate_commercial(prompt, prompt_id=prompt_id)

    # Ollama and vLLM do not check the API key, but the openai client needs one.
    client = OpenAI(base_url=get_base_url(backend), api_key="not-needed")

    timer = RequestTimer(model_name=model_name, backend=backend, prompt_id=prompt_id)
    timer.start()

    # stream=True lets us measure the time to first token (TTFT).
    # include_usage asks the server to send token counts in the last chunk.
    stream = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        stream_options={"include_usage": True},
    )

    response_parts = []
    usage = None

    for chunk in stream:
        # The usage chunk has no choices, so check it first.
        if chunk.usage is not None:
            usage = chunk.usage
        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content
        if content:
            timer.mark_first_token()
            timer.count_chunk()
            response_parts.append(content)

    # If the server sends no usage, the logger falls back to counting chunks.
    input_tokens = usage.prompt_tokens if usage is not None else None
    output_tokens = usage.completion_tokens if usage is not None else None

    record = timer.finish(output_tokens=output_tokens, input_tokens=input_tokens)
    return "".join(response_parts), record
