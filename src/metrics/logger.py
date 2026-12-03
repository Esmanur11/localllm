"""
Request metrics logger.

Measures every model request (self-hosted or commercial) and returns one
"record" (a dict) per request. The same logger is used by:
  - src/serving/      generate(model_name, prompt)  -> measures each call
  - src/eval/         run_benchmark.py              -> writes CSV rows
  - app.py            Gradio app                    -> shows metrics live

Usage:
    timer = RequestTimer(model_name="qwen2.5-7b-q4_k_m", backend="ollama", prompt_id=1)
    timer.start()
    for chunk in stream:
        timer.mark_first_token()     # only the first call is recorded
        timer.count_chunk()          # fallback token count
    record = timer.finish(output_tokens=..., input_tokens=...)
    append_to_csv(record, "results/benchmark_results.csv")
"""

import csv
import os
import time
from datetime import datetime, timezone

# psutil and pynvml are optional at runtime: if one is missing, the related
# metric is stored as None instead of crashing.
try:
    import psutil
except ImportError:
    psutil = None

try:
    import pynvml  # installed with: pip install nvidia-ml-py
except ImportError:
    pynvml = None


def get_gpu_mem_used_mb():
    """Return GPU memory in use on GPU 0 (MB), or None if there is no NVIDIA GPU.

    This is the memory used by ALL processes on the GPU (e.g. the Ollama or
    vLLM server), not only this Python process.
    """
    if pynvml is None:
        return None
    try:
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return round(info.used / (1024 * 1024), 1)
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError:
        # No driver / no GPU (e.g. a laptop without NVIDIA)
        return None


def get_ram_used_mb():
    """Return system-wide RAM in use (MB), or None if psutil is not installed."""
    if psutil is None:
        return None
    return round(psutil.virtual_memory().used / (1024 * 1024), 1)


class RequestTimer:
    """Measures one model request: start() -> mark_first_token() -> finish().

    Why time.perf_counter() and not time.time()?
      - perf_counter() is a monotonic clock: it never jumps backwards or
        forwards if the system clock is changed (e.g. by NTP sync).
      - It has the highest available resolution, which matters for short
        intervals such as TTFT.
      - time.time() is wall-clock time. It is only used for the human-readable
        timestamp, never for measuring durations.
    """

    def __init__(self, model_name, backend, prompt_id=None):
        self.model_name = model_name
        self.backend = backend          # "ollama" / "vllm" / "openai"
        self.prompt_id = prompt_id
        self.timestamp = None
        self.chunk_count = 0
        self._start = None
        self._first_token = None

    def start(self):
        """Call right BEFORE sending the request."""
        self.timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._start = time.perf_counter()

    def mark_first_token(self):
        """Call when a chunk with text arrives. Only the first call counts."""
        if self._first_token is None:
            self._first_token = time.perf_counter()

    def count_chunk(self):
        """Count one streamed text chunk (fallback if the API sends no usage)."""
        self.chunk_count += 1

    def finish(self, output_tokens=None, input_tokens=None):
        """Call after the last chunk. Returns one record (dict)."""
        if self._start is None:
            raise RuntimeError("Call start() before finish().")
        end = time.perf_counter()

        total_s = end - self._start
        ttft_s = None if self._first_token is None else self._first_token - self._start

        # Token counts: prefer the API's usage field; otherwise count chunks.
        # One chunk is usually about one token, but not always (see report notes).
        if output_tokens is not None:
            token_count_method = "usage"
        else:
            output_tokens = self.chunk_count
            token_count_method = "chunks"

        # tokens_per_s = output_tokens / (total_s - ttft_s)
        # This is the DECODE speed: how fast tokens are generated after the
        # first token arrived. The waiting time before the first token
        # (queueing + prompt processing) is excluded, because it is already
        # reported separately as ttft_s.
        tokens_per_s = None
        if ttft_s is not None and output_tokens:
            decode_s = total_s - ttft_s
            if decode_s > 0:
                tokens_per_s = output_tokens / decode_s

        return {
            "timestamp": self.timestamp,
            "model_name": self.model_name,
            "backend": self.backend,
            "prompt_id": self.prompt_id,
            "ttft_s": _round(ttft_s),
            "total_s": _round(total_s),
            "tokens_per_s": _round(tokens_per_s, 2),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "token_count_method": token_count_method,
            "gpu_mem_used_mb": get_gpu_mem_used_mb(),
            "ram_used_mb": get_ram_used_mb(),
        }


def _round(value, digits=4):
    return None if value is None else round(value, digits)


def append_to_csv(record, path):
    """Append one record to a CSV file. Creates the file and header if needed.

    The header is taken from the record's keys, so the benchmark may add its
    own columns (e.g. a quality score). All records in one file must have the
    same keys in the same order.
    """
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(record.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(record)


if __name__ == "__main__":
    # Self-test without a model: simulate a streamed response with time.sleep.
    # Run with: python -m src.metrics.logger
    # The timings below come from sleep(), NOT from a real model.
    fake_chunks = ["Hello", ",", " this", " is", " a", " test", "."]

    timer = RequestTimer(model_name="fake-model", backend="ollama", prompt_id="demo-1")
    timer.start()
    time.sleep(0.3)                      # pretend: waiting for the first token
    for text in fake_chunks:
        timer.mark_first_token()
        timer.count_chunk()
        time.sleep(0.05)                 # pretend: time between tokens

    # No usage given -> falls back to counting chunks
    record = timer.finish()
    for key, value in record.items():
        print(f"{key:20} {value}")

    append_to_csv(record, "results/_logger_demo.csv")
    print("\nAppended one row to results/_logger_demo.csv")
