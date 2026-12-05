| Model | Backend | Accuracy (%) | TR (%) | EN (%) | Hard (%) | Format (%) | TTFT median (s) | TTFT p95 (s) | Latency median (s) | Latency p95 (s) | Tokens/s (median) | GPU mem max (MB) | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-7b-q8_0 | ollama | 82.9 | 64.0 | 93.3 | 80.0 | 83.3 | 0.08 | 0.11 | 0.84 | 5.34 | 30.4 | 8110 | 0 |
| qwen2.5-7b-q4_k_m | ollama | 78.6 | 56.0 | 91.1 | 80.0 | 66.7 | 0.07 | 0.11 | 0.74 | 4.58 | 34.0 | 12776 | 0 |
| openai | openai | 97.1 | 100.0 | 95.6 | 100.0 | 100.0 | 0.76 | 1.32 | 1.01 | 1.58 | 131.9 | 12776 | 0 |
| qwen2.5-7b-awq | vllm | 82.9 | 64.0 | 93.3 | 80.0 | 100.0 | 0.08 | 0.10 | 0.56 | 3.69 | 45.1 | 12976 | 0 |

Accuracy and latency exclude the 4 long-generation prompts (used only for tokens/s). GPU memory is the whole GPU as seen by nvidia-ml-py (empty for the commercial API's own servers).
