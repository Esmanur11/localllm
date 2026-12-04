"""
Draws docs/architecture.png.

The boxes and labels use the real file, function and variable names from the
code, so the diagram stays in sync with it. If the code changes, update this
file and run it again from the repo root:
    python docs/make_architecture.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Colors per component type
UI = "#dbeafe"
SERVING = "#dcfce7"
METRICS = "#fef9c3"
SERVER = "#ffedd5"
EXTERNAL = "#fee2e2"
DATA = "#f3f4f6"


def box(ax, x, y, w, h, title, body="", color=DATA, style="round,pad=0.4"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style,
                                facecolor=color, edgecolor="#374151", linewidth=1.2))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top",
            fontsize=10.5, fontweight="bold", family="monospace")
    if body:
        ax.text(x + w / 2, y + h - 4.2, body, ha="center", va="top",
                fontsize=8.5, linespacing=1.45)


def zone(ax, x, y, w, h, label, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6",
                                facecolor="none", edgecolor=color,
                                linewidth=1.6, linestyle="--"))
    ax.text(x + 0.8, y + h - 0.4, label, ha="left", va="top",
            fontsize=9, fontweight="bold", color=color)


def arrow(ax, start, end, label="", label_pos=None, both=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="<|-|>" if both else "-|>",
                                 mutation_scale=13, linewidth=1.2, color="#374151",
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        if label_pos is None:
            label_pos = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        ax.text(*label_pos, label, ha="center", va="center", fontsize=7.8,
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))


fig, ax = plt.subplots(figsize=(16, 9.6))
ax.set_xlim(0, 100)
ax.set_ylim(-2, 62)
ax.axis("off")

ax.text(50, 61, "LocalLLM – System Architecture", ha="center", va="center",
        fontsize=15, fontweight="bold")

# --- Clients -----------------------------------------------------------------
box(ax, 2, 47, 16, 7, "User", "browser", UI)
box(ax, 2, 29, 16, 12, "app.py", "Gradio UI\nmodel selector, side-by-side,\nmetrics panel", UI)
box(ax, 2, 12, 16, 10, "run_benchmark.py", "src/eval/\ntest_set.jsonl", UI)
box(ax, 2, -0.5, 16, 7, "results/", "benchmark_results.csv", DATA)

# --- Serving layer -----------------------------------------------------------
box(ax, 26, 22, 26, 24, "generate()",
    "src/serving/client.py\n"
    "generate(model_name, prompt, prompt_id)\n"
    "-> (text, record)\n\n"
    "MODELS  (key -> backend, model id)\n"
    "qwen2.5-7b-q8_0    -> ollama\n"
    "qwen2.5-7b-q4_k_m  -> ollama\n"
    "qwen2.5-7b-awq     -> vllm\n"
    "openai             -> openai",
    SERVING)
box(ax, 26, 7, 26, 9, "RequestTimer",
    "src/metrics/logger.py\nTTFT, tokens/s, total time, tokens, GPU/RAM", METRICS)
box(ax, 26, 49, 26, 7, "cost_calculator.py",
    "src/cost/  ·  cost per query", METRICS)

# --- Self-hosted zone (Colab T4) ---------------------------------------------
zone(ax, 57, 24, 41, 34, "Self-hosted · Google Colab T4 (16 GB) · data stays inside",
     "#15803d")
box(ax, 60, 41, 35, 12, "Ollama server",
    "OLLAMA_BASE_URL  (localhost:11434/v1)\n"
    "qwen2.5:7b-instruct-q8_0   (GGUF Q8_0)\n"
    "qwen2.5:7b-instruct-q4_K_M (GGUF Q4_K_M)", SERVER)
box(ax, 60, 27, 35, 10.5, "vLLM server",
    "VLLM_BASE_URL  (localhost:8000/v1)\n"
    "Qwen/Qwen2.5-7B-Instruct-AWQ  (AWQ INT4)", SERVER)
ax.text(77.5, 39.2, "run one after the other (do not fit in 16 GB together)",
        ha="center", va="center", fontsize=7.8, style="italic", color="#15803d")

# --- External zone (commercial API) ------------------------------------------
zone(ax, 57, 3, 41, 17, "External · commercial API · data leaves the organization",
     "#b91c1c")
box(ax, 59, 5, 17, 10, "commercial_api.py",
    "src/baseline/\ngenerate_commercial()", EXTERNAL)
box(ax, 80, 5, 16, 10, "OpenAI API", "OPENAI_MODEL\nOPENAI_API_KEY", EXTERNAL)

# --- Arrows ------------------------------------------------------------------
arrow(ax, (10, 46.6), (10, 41.6), both=True)
arrow(ax, (18.6, 37), (25.4, 37), "", both=False)
ax.text(22, 39.5, "model_name,\nprompt", ha="center", fontsize=7.8, family="monospace")
arrow(ax, (25.4, 33), (18.6, 33))
ax.text(22, 30.4, "(text,\nrecord)", ha="center", va="center", fontsize=7.8, family="monospace")
arrow(ax, (18.6, 18), (25.4, 25), "prompt_id", label_pos=(22, 21.5))
arrow(ax, (10, 11.6), (10, 6.9), "append_to_csv(record)", label_pos=(10, 9.2))
arrow(ax, (14, 41.6), (26, 51), "record", label_pos=(21.5, 45.6), rad=-0.2)

arrow(ax, (52.6, 40), (59.4, 46), "stream=True", label_pos=(55.5, 44.8))
arrow(ax, (52.6, 32), (59.4, 32), "stream=True", label_pos=(56, 30.6))
arrow(ax, (52.6, 25), (63, 15.6), "'openai'", label_pos=(57.6, 21.9))
arrow(ax, (76.6, 10), (79.4, 10))
ax.text(78, 12.4, "HTTPS", ha="center", fontsize=7.8, family="monospace")

arrow(ax, (39, 21.6), (39, 16.4), "start / mark_first_token /\ncount_chunk / finish",
      label_pos=(39, 19), both=True)
arrow(ax, (59, 8), (52.6, 10), "", rad=0.0)

ax.text(50, -1.6,
        "All Ollama / vLLM calls use the openai client against an OpenAI-compatible "
        "/v1/chat/completions endpoint with stream_options={'include_usage': True}.",
        ha="center", va="center", fontsize=8, color="#4b5563")

fig.savefig("docs/architecture.png", dpi=160, bbox_inches="tight", facecolor="white")
print("Saved docs/architecture.png")
