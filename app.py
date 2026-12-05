"""
LocalLLM Gradio app.

The user asks a question, picks a model and sees the answer together with
the measured TTFT, tokens/s, total time and cost per query. In side-by-side
mode the same question goes to two models.

Every request goes through the shared generate() client (src/serving/), the
same code path the benchmark uses, so the numbers on screen are measured in
exactly the same way as in the results table.

Run from the repo root:
    python app.py        -> http://localhost:7860
"""

import gradio as gr
from dotenv import load_dotenv

# Read OPENAI_API_KEY etc. from .env when running locally (Colab and Docker set them directly)
load_dotenv()

from src.cost.cost_calculator import cost_per_query  # noqa: E402
from src.serving import generate  # noqa: E402


# ---------------------------------
# 1. MODEL LIST
# ---------------------------------

# Label shown in the UI -> model key in MODELS (src/serving/client.py)
MODEL_CHOICES = [
    ("GGUF Q8_0 – reference (Ollama)", "qwen2.5-7b-q8_0"),
    ("GGUF Q4_K_M (Ollama)", "qwen2.5-7b-q4_k_m"),
    ("AWQ INT4 (vLLM)", "qwen2.5-7b-awq"),
    ("OpenAI – commercial API", "openai"),
]


# ---------------------------------
# 2. METRIC PANEL
# ---------------------------------

def fmt(value, unit="", digits=2):
    """Format a number for the panel; None means it was not measured."""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}{unit}"


def format_metrics(record):
    """Turn a record from generate() into the text of the metrics panel."""
    cost = cost_per_query(record)
    cost_text = "price not set yet" if cost is None else f"${cost:.6f}"

    return (
        f"TTFT: {fmt(record['ttft_s'], ' s')}\n"
        f"Tokens/s: {fmt(record['tokens_per_s'], digits=1)}\n"
        f"Total time: {fmt(record['total_s'], ' s')}\n"
        f"Tokens (in / out): {record['input_tokens']} / {record['output_tokens']}"
        f" ({record['token_count_method']})\n"
        f"Cost per query: {cost_text}"
    )


# ---------------------------------
# 3. CHAT AND COMPARISON
# ---------------------------------

def ask(model_key, prompt):
    """Ask one model; on error show a message instead of crashing the app."""
    try:
        answer, record = generate(model_key, prompt)
        return answer, format_metrics(record)
    except Exception as e:  # e.g. the server of this model is not running
        return (f"Model error ({type(e).__name__}): {e}\n\n"
                "Is the server for this model running?"), "Metrics unavailable"


def run_comparison(prompt, model_a, compare, model_b):
    if not prompt.strip():
        return "Please enter a question.", "", "", ""

    answer_a, metrics_a = ask(model_a, prompt)

    if compare:
        answer_b, metrics_b = ask(model_b, prompt)
    else:
        answer_b, metrics_b = "Comparison mode is disabled.", ""

    return answer_a, metrics_a, answer_b, metrics_b


# ---------------------------------
# 4. GRADIO INTERFACE
# ---------------------------------

with gr.Blocks(title="LocalLLM Model Comparison") as demo:

    gr.Markdown("# LocalLLM - Model Comparison")
    gr.Markdown("Self-Hosted Quantized LLM Serving: Quality, Latency and Cost")

    with gr.Row():
        model_a = gr.Dropdown(choices=MODEL_CHOICES, value="qwen2.5-7b-q8_0", label="First model")
        model_b = gr.Dropdown(choices=MODEL_CHOICES, value="qwen2.5-7b-q4_k_m", label="Second model")

    compare = gr.Checkbox(label="Enable side-by-side comparison", value=True)

    prompt = gr.Textbox(label="Your question", placeholder="Ask something...", lines=3)

    send = gr.Button("Generate", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown("## Model A")
            answer_a = gr.Textbox(label="Model answer", lines=7)
            metrics_a = gr.Textbox(label="Performance metrics", lines=5)

        with gr.Column():
            gr.Markdown("## Model B")
            answer_b = gr.Textbox(label="Model answer", lines=7)
            metrics_b = gr.Textbox(label="Performance metrics", lines=5)

    send.click(
        fn=run_comparison,
        inputs=[prompt, model_a, compare, model_b],
        outputs=[answer_a, metrics_a, answer_b, metrics_b],
    )


# ---------------------------------
# 5. APPLICATION START
# ---------------------------------

if __name__ == "__main__":
    demo.launch()
