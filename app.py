
import gradio as gr


# ---------------------------------
# 1. MODEL LISTESI
# ---------------------------------

MODELS = ["Q8_0", "Q4_K_M", "AWQ", "OpenAI"]


# ---------------------------------
# 2. MOCK GENERATE FUNCTION
# ---------------------------------

def generate(model_name, prompt):
    """
    Backend hazir olana kadar ornek cevap uretir.
    Daha sonra gercek generate() ile entegre edilecek.
    """

    answer = (
        f"[MOCK RESPONSE - {model_name}]\n\n"
        f"Bu, {model_name} modeli icin ornek cevaptir.\n\n"
        f"Gonderdigin soru: {prompt}"
    )

    record = {
        "ttft_s": 0.42,
        "tokens_per_s": 35.5,
        "total_s": 2.10,
        "input_tokens": len(prompt.split()),
        "output_tokens": 20
    }

    return answer, record


# ---------------------------------
# 3. COST CALCULATION
# ---------------------------------

def cost_per_query(record):
    """
    Gecici maliyet fonksiyonu.
    Gercek fiyatlandirma backend hazir olunca eklenecek.
    """

    return None


# ---------------------------------
# 4. METRIC PANEL
# ---------------------------------

def format_metrics(record):

    cost = cost_per_query(record)

    if cost is None:
        cost_text = "Backend baglantisi bekleniyor (mock)"
    else:
        cost_text = f"${cost:.6f}"

    return (
        f"TTFT: {record['ttft_s']} seconds\n"
        f"Tokens/s: {record['tokens_per_s']}\n"
        f"Total time: {record['total_s']} seconds\n"
        f"Cost per query: {cost_text}"
    )


# ---------------------------------
# 5. CHAT AND COMPARISON
# ---------------------------------

def run_comparison(prompt, model_a, compare, model_b):

    if not prompt.strip():
        return (
            "Please enter a question.",
            "",
            "",
            ""
        )

    try:
        answer_a, record_a = generate(model_a, prompt)
        metrics_a = format_metrics(record_a)

    except Exception as e:
        answer_a = f"Model error: {e}"
        metrics_a = "Metrics unavailable"

    if compare:

        try:
            answer_b, record_b = generate(model_b, prompt)
            metrics_b = format_metrics(record_b)

        except Exception as e:
            answer_b = f"Model error: {e}"
            metrics_b = "Metrics unavailable"

    else:
        answer_b = "Comparison mode is disabled."
        metrics_b = ""

    return answer_a, metrics_a, answer_b, metrics_b


# ---------------------------------
# 6. GRADIO INTERFACE
# ---------------------------------

with gr.Blocks(title="LocalLLM Model Comparison") as demo:

    gr.Markdown("# LocalLLM - Model Comparison")

    gr.Markdown(
        "Self-Hosted Quantized LLM Serving: "
        "Quality, Latency and Cost"
    )

    with gr.Row():

        model_a = gr.Dropdown(
            choices=MODELS,
            value="Q8_0",
            label="First model"
        )

        model_b = gr.Dropdown(
            choices=MODELS,
            value="Q4_K_M",
            label="Second model"
        )

    compare = gr.Checkbox(
        label="Enable side-by-side comparison",
        value=True
    )

    prompt = gr.Textbox(
        label="Your question",
        placeholder="Ask something...",
        lines=3
    )

    send = gr.Button("Generate", variant="primary")

    with gr.Row():

        with gr.Column():
            gr.Markdown("## Model A")

            answer_a = gr.Textbox(
                label="Model answer",
                lines=7
            )

            metrics_a = gr.Textbox(
                label="Performance metrics",
                lines=5
            )

        with gr.Column():
            gr.Markdown("## Model B")

            answer_b = gr.Textbox(
                label="Model answer",
                lines=7
            )

            metrics_b = gr.Textbox(
                label="Performance metrics",
                lines=5
            )

    send.click(
        fn=run_comparison,
        inputs=[prompt, model_a, compare, model_b],
        outputs=[
            answer_a,
            metrics_a,
            answer_b,
            metrics_b
        ]
    )


# ---------------------------------
# 7. APPLICATION START
# ---------------------------------

if __name__ == "__main__":
    demo.launch()
