
"""
Commercial OpenAI API integration.

Sends prompts to the commercial OpenAI API and returns
the generated response together with performance metrics.
"""

import os
from openai import OpenAI

from src.metrics.logger import RequestTimer


def generate_commercial(prompt, prompt_id=None):
    """
    Send a prompt to OpenAI and return:

        (generated_text, metrics_record)

    Args:
        prompt (str): User prompt.
        prompt_id (str, optional): ID of the test prompt.

    Returns:
        tuple: Generated text and metrics dictionary.
    """

    # Read configuration from environment variables
    api_key = os.getenv("OPENAI_API_KEY")
    model_name = os.getenv("OPENAI_MODEL")
    # gpt-5.6-luna reasons with effort "medium" by default. Hidden reasoning tokens
    # would delay the first visible token and inflate the output token count, so the
    # comparison with the self-hosted models would not be fair. We switch it off.
    reasoning_effort = os.getenv("OPENAI_REASONING_EFFORT", "none")

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    if not model_name:
        raise RuntimeError("OPENAI_MODEL is not configured.")

    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)

    # Initialize performance timer
    timer = RequestTimer(
        model_name=model_name,
        backend="openai",
        prompt_id=prompt_id
    )

    timer.start()

    # Send streaming request
    stream = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "user", "content": prompt}
        ],
        stream=True,
        stream_options={"include_usage": True},
        reasoning_effort=reasoning_effort
    )

    response_parts = []
    usage = None

    # Collect generated response
    for chunk in stream:

        # Usage information is sent in the final chunk
        if chunk.usage is not None:
            usage = chunk.usage
            continue

        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content

        if content:
            timer.mark_first_token()
            timer.count_chunk()
            response_parts.append(content)

    generated_text = "".join(response_parts)

    # Extract token usage
    input_tokens = None
    output_tokens = None

    if usage is not None:
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens

    # Finish timing and create metrics record
    record = timer.finish(
        output_tokens=output_tokens,
        input_tokens=input_tokens
    )

    return generated_text, record
