"""
Cost per query for self-hosted models and the commercial API.

Owner: Team Leader / Project Manager.

    from src.cost.cost_calculator import cost_per_query
    cost = cost_per_query(record)   # record from generate(); USD, or None

Formulas:
  - Commercial API: input_tokens  x input price per token
                  + output_tokens x output price per token
  - Self-hosted:    hourly hardware cost x total_s / 3600
                    (the same as "hourly cost / queries per hour" from the
                    roadmap, for one query that takes total_s seconds)

PRICES ARE NOT FILLED IN YET. Every price must be taken from an official
pricing page and written with its source and date. While a price is None,
cost_per_query() returns None and the app shows "price not set yet".
"""

# ---------- Price assumptions (fill in with source + date) ----------

# Commercial API (USD per 1 million tokens) for OPENAI_MODEL = gpt-5.6-luna, Standard tier.
# Source: https://developers.openai.com/api/docs/pricing and
#         https://developers.openai.com/api/docs/models/gpt-5.6-luna
# Checked: 4 Dec 2026 (verified by Team Leader / Project Manager).
# Cached input ($0.02 / 1M) is not used: our usage records do not report cached tokens.
OPENAI_INPUT_USD_PER_1M = 0.20
OPENAI_OUTPUT_USD_PER_1M = 1.20

# Self-hosted hardware (USD per hour), the same value for all self-hosted variants
# because they all run on the same machine (Colab T4).
#
# Our measurements ran on free Colab, which costs $0 and is not something an
# organization can rely on. We therefore price the same hardware with the official
# hourly rates of Colab Enterprise, Google Cloud's paid Colab:
# Source: https://cloud.google.com/colab/pricing (region us-central1 / Iowa,
#         on-demand "Price" column). Checked: 4 Dec 2026.
#
# The management fee column is 1/6 of the "Price" column in every row, i.e. a 20 %
# fee that is already included in "Price" (confirmed by the Team Leader / Project
# Manager with the footnote on the page). So "Price" is used as the full rate.
#
# Machine: 1x T4 + 2 vCPU + 13 GiB RAM (N1), close to the Colab runtime we
# measured on (2 vCPU, 12.7 GB RAM). Persistent disk is not included.
T4_USD_PER_HOUR = 0.42
N1_VCPU_USD_PER_HOUR = 0.0379332
N1_MEMORY_USD_PER_GIB_HOUR = 0.0050844
VCPUS = 2
MEMORY_GIB = 13

GPU_USD_PER_HOUR = (T4_USD_PER_HOUR
                    + VCPUS * N1_VCPU_USD_PER_HOUR
                    + MEMORY_GIB * N1_MEMORY_USD_PER_GIB_HOUR)   # = 0.5619636

SELF_HOSTED_BACKENDS = ("ollama", "vllm")


def cost_per_query(record):
    """Return the cost of one request in USD, or None if it cannot be calculated.

    Args:
        record (dict): the metrics record returned by generate()
                       (uses backend, input_tokens, output_tokens, total_s).
    """
    backend = record.get("backend")

    if backend == "openai":
        if OPENAI_INPUT_USD_PER_1M is None or OPENAI_OUTPUT_USD_PER_1M is None:
            return None
        input_tokens = record.get("input_tokens")
        output_tokens = record.get("output_tokens")
        if input_tokens is None or output_tokens is None:
            return None
        return (input_tokens * OPENAI_INPUT_USD_PER_1M
                + output_tokens * OPENAI_OUTPUT_USD_PER_1M) / 1_000_000

    if backend in SELF_HOSTED_BACKENDS:
        total_s = record.get("total_s")
        if GPU_USD_PER_HOUR is None or total_s is None:
            return None
        return GPU_USD_PER_HOUR * total_s / 3600

    return None
