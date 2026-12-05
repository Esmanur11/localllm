# Report – Section 6 (DRAFT)

Author role: Team Leader / Project Manager · SWE015 Final Project · Group 15 · Team LocalLLM

> **Draft prepared with AI help (Claude)** from `results/benchmark_results.csv`, `results/variant_measurements.csv`
> and the prices in `src/cost/cost_calculator.py`. Team Leader / Project Manager: check every number and calculation,
> then rewrite the text in your own words. Delete this box after checking.

---

## 6. Gain and Value

Our target user is an organization that is not allowed to send its data to a commercial API. For this user we quantify
four things: what quantization gains compared with the reference variant, what self-hosting costs per query, how it
compares with the commercial API, and at which load self-hosting would become cheaper. All figures come from our own
runs on one Colab T4; prices are listed with their source and date in Section 6.4.

### 6.1 Gain of quantization (self-hosted variants vs. the Q8_0 reference)

| Gain | AWQ INT4 vs. Q8_0 | Q4_K_M vs. Q8_0 | How it is calculated |
|---|---|---|---|
| Accuracy | ±0 points (84.3 % vs. 84.3 %) | −4.3 points (80.0 % vs. 84.3 %) | difference of accuracy on 70 scored questions |
| Generation speed | +48 % (45.1 vs. 30.4 tokens/s) | +12 % (34.0 vs. 30.4 tokens/s) | ratio of median tokens/s − 1 |
| Median latency | −34 % (0.56 s vs. 0.84 s) | −12 % (0.74 s vs. 0.84 s) | ratio of median latency − 1 |
| Cost per query | −31 % ($0.000241 vs. $0.000350) | −20 % ($0.000280 vs. $0.000350) | ratio of mean cost per query − 1 |
| Disk size | 5.58 GB vs. 8.1 GB | −42 % (4.68 GB vs. 8.1 GB) | ratio of disk size − 1 |
| GPU memory | not comparable (different engine) | −40 % (4,535 vs. 7,532 MiB) | ratio of Ollama `size_vram` − 1 |

**Main result:** AWQ INT4 keeps the accuracy of the 8-bit reference on our test set while it generates 48 % faster and
costs 31 % less per query. For an organization that self-hosts, AWQ INT4 on vLLM is therefore the best of the three
variants. Q4_K_M is the smallest model, which matters on smaller GPUs, but it loses some accuracy.

### 6.2 Cost per query

Cost per query is calculated by `cost_per_query()` in `src/cost/cost_calculator.py` for every benchmark request and
averaged per model:

- **Self-hosted:** hourly machine cost × request time ÷ 3,600. The hourly cost is $0.5619636: one T4 GPU ($0.42) +
  2 N1 vCPU (2 × $0.0379332) + 13 GiB N1 memory (13 × $0.0050844), Colab Enterprise on-demand prices in us-central1,
  management fee included. This machine matches the Colab runtime we measured on (2 vCPU, 12.7 GB RAM).
- **Commercial API:** input tokens × $0.20 / 1M + output tokens × $1.20 / 1M (`gpt-5.6-luna`, Standard tier).

| Model | Mean cost per query | Cost per 1,000 queries |
|---|---|---|
| GGUF Q8_0 | $0.000350 | $0.350 |
| GGUF Q4_K_M | $0.000280 | $0.280 |
| AWQ INT4 | $0.000241 | $0.241 |
| OpenAI `gpt-5.6-luna` | $0.000062 | $0.062 |

### 6.3 Self-hosted vs. commercial API

- **Quality:** the commercial API is 14.3 percentage points more accurate than the best self-hosted variant
  (98.6 % vs. 84.3 %), and the gap is largest in Turkish (100.0 % vs. 64.0 %).
- **Cost:** in our setup the best self-hosted variant (AWQ INT4) costs about 3.9 times more per query than the API
  ($0.000241 vs. $0.000062).
- **Responsiveness:** the self-hosted variants show the first token about ten times sooner (median TTFT 0.08 s vs. 0.76 s).
- **Privacy:** with the self-hosted variants no prompt leaves the organization. With the API every prompt and answer is
  processed by a third party. For our target user this is a hard requirement, not a trade-off.

**Break-even load.** Self-hosting has a fixed cost per hour, while the API is paid per query. Self-hosting becomes
cheaper than the API when the machine answers more queries per hour than

  $0.5619636 per hour ÷ $0.0000620 per query ≈ **9,057 queries per hour**.

In our benchmark, requests were sent one at a time. At the measured mean request time of AWQ INT4 (1.544 s, all 74
questions), one machine answers 3,600 ÷ 1.544 ≈ **2,332 queries per hour** in this sequential mode, about a quarter of
the break-even load. vLLM is designed to serve many requests at the same time (Section 2.1), which would raise the
number of queries per hour on the same GPU; we did not measure this (Section 7). For comparison, running the machine
24/7 for a 30-day month costs $0.5619636 × 24 × 30 ≈ $404.61, which pays for about 6.5 million API queries at our
measured mean API cost.

### 6.4 Summary for the target user

| Question of the organization | Answer from our measurements |
|---|---|
| How much quality do we lose? | AWQ INT4 loses nothing compared with the 8-bit reference; all self-hosted variants are 14.3+ points below the API, mostly in Turkish. |
| How fast is it? | First token in about 0.08 s; AWQ INT4 generates 45.1 tokens/s on one T4. |
| What does one query cost? | $0.000241 with AWQ INT4 vs. $0.000062 with the API at our sequential load; self-hosting needs about 9,057 queries per hour to break even. |
| Does our data stay inside? | Yes, for every self-hosted variant. |

**Price sources (checked 4 December 2026):** OpenAI pricing (https://developers.openai.com/api/docs/pricing) and model
page (https://developers.openai.com/api/docs/models/gpt-5.6-luna); Colab Enterprise pricing
(https://cloud.google.com/colab/pricing), us-central1. Persistent disk, electricity and staff costs are not included.
