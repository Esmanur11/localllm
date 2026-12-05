# Report – Section 7 (DRAFT)

Author role: Frontend / UI Developer · SWE015 Final Project · Group 15 · Team LocalLLM

> **Draft prepared with AI help (Claude)** from `results/failure_examples.md` and the project files.
> Frontend / UI Developer: check the examples against `results/benchmark_results.csv`, then rewrite the text in your
> own words. Delete this box after checking.

---

## 7. Limitations and Future Work

### 7.1 Failure examples

The benchmark stores every answer, and `results/failure_examples.md` lists all wrong answers of the self-hosted
variants. Two typical failures:

**Factual hallucination in Turkish.** *"'Sefiller' romanının yazarı kimdir?"* (reference: Victor Hugo). Q8_0 and AWQ INT4
answered *"'Sefiller' romanının yazarı Orhan Pamuk'tur."* and Q4_K_M answered *"Orhan Pamuk yazdı."* The commercial API
answered correctly. The model gives a fluent, confident and wrong answer, and a user without background knowledge
could not notice the error. This is the most common type of failure in our results: the self-hosted variants reach
93.3–95.6 % accuracy in English but only 56.0–64.0 % in Turkish.

**Arithmetic word problem.** *"Bir kalem 12 TL, bir defter 25 TL'dir. Ali 3 kalem ve 2 defter alırsa toplam kaç TL öder?"*
(reference: 86). Q8_0 and Q4_K_M answered 101 TL, AWQ INT4 129 TL, and the API 86 TL. The self-hosted variants wrote
only the final number, without a calculation.

### 7.2 Limitations

**Measurement setup**
- **One GPU type, one platform.** All measurements ran on a Google Colab T4. Other GPUs, or a dedicated server, would
  give different speeds and costs.
- **One request at a time.** The benchmark sends requests sequentially, so the GPU never serves several users at once.
  This underestimates the throughput of a real deployment, especially for vLLM, and therefore overestimates the
  self-hosted cost per query (Section 6.3).
- **One run per question.** We did not repeat the runs, so we cannot report the variance of the results.
- **Format and engine change together for AWQ.** AWQ runs on vLLM and the GGUF variants on Ollama, so part of the AWQ
  difference may come from the serving engine and not from the quantization format.
- **GPU memory is not fully comparable.** Ollama reports the weights plus its KV cache, while for vLLM we report the
  weights from its startup log, because vLLM reserves most of the GPU memory at startup.
- **Live demo on different hardware.** The demo in the video runs on a MacBook with Ollama (GGUF variants and the API
  only), so the numbers on screen differ from the Colab results table.

**Test set and scoring**
- **Small test set.** 74 questions (70 scored), of which only 25 Turkish questions are scored. Differences of one or
  two questions change the accuracy by several percentage points.
- **Strict automatic scoring.** Answers are compared with a reference automatically. A correct answer written in an
  unexpected form can be scored as wrong: for example, Q4_K_M answered *"Fotosintezi"* (a misspelling) for the reference
  *"fotosentez"*, which counts as wrong.
- **Short-answer instruction.** Every question asks for a short answer with a final line. This makes scoring possible
  but discourages step-by-step reasoning, which probably lowers the accuracy on math and reasoning questions for all
  models.
- **Different tokenizers.** Qwen and OpenAI count tokens differently, so token counts and tokens/s are not exactly
  comparable between the self-hosted models and the API.

**Commercial baseline and cost**
- **One small commercial model.** `gpt-5.6-luna` is a low-cost model. A larger commercial model would be more accurate
  and more expensive. The model has no dated snapshot, so OpenAI may change it over time.
- **Cost model.** Self-hosted cost uses Colab Enterprise on-demand prices for the same hardware. It does not include
  disk, electricity, staff or the cost of buying own hardware. Our measurements themselves ran on free Colab.

### 7.3 Future work

- **Concurrent load test.** Measure queries per hour with many parallel requests on vLLM, to check whether one T4
  reaches the break-even load from Section 6.3.
- **Repeated runs and a larger Turkish test set**, to report variance and more reliable Turkish accuracy.
- **Better scoring:** accept near-miss spellings, or add an LLM-as-judge check for free-text answers.
- **More formats and hardware:** GPTQ and SmoothQuant (W8A8), and the unquantized FP16 model on a GPU with more memory.
- **Retrieval-augmented generation (RAG)** over the organization's own documents, to reduce factual hallucinations like
  the Turkish examples above.
