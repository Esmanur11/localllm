# Report – Section 2 (DRAFT)

Author role: DevOps / Deployment · SWE015 Final Project · Group 15 · Team LocalLLM

> **Draft written with AI help (Claude).** Before it goes into the report, the author must:
> 1. open every paper (links below), check the title, authors, venue and year, and
> 2. check that each summary says what the paper really says, then rewrite it in his own words.
> Numbers from the papers are deliberately left out. Every number in our report comes from our own runs.
> Delete this box after checking.

---

## 2. Literature Review

Serving an LLM on one affordable GPU has two problems. First, the model weights must fit into GPU memory. Second, the server must use the remaining memory and compute efficiently while it answers requests. The literature addresses the first problem with **quantization**, which stores weights (and sometimes activations) with fewer bits, and the second with **serving systems** that manage memory during generation. We review five papers: one on serving and four on quantization, including the two methods behind the formats we compare (AWQ, and the INT8 methods that motivate our Q8_0 reference).

### 2.1 Efficient serving: PagedAttention and vLLM

**Kwon et al. (2023), "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023.**
During generation, a server stores the attention keys and values of every previous token (the KV cache). Earlier systems reserved one contiguous block of memory per request for the longest possible output, which wastes a large part of the memory through fragmentation and over-reservation. The authors propose **PagedAttention**, which splits the KV cache into small fixed-size blocks that do not need to be contiguous, similar to virtual memory pages in an operating system. Memory is allocated only when it is needed and can be shared between requests. They build the **vLLM** serving engine on this idea and show higher throughput than earlier serving systems at similar latency.

*Relation to our work:* we use vLLM to serve the AWQ INT4 variant. Its memory management explains a behavior we observed: vLLM reserves a fixed share of GPU memory at startup (`--gpu-memory-utilization 0.90`) and uses the part not needed for the weights as KV cache. It also explains why throughput would improve with concurrent requests, which our sequential benchmark does not use (Section 7).

### 2.2 Weight-only 4-bit quantization: GPTQ and AWQ

**Frantar et al. (2023), "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", ICLR 2023.**
GPTQ is a one-shot post-training method: it quantizes a trained model without retraining. It processes the model layer by layer and quantizes the weights one after another, using approximate second-order information (from the Hessian of the layer's reconstruction error) to update the not-yet-quantized weights so that the error of the already quantized ones is compensated. This makes 3–4-bit weights possible for very large models, with a small loss in quality and a quantization time short enough for practice.

*Relation to our work:* GPTQ is the main 4-bit post-training baseline in the literature and the method AWQ compares itself with. It is an alternative 4-bit GPU format to the AWQ model we serve.

**Lin et al. (2024), "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", MLSys 2024** (arXiv 2023).
The authors observe that a small fraction of weights is much more important for the output than the rest, and that these "salient" weights can be found from the size of the **activations** they are multiplied with, not from the weights themselves. Instead of keeping these weights in higher precision (which is hardware-unfriendly), AWQ scales the important weight channels before quantization so that their relative error becomes smaller. It needs no backpropagation and only a small calibration set, so it generalizes well across domains. The result is a weight-only INT4 model that runs on standard 4-bit kernels.

*Relation to our work:* our AWQ INT4 variant (`Qwen/Qwen2.5-7B-Instruct-AWQ`) is quantized with this method. On our test set it reaches the same accuracy as the Q8_0 reference (Section 5), which is consistent with AWQ's goal of protecting the weights that matter most.

### 2.3 8-bit quantization and the outlier problem: LLM.int8() and SmoothQuant

**Dettmers et al. (2022), "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", NeurIPS 2022.**
The authors show that, from a certain model size on, a few hidden dimensions contain **outlier features** with very large values. Plain 8-bit quantization of these values destroys the model's quality. LLM.int8() solves this with a mixed-precision decomposition: the few outlier dimensions are multiplied in 16-bit, and all other values in 8-bit with vector-wise scaling. This halves the memory of the weights without measurable quality loss for large models.

*Relation to our work:* this paper explains why 8-bit quantization is considered almost lossless and why we use the 8-bit GGUF Q8_0 variant as the quality reference when the 16-bit model does not fit our GPU (Section 3).

**Xiao et al. (2023), "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models", ICML 2023.**
SmoothQuant also targets activation outliers, but it wants **both** weights and activations in 8 bits (W8A8), so that the fast INT8 matrix units of the GPU can be used. Activations are hard to quantize because of the outliers, while weights are easy. SmoothQuant moves part of this difficulty from the activations to the weights with a mathematically equivalent per-channel scaling, after which both can be quantized to 8 bits without retraining.

*Relation to our work:* SmoothQuant is an alternative INT8 approach that speeds up computation, not only memory. We did not implement it, because our goal is fitting a 7B model on a 16 GB GPU, where weight-only formats (GGUF, AWQ) are the practical choice. It is listed as future work (Section 7).

### 2.4 Summary and research gap

| Paper | Problem | Idea | Used in our project |
|---|---|---|---|
| Kwon et al., 2023 (vLLM) | KV-cache memory waste in serving | Paged, block-wise KV cache | vLLM serves the AWQ variant |
| Frantar et al., 2023 (GPTQ) | Accurate 3–4-bit post-training quantization | Second-order, layer-wise error compensation | Alternative 4-bit format |
| Lin et al., 2024 (AWQ) | Quality loss of 4-bit weights | Protect salient weights found from activations | Our AWQ INT4 variant |
| Dettmers et al., 2022 (LLM.int8()) | Outlier features break 8-bit quantization | Mixed-precision decomposition | Motivates the Q8_0 reference |
| Xiao et al., 2023 (SmoothQuant) | Activation outliers block W8A8 | Move quantization difficulty to the weights | Alternative INT8 approach |

These papers evaluate their methods mainly on English benchmarks, on server GPUs, and usually one method at a time. What an organization needs before self-hosting is a comparison of the formats that are actually available for one model, on one affordable GPU, on its own questions (in our case Turkish and English), together with latency and cost per query against a commercial API. Our project provides this comparison with our own measurements.

---

## References (check every entry)

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *SOSP 2023*. arXiv:2309.06180
- Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. *MLSys 2024*. arXiv:2306.00978
- Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. *ICLR 2023*. arXiv:2210.17323
- Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. *NeurIPS 2022*. arXiv:2208.07339
- Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., & Han, S. (2023). SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. *ICML 2023*. arXiv:2211.10438
