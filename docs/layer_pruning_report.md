# Model analysis and the first pruning attempt (removing whole layers)

> **Written on 22 Nov 2026, before any recovery training.** It covers the architecture analysis, the 50-question evaluation and the first compression attempt, which removed whole layers and failed. The method we kept (MLP width pruning plus distillation) and all final results are in the [README](../README.md) and the [technical report](technical_report.md).

## 1. Teacher model

| | |
|---|---|
| Model | `Qwen/Qwen2.5-3B-Instruct` (Hugging Face) |
| Architecture | Decoder-only transformer (`Qwen2ForCausalLM`) |
| Layers | 36 decoder layers |
| Hidden size / MLP intermediate | 2048 / 11008 (SwiGLU MLP, ratio 5.375×) |
| Attention | 16 query heads, 2 KV heads (grouped-query attention), head dim 128 |
| Vocabulary | 151,936 tokens, input embedding **tied** with `lm_head` |
| Parameters | 3,085,938,688 (3.09B) |
| Size | 6.17 GB in BF16 |
| License | Qwen Research License (see the model card) |
| Hardware used | Laptop: Ryzen 5 5600U, 24 GB RAM, no CUDA GPU. Colab: Tesla T4 16 GB |

Reproduce: `python scripts/download_models.py`, then `python scripts/analyze_architecture.py`.

## 2. Architecture analysis: where the parameters are

| Component | Params | Share |
|---|---|---|
| MLP (gate/up/down) | 2.43B | **78.9%** |
| Attention (q/k/v/o) | 0.34B | 11.0% |
| Embedding (tied with lm_head) | 0.31B | 10.1% |
| RMSNorms | 0.15M | about 0% |

Each decoder layer is 77.1M params (2.5% of the model).

What this means for compression:

| Finding | Why it matters |
|---|---|
| **The MLP dominates.** | Any serious size reduction must shrink MLP weights, either by removing whole layers or by pruning MLP neurons. |
| **Head pruning is low yield here.** | Attention is only 11% of the parameters, and GQA ties 8 query heads to each KV head. Removing heads must keep the groups symmetric, and it saves little. |
| **Layer pruning has a ceiling.** | The embedding is 10% of the model and does not shrink with depth. Removing 25% of the layers removes only 22.5% of the parameters. |
| **The vocabulary matters for the 300 to 700 MB target.** | The 151k-token vocabulary (311M params) becomes a large part of a small model. Vocabulary trimming was a candidate for later. |

## 3. Evaluation set and method

`data/eval_set.jsonl` has 50 questions, built by `scripts/build_eval_set.py` with seed 42 from public benchmarks:

| Category | n | Source | Scoring |
|---|---|---|---|
| Math reasoning | 15 | GSM8K test | numeric match |
| Logical reasoning | 15 | BBH logical_deduction_3, boolean_expressions, web_of_lies (5 each) | choice or word |
| Multi-step | 10 | BBH multistep_arithmetic_two, tracking_shuffled_objects_3 (5 each) | numeric or choice |
| Knowledge and instruction following | 10 | ARC-Challenge (5) plus 5 hand-written prompts with programmatic checks | choice or exact |

Every prompt asks the model to end with a `Final answer: ...` line, and only that answer is scored, never the explanation. Decoding is greedy, with the same chat template and token limits for every model (`scripts/run_eval.py`).

After inspecting the baseline we made four fixes:

1. One GSM8K label was wrong (2280 should be 2180, checked by hand).
2. The first token limits for logic and ARC (256 and 192) cut off the model's reasoning on 8 items, so they were raised to 512 and given explicit answer-format hints.
3. The scorers were made tolerant of harmless formatting differences.
4. `scripts/rescore.py` was added to rescore saved outputs without rerunning the model.

Accuracy runs used a Colab T4 in fp16, batched, with identical conditions for every stage. Speed and memory were measured separately on the laptop CPU, which stands in for a real edge device.

## 4. Baseline (Stage A)

| Stage | Params | Overall | Math | Logic | Multistep | Knowledge/IF |
|---|---|---|---|---|---|---|
| A. Original | 3.09B | **88%** | 100% | 73% | 80% | 100% |

Caveat: Qwen2.5 was very likely trained on GSM8K-style data, so absolute math scores may be inflated. What matters is the **relative** change between stages.

## 5. Removing 8 of 36 layers (20% fewer parameters)

### Why layer pruning was tried first

Each decoder layer computes `x = x + f(x)`, so it **adds** a correction to the residual stream. If a layer's correction is small, removing it lets the stream pass through almost unchanged. Removing whole layers also keeps a valid Qwen2 architecture (only `num_hidden_layers` changes), so the result works in every runtime (Hugging Face, llama.cpp and GGUF) with no custom code.

### How importance was measured

`scripts/compare_layer_selection.py` compares four strategies, all excluding the first and last layers. Each candidate set is **actually removed** and scored by perplexity on held-out text (wikitext-2 test plus GSM8K train, disjoint from the calibration text and from the eval set). The baseline held-out perplexity is **5.58**.

| Strategy | Idea | Layers removed | Held-out PPL |
|---|---|---|---|
| Block Influence (ShortGPT) | lowest per-layer 1 − cos(h_in, h_out) | 2, 3, 19 to 23, 34 | 18.51 |
| BI, layers 0 to 3 protected | same, never remove early layers | 17 to 23, 34 | 15.11 |
| **Contiguous block (Gromov et al. 2024)** | 8 consecutive layers with the smallest angular distance between block input and output | **16 to 23** | **10.12** ✅ |
| Single-layer ablation | remove each layer alone, take the 8 least damaging | 3 to 7, 10, 17, 19 | 38.76 |

### Findings

1. **Per-layer Block Influence is misleading for early layers.** Layers 2 and 3 change the direction of the hidden state very little, but they are critical. Removing them, as plain BI did, collapsed the model (Stage B v1: 10% accuracy, garbled text such as "step-by-stare").
2. **Layer damage does not add up.** Removing any single layer costs only 0.6 to 3 PPL (except layer 1, which costs 1690 and is critical). But the 8 individually "cheapest" layers together were the **worst** set (PPL 38.8). Removals interact, so single-layer scores cannot simply be summed.
3. **Measuring a contiguous block as a whole works best.** Layers 16 to 23 form a redundant middle block: the representation entering layer 16 is closest to the one leaving layer 23. This matches published findings that the deeper middle layers of LLMs are the most redundant.

### Result (Stage B)

| Stage | Layers | Params | Overall | Math | Logic | Multistep | Knowledge/IF |
|---|---|---|---|---|---|---|---|
| A. Original | 36 | 3.09B | **88%** | 100% | 73% | 80% | 100% |
| B v1: BI pruning (2, 3, 19 to 23, 34) | 28 | 2.47B (20% fewer) | 10% | 0% | 7% | 20% | 20% |
| **B: block pruning (16 to 23)** | 28 | 2.47B (20% fewer) | **14%** | 0% | 27% | 0% | 30% |

Before any recovery the model lost **74 points** (88% to 14%).

The block-pruned model still writes **fluent, well-formed text** (unlike v1), but its multi-step reasoning breaks. Arithmetic chains go wrong, it often does not finish with the required `Final answer:` line, and it misses simple instructions (for example "cat" reversed becomes "at"). Perplexity (5.6 to 10.1) shows that language modeling is largely intact while reasoning is not. This is consistent with the literature, where GSM8K-style reasoning is the first ability lost to depth pruning and needs recovery training.

## 6. What happened next

Removing layers was abandoned. We compared seven pruning strategies at the same 20% budget (see `reports/LLM structured pruning strategies.md` and the README), and MLP width pruning with least-squares compensation won clearly. The final model cuts every MLP from 11,008 to 4,864 neurons (44% of all parameters removed) and recovers with logit distillation from the original model on 187M tokens. The README and the [technical report](technical_report.md) have the full story and every number.

## Reproduce

```
python scripts/download_models.py
python scripts/analyze_architecture.py
python scripts/build_eval_set.py
python scripts/run_eval.py models/qwen2.5-3b-instruct A_original_gpu --batch-size 16
python scripts/compare_layer_selection.py models/qwen2.5-3b-instruct --n 8
python scripts/prune_layers.py models/qwen2.5-3b-instruct models/qwen2.5-3b-pruned8-v2 --selection results/layer_selection.json
python scripts/run_eval.py models/qwen2.5-3b-pruned8-v2 B2_pruned8_v2_gpu --batch-size 16
```

On Colab the same steps are in `notebooks/colab_run.ipynb`, generated by `scripts/make_colab_notebook.py`.
