# Day 1 Report: Model Analysis and Structural Compression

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
| RMSNorms | 0.15M | ~0% |

Each decoder layer is 77.1M params (2.5% of the model).

What this means for compression:
- **The MLP dominates.** Any serious size reduction must shrink MLP weights, either by removing whole layers or by pruning MLP neurons.
- **Head pruning is low-yield here.** Attention is only 11% of the parameters, and GQA ties 8 query heads to each KV head. Removing heads must keep the groups symmetric, and it saves little.
- **Layer pruning has a ceiling.** The embedding is 10% of the model and doesn't shrink with depth. Removing 25% of the layers removes only 22.5% of the parameters.
- **For the 300–700 MB target**, the 151k-token vocabulary (311M params) becomes a large fraction of a small model. Vocabulary trimming is a candidate for later.

## 3. Evaluation set and methodology

`data/eval_set.jsonl`: 50 questions, built by `scripts/build_eval_set.py` with seed 42 from public benchmarks:

| Category | n | Source | Scoring |
|---|---|---|---|
| Math reasoning | 15 | GSM8K test | numeric match |
| Logical reasoning | 15 | BBH logical_deduction_3, boolean_expressions, web_of_lies (5 each) | choice / word |
| Multi-step | 10 | BBH multistep_arithmetic_two, tracking_shuffled_objects_3 (5 each) | numeric / choice |
| Knowledge + instruction following | 10 | ARC-Challenge (5) + 5 hand-written prompts with programmatic checks | choice / exact |

- Prompts ask for a final `Final answer: ...` line. Only that answer is scored, never the explanation.
- Greedy decoding, same chat template and token limits for every model (`scripts/run_eval.py`).
- **Fixes made after inspecting the baseline:**
  - One GSM8K label is wrong (2280 → 2180, verified by hand).
  - The first logic/ARC token limits (256/192) cut off the model's reasoning on 8 items, so they were raised to 512 and given explicit answer-format hints.
  - Scorers were made tolerant of harmless formatting differences.
  - `scripts/rescore.py` re-scores saved outputs without rerunning the model.
- Accuracy runs use a Colab T4 in fp16, batched. All stages use identical conditions. Latency/RAM benchmarks will run separately on the laptop CPU (Day 2), which is a realistic edge-device stand-in.

## 4. Baseline (Stage A)

| Stage | Params | Overall | Math | Logic | Multistep | Knowledge/IF |
|---|---|---|---|---|---|---|
| A. Original | 3.09B | **88%** | 100% | 73% | 80% | 100% |

Caveat: Qwen2.5 was very likely trained on GSM8K-style data, so absolute math scores may be inflated. Our focus is the **relative** change between stages.

## 5. Structural compression: removing 8 of 36 layers (−20% params)

### Why layer pruning
Each decoder layer computes `x = x + f(x)`: it **adds** a correction to the residual stream. If a layer's correction is small, removing it lets the stream pass through almost unchanged. Whole-layer removal also keeps a valid Qwen2 architecture (only `num_hidden_layers` changes), so the result works with every runtime (HF, llama.cpp/GGUF) with no custom code.

### How importance was measured
`scripts/compare_layer_selection.py` compares four strategies, all excluding the first and last layers. Each candidate set is **actually removed** and scored by perplexity on held-out text (wikitext-2 test + GSM8K train, disjoint from calibration and from the eval set). Baseline held-out perplexity: **5.58**.

| Strategy | Idea | Layers removed | Held-out PPL |
|---|---|---|---|
| Block Influence (ShortGPT) | lowest per-layer 1 − cos(h_in, h_out) | 2, 3, 19–23, 34 | 18.51 |
| BI, layers 0–3 protected | same, never remove early layers | 17–23, 34 | 15.11 |
| **Contiguous block (Gromov et al. 2024)** | 8 consecutive layers with the smallest angular distance between block input and output | **16–23** | **10.12** ✅ |
| Single-layer ablation | remove each layer alone, take the 8 least damaging | 3–7, 10, 17, 19 | 38.76 |

### Findings
1. **Per-layer Block Influence is misleading for early layers.** Layers 2–3 change the hidden state's *direction* very little, but they're critical. Removing them, as plain BI did, collapsed the model (Stage B v1: 10% accuracy, garbled text such as "step-by-stare").
2. **Layer damage doesn't add up.** Every single-layer removal costs only +0.6 to +3 PPL (except layer 1: +1690, which is critical). But the 8 individually "cheapest" layers together were the **worst** set (PPL 38.8). Removals interact, so you can't sum single-layer scores.
3. **Measuring a contiguous block as a whole works best.** Layers 16–23 form a redundant middle-deep block: the representation entering layer 16 is closest to the one leaving layer 23. This matches published findings that the deeper-middle layers of LLMs are the most redundant.

### Result (Stage B)

| Stage | Layers | Params | Overall | Math | Logic | Multistep | Knowledge/IF |
|---|---|---|---|---|---|---|---|
| A. Original | 36 | 3.09B | **88%** | 100% | 73% | 80% | 100% |
| B v1: BI pruning (2, 3, 19–23, 34) | 28 | 2.47B (−20%) | 10% | 0% | 7% | 20% | 20% |
| **B: block pruning (16–23)** | 28 | 2.47B (−20%) | **14%** | 0% | 27% | 0% | 30% |

Quality loss before recovery: **−74 points** (88% → 14%).

Qualitative difference: the block-pruned model writes **fluent, well-formed text** (unlike v1), but its multi-step reasoning breaks. Arithmetic chains go wrong, it often doesn't finish with the required `Final answer:` line, and it misses simple instructions (e.g., "cat" reversed → "at"). Perplexity (5.6 → 10.1) shows language modeling is largely intact while reasoning is not. This is consistent with the literature, where GSM8K-style reasoning is the first capability lost to depth pruning and needs **healing**, i.e. recovery training.

## 6. Next steps (Day 2)
- **Recovery:** QLoRA fine-tuning of the 28-layer model on Colab T4, plus knowledge distillation from the 36-layer teacher (teacher-generated answers and/or logit matching), on reasoning data disjoint from the eval set. Re-evaluate as Stage C.
- **Quantization:** convert A, B and C to GGUF (F16, Q8_0, Q4_K_M) with llama.cpp. Measure file size, peak RAM, TTFT, tokens/s and total time on the laptop CPU, separating the pruning gains from the quantization gains.
- **Student model:** evaluate Qwen2.5-0.5B-Instruct (and a distilled version, if time allows) as the path to 300–700 MB.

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
(On Colab: `notebooks/colab_run.ipynb`, generated by `scripts/make_colab_notebook.py`.)
