# Width (structured) pruning for decoder-only LLMs: notes for Qwen2.5-3B-Instruct

> **Research notes written on 22 Nov 2026, before any recovery training.** They are the source material for `reports/LLM structured pruning strategies.md`. Plans, recipes and "our current state" lines describe that date, not the final work. Final results are in the [README](../../README.md) and the [technical report](../../docs/technical_report.md).

Compiled 2026-11-22. Each finding is labelled **[TF]** (training-free: calibration only, no gradient updates to weights beyond closed-form reconstruction) or **[REC]** (after recovery: LoRA, continued pretraining, or distillation). Numbers are as reported by each paper. Different papers use different eval harnesses, so compare numbers only within a table, not across papers.

---

## 0. TL;DR for this project

1. **The parameter budget works out neatly.** Uniform MLP 11008 → **8192** removes 36 x 3 x 2048 x 2816 = **622.9M params (20.2%)**. Dropping 8 whole layers (e.g. the Day-1 contiguous block 16 to 23) removes 8 x 77.08M = **616.6M (20.0%)**. So "MLP→8192" vs "drop layers 16 to 23" is a clean equal-budget width-vs-depth comparison. 8192 is a multiple of 256, so llama.cpp k-quants need no fallback. 8218 (the exact 617M match) is not (see section 9).
2. **For a GGUF/llama.cpp deliverable, prune only the MLP intermediate dimension, and prune it uniformly.**
   - The stock llama.cpp `qwen2` loader hard-codes q_proj/o_proj as `{n_embd, n_embd}`, so head pruning and hidden-dim pruning both break it.
   - The loader also reads one global `n_ff`, so non-uniform MLP widths break it.
   - HF `Qwen2Config` has a single `intermediate_size`.
   - Details and workarounds are in section 9.
3. **Training-free width pruning at 20% hurts GSM8K badly in every recent measurement.**
   - Llama-3.1-8B at 20%: FLAP 48.98 → 3.49, LLM-Pruner → 4.47, NIRVANA → 18.27 (8-shot) [TF] (NIRVANA, 2509.14230).
   - Llama-3.2-3B with only 10% MLP pruning: GSM8K 26.8 → 14.2 [TF] (2512.22671).
   - The exception is calibrating on the model's own reasoning traces with a decode-only loss. RESP keeps Qwen3-8B GSM8K at 95.5 vs 96.7 dense at 20% [TF] (2512.02185). Calibration data is the biggest lever you have.
4. **Recovery changes the ranking.** Before recovery, depth pruning is often competitive. After distillation, width wins on reasoning.
   - Llama-3.1-Minitron-4B, base model: GSM8K 41.2 (width) vs 16.8 (depth).
   - Same, instruct model: 79.8 vs 71.1 [REC] (2408.11796).
   - Qwen2.5-0.5B at 20% after KD: GSM8K 48.6 (width) vs 37.7 (depth) [REC] (2504.13471).
5. **Speed: depth wins.** At equal parameters, depth-pruned models decode faster (Minitron: 2.7x vs 1.8x at about 50% pruning, TensorRT-LLM). In memory-bound bs=1 decoding, both cut weight bytes by about 20% (ideal speedup about 1.25x). Depth also cuts KV cache and per-layer overhead by 22%.
6. **Recommended training-free recipe** (section 10):
   - Score: Minitron/Wanda-sp/FLAP-style activation score on the down_proj input, or OBS error.
   - Compensate with a least-squares (ridge) update of the remaining down_proj columns instead of FLAP's bias, because Qwen2 has no down_proj/o_proj bias.
   - Calibrate on chat-formatted, self-generated reasoning traces.
   - Then do KD recovery if allowed.

---

## 1. Parameter accounting for Qwen2.5-3B (computed)

| Component | Per layer | x36 / total | Share |
|---|---|---|---|
| Attention (q 2048x2048+b, k/v 2048x256+b each, o 2048x2048) | 9.44M | 339.8M | 11.0% |
| MLP (gate, up, down: 3 x 2048 x 11008) | 67.63M | 2434.8M | 78.9% |
| Tied embedding 151936 x 2048 | n/a | 311.2M | 10.1% |
| **Total** | 77.08M/layer | **3.086B** | |

Budgets:

| Change | Params removed | Fraction of total |
|---|---|---|
| One MLP neuron, uniform across 36 layers | 221,184 | |
| MLP 11008 → 8218 | 617.1M | 20.0% |
| MLP 11008 → 8192 | 622.9M | 20.2% |
| MLP 11008 → 8448 | 566.2M | 18.3% |
| MLP 11008 → 7936 | 679.5M | 22.0% |
| One query head, all 36 layers (q rows + bias + o cols) | 18.9M | 0.6% |
| 4 query heads/layer (16 → 12, i.e. 8 → 6 per KV group) | 75.5M | 2.4% |

Head pruning buys very little. It mainly makes sense if you need prefill attention FLOPs down. It does not reduce the KV cache, because KV heads are untouched.

**SliceGPT applied to this model at 20% slicing (estimate):**

| Part | Params |
|---|---|
| Blocks x 0.8 | 2.22B |
| D'xD' shortcut adapters (2 per layer, D'=1638) | +0.19B |
| Untied embedding + head (2 x 151936 x 1638) | +0.50B |
| **Total** | **2.91B** |

That is only **about 5.7% net reduction**. SliceGPT is a poor fit for small tied-embedding models (section 6).

---

## 2. Minitron: NVIDIA (2407.14679, "Compact Language Models via Pruning and Knowledge Distillation")

### Importance (activation-based, forward-only, all axes computed at once)

| Axis | Score |
|---|---|
| Heads | F_head(i) = Sum_{B,S} \|\| Attn(X W_Q^i, X W_K^i, X W_V^i) \|\|_2 |
| MLP neurons | F_neuron(i) = Sum_{B,S} X (W_1^i)^T, where W_1^i is row i of the up-projection |
| Embedding channels | F_emb(i) = Sum_{B,S} LN(X)_i, summed over every LayerNorm/RMSNorm in the model |
| Depth | BI_i = 1 - E[cos(X_i, X_{i+1})], or LM loss / PPL with layer i removed |

- The paper's MLP is non-gated (delta(X W1^T) W2), so it does not discuss SwiGLU.
- **Aggregation:** they tested mean(abs), L2 and variance over the batch and sequence axes. Best is **batch = L2, sequence = mean** (Best Practice #2). (mean, mean) came a close second.
- **The ModelOpt code shows exactly what is hooked** (`modelopt/torch/prune/plugins/mcore_minitron.py`, NVIDIA Model-Optimizer):
  - MLP: hooks the **input of `linear_fc2`** (= down_proj input = silu(gate)\*up for SwiGLU). It computes `act.abs().mean(dim=0)` over seq → `.pow(2).sum(dim=0)` over batch → `.pow(0.5)`.
    - For Qwen2: **score_j = sqrt( Sum_b ( mean_s \|h_{b,s,j}\| )^2 )**, with h = silu(x W_gate^T) ⊙ (x W_up^T).
  - Heads: hooks the input of `linear_proj` (o_proj input). Each head's score is the L2 norm of its 128-dim slice. **Under GQA, query heads are ranked within each KV group** (`importance.view(n_groups, heads_per_group).argsort(dim=1)`). Group-aware trimming keeps the groups aligned.
  - Hidden size: hooks the LayerNorm outputs, aggregates the same way, and sums L2 norms over all norm hooks.
- **Calibration:** 1024 samples drawn randomly from the pretraining data. Single-shot importance estimation is as good as iterative (Best Practice #3).
- **Pruned-head residual merge:** "we add the residual info from the pruned heads back into the remaining heads". Under GQA this is applied to query heads only.

### Training-free quality: unusable at their ratios

Nemotron-4 15B → 8B architecture (hidden 6144→4096, MLP 24576→16384) with no retraining gives LM loss **7.18** (L2, mean), against about 1.9 after training [TF]. Embedding-pruning-only variants start at loss 5.2 to 5.6 and all converge to 1.92 after light retraining. So Minitron importance is a ranking for "what to keep before distillation", not a training-free compressor at high ratios.

### Depth vs width (15B → 8B, LM loss after 1.8B tokens of retraining) [REC]

| Variant | Params | LM loss |
|---|---|---|
| Depth-only (PPL) | 9.39B | 2.155 |
| Depth-only (BI) | 9.39B | 2.177 |
| **Width-only** | **7.74B** | **2.049** |
| Depth + width | 7.91B | 2.062 |

- "width ... pruning outperforms depth, but only after retraining."
- Pruning only neurons and heads starts with lower loss than also pruning embedding channels, but this ordering flips after a few hundred retraining steps.

### Other findings

- **Architecture search:** fewer than 20 candidates within ±5% of the budget, each lightly retrained for about 1.8B tokens (400 steps) to stabilise the ranking. Rankings settle after about 300 steps.
- **Distillation:** 94B tokens for each of Minitron-8B and 4B, about 40x fewer than training from scratch. Logit-only KL is enough when depth is not reduced much. Add intermediate-state losses when depth is cut a lot.
- **Architectures:** 15B (32 layers, hidden 6144, 48 heads, 8 groups, MLP 24576) → 8B (hidden 4096, MLP 16384, heads kept) → 4B (hidden 3072, **24 heads**, MLP 9216).

## 3. "LLM Pruning and Distillation in Practice: The Minitron Approach" (2408.11796)

- **Teacher correction:** fine-tune the *teacher* for about 100B tokens on the distillation corpus first (120 warm-up steps, peak LR at 1/5 of the original). This gives more than 6% lower LM validation loss for the distilled student. Rationale: the teacher's original pretraining data differs from the distillation data. Correction can run in parallel with distillation.
  - Relevance here: if you distil on a small instruct or reasoning set, a short teacher fine-tune on that set is optional. Qwen2.5-3B-Instruct as teacher on its own outputs needs no correction.
- **Calibration:** 1024 samples. Width aggregation: L2 over batch, mean over sequence.
- **Llama-3.1-8B → 4B:**
  - Width: hidden 4096→3072, MLP 14336→9216, heads (32q/8kv) and 32 layers kept.
  - Depth: 32 → 16 layers (contiguous layers 16 to 31 removed).
  - Both are 4.5B total. **Heads were not pruned** in this paper or in MN-Minitron-8B.
- **Distillation:** 94B tokens.

**Base models [REC]:**

| Benchmark | Depth | Width |
|---|---|---|
| MMLU | 58.7 | 60.5 |
| **GSM8K (5-shot)** | **16.8** | **41.2** |
| ARC-C | 52.6 | 55.6 |
| HellaSwag | 73.2 | 76.1 |
| MBPP | 30.7 | 32.4 |

Teacher Llama-3.1-8B: MMLU 65.3, GSM8K 48.6.

**Instruct models [REC]:**

| Benchmark | Depth | Width |
|---|---|---|
| MMLU | 61.2 | 59.9 |
| **GSM8K** | **71.1** | **79.8** |
| HumanEval | 42.7 | 47.0 |
| IFEval | 66.8 | 79.5 |
| MT-Bench | 6.19 | 6.88 |

- **Depth-layer choice:** removing the contiguous block 16 to 31 gave Winogrande 0.595, against 0.50 for 16 non-contiguous layers chosen by per-layer importance. The gap persisted through distillation. This matches the Day-1 finding that contiguous 16 to 23 beats BI.
- **Speed (TensorRT-LLM, FP8, H100, batch 32 to 64):** depth **2.7x** vs width **1.8x** (1.7x in one section) over the 8B.
- **MN-Minitron-8B (Mistral-NeMo 12B):** hidden 5120→4096, MLP 14336→11520, 40 layers kept. Distilled on 380B tokens.

## 4. FLAP (An et al., AAAI 2024, 2312.11983): retraining-free

- **Fluctuation metric (WIFV, Eq. 5)** for input channel j of the output projection (o_proj per head, down_proj per neuron):
  **S_j = (1/(N-1)) Sum_n (X_{n,j} - X̄_j)^2 · \|\|W_{:,j}\|\|_2^2**
  - The first factor is the sample variance of channel j over calibration tokens.
  - The second is the squared column norm of o_proj/down_proj.
  - For heads, the code squares the metric and sums it over each head's 128 channels.
- **Adaptive structure (AL-AM):**
  - Standardise scores per layer and module: (S - mean) / std.
  - Concatenate attention and MLP scores across all layers and apply **one global threshold**.
  - In the code, attention entries are weighted 512/3 in the cumulative budget so that a head and a neuron are traded by parameter cost.
  - Result: non-uniform widths per layer.
  - Ablation, LLaMA-7B at 50%, WikiText2 ppl: WIFV 57.6 (uniform) vs **31.8** (AL-AM).
- **Baseline bias compensation:** B0 = W · ((1 - M) ⊙ X̄), the mean contribution of pruned channels.
  - The code writes it into **`self_attn.o_proj.bias` and `mlp.down_proj.bias`**, which are assumed to exist. Under that code, `.bias.data =` fails if the bias is None.
  - **Qwen2 has no bias on either** (HF hardcodes `o_proj` and `down_proj` with `bias=False`). The stock llama.cpp `qwen2` graph also passes NULL for `ffn_down` bias and never loads `attn_output.bias`.
  - Options:
    - (a) Patch HF modelling and use a llama.cpp arch that loads optional `attn_output.bias`/`ffn_down.bias` (`llama` or `deci`; section 9).
    - (b) Replace bias compensation with a least-squares update of the remaining down_proj columns using *uncentred* second moments. This absorbs part of the mean shift without a bias parameter (FASP/SlimGPT style).
    - (c) Skip compensation.
- **GQA:** the FLAP code applies one head mask to q/k/v with head size 128 hard-coded, so it is **not GQA-aware**. It needs adapting for 16q/2kv.
- **Calibration:** 1024 samples by default.

**LLaMA-7B at 20%, WikiText2 ppl / 7-task zero-shot avg [TF unless noted]:**

| Method | PPL | Zero-shot avg |
|---|---|---|
| Dense | 12.62 | 63.25 |
| Wanda-sp | 22.12 | 63.35 |
| LLM-Pruner, no tune | 19.77 | 56.82 |
| LLM-Pruner + LoRA [REC] | 17.37 | 60.07 |
| **FLAP** | **14.62** | **62.08** |

Later papers show FLAP collapsing on GSM8K (section 8).

## 5. Wanda-sp (structured Wanda; as defined in the FLAP and FASP papers)

- Score for column j: **S_j = Sum_i \|W_ij\| · \|\|X_j\|\|_2**. This is the Wanda score \|W\|·\|\|X\|\| summed over the column.
  - Apply it to o_proj columns grouped per head and to **down_proj column j = neuron j**.
  - \|\|X_j\|\|_2 is the L2 norm of the down_proj input (silu(gate)⊙up) over all calibration tokens.
- No compensation. Uniform per layer.
- Results:
  - Good zero-shot at 20% (63.35 on LLaMA-7B) but poor ppl (22.12) [TF].
  - After LoRA in Kim et al.: 21.4 ppl / 51.8 avg at 20%; 133.6 ppl at 35% [REC].
- FASP (2501.09412) uses this metric plus least-squares restoration (section 7.1). That combination beats FLAP.

## 6. SliceGPT (Ashkboos et al., ICLR 2024, 2401.15024)

- **Mechanism:**
  - Convert LayerNorm to RMSNorm by folding the mean subtraction into the preceding output matrices and the norm scales diag(alpha) into the following input matrices. Qwen2 is already RMSNorm, so only the scale folding is needed.
  - Per block, compute PCA of the residual-stream activations: C_l = Sum X^T X, Q_l = eigenvectors sorted by eigenvalue.
  - Rotate input weights by Q_l^T and output weights by Q_l.
  - Delete the trailing D - D' rotated dimensions (rows of W_in, columns of W_out and of the embedding).
- **Not a standard architecture.** Each residual shortcut needs a D'xD' matrix Q_{l-1}^T Q_l that cannot be folded. The reference code keeps `attn_shortcut_Q` and `mlp_shortcut_Q` per layer. Neither stock HF Qwen2 nor llama.cpp can load it.
- **Tied embeddings:**
  - The embedding is rotated by the first block's Q. The head becomes Q_L^T W_head, with the final-norm scale folded in.
  - Since Q_0 != Q_L, **tying must be broken**: two separate 151936 x D' matrices. The repo needs a model adapter, and llmcompressor-style untying clones the weight.
  - For Qwen2.5-3B this cancels most of the savings (section 1: about 5.7% net at 20% slicing).
- **Results:**

| Model | Slicing | WikiText2 ppl | Zero-shot avg |
|---|---|---|---|
| Llama-2-7B dense | n/a | 5.47 | 69.0 |
| Llama-2-7B [TF] | 20 / 25 / 30% | 6.64 / 7.24 / 8.12 | 58.2 / 55.5 / 51.5 |
| Llama-2-7B, Alpaca RFT [REC] | 20 / 25 / 30% | n/a | 65.5 / 63.0 / 61.3 |
| Phi-2 [TF] | 25% (2.8B → about 2.2B params) | n/a | 54.5 (dense 72.2) |

  Calibration: 1024 x 2048 tokens.
- **Independent checks:**
  - NIRVANA on Llama-3.2-3B at 20%: SliceGPT MBPP **0.0** (dense 38.0), avg 49.5 [TF].
  - FASP: SliceGPT is worst on LLaMA-7B (zero-shot 46.99 at 20%).
- **Verdict:** avoid for this project.

## 7. Methods with reconstruction / weight compensation (most relevant for training-free)

### 7.1 FASP (2501.09412)

- Couples sequential layers. Removing column j of down_proj removes row j of gate/up; for attention, o_proj columns and v rows.
  - **Q/K are not pruned**, because pruning them hurt. The sparsity is moved elsewhere.
- Metric: Wanda-sp column sums.
- Restoration, closed-form ridge least squares:
  **W*_{:,M} = W X X_M^T (X_M X_M^T + delta I)^{-1}**
  where M is the kept index set and X the down_proj inputs.
- Calibration: 128 x 2048 WikiText2.
- **LLaMA-7B WikiText2 ppl [TF]** (this paper's harness: 2048 context, dense about 5.68):

| Sparsity | SliceGPT | FLAP | FASP |
|---|---|---|---|
| 10% | 7.00 | 6.34 | 5.96 |
| 20% | 8.71 | 7.40 | 6.56 |
| 30% | 15.95 | 9.18 | 7.72 |

  Zero-shot at 20%: FASP 61.19 vs FLAP 58.58 vs SliceGPT 46.99.
- **Time:** 3 min for 7B (FLAP 5 min, SliceGPT 44 min).

### 7.2 SlimGPT (NeurIPS 2024, 2412.18110)

- **Structured OBS.** Remove column p and update the rest:
  - Error = \|\|W_{:,p}\|\|^2 / [H^-1]_pp
  - Update Δ = -W_{:,p} / [H^-1]_pp · [H^-1]_{p,:}
  - Rank-1 inverse update: (H_{-p})^-1 = (H^-1 - H^-1_{:,p} H^-1_{p,:} / H^-1_pp)_{-p}
- **FFN:** prune down_proj columns in groups, with group size shrinking from 1024 to 8. **Heads:** grouped Cholesky blocks of H^-1 ("Batched Greedy Pruning").
- **Incremental Pruning Ratio:** r_i = r_0 + (r_{n-1} - r_0) · log(i+1)/log(n). Prune deep layers more, shallow layers less.
- Calibration: 256 x 2048 C4. 7B at 20% takes about 11 to 18 min and about 7 GB.

| Model, 20% | Method | WikiText2 ppl | Zero-shot avg |
|---|---|---|---|
| LLaMA-7B | Dense | 12.63 | 66.09 |
| LLaMA-7B | SlimGPT [TF] | 16.99 | 63.81 |
| LLaMA-7B | SlimGPT + LoRA [REC] | 16.68 | 65.07 |
| LLaMA-7B | LLM-Pruner + LoRA [REC] | 18.01 | 61.50 |
| LLaMA-2-7B | Dense | 12.19 | 66.69 |
| LLaMA-2-7B | SlimGPT [TF] | 16.49 | 63.82 |
| LLaMA-2-7B | SlimGPT + LoRA [REC] | 16.02 | 65.75 |

- **No bias needed**, so it is directly compatible with Qwen2.
- Hessian per layer is 11008² fp32, about 485 MB.

### 7.3 Other reconstruction-based methods

- **ZipLM** (Kurtic, Frantar, Alistarh, NeurIPS 2023, 2302.04089): OBS-style structured removal with optimal update of the remaining weights, plus latency-constrained search. Shown on BERT/GPT-2.
  - DarwinLM reports ZipLM **fails on Qwen-2.5**: uniform pruning beat it on Qwen-2.5-14B (56.9 vs 49.4 avg) [TF]. It is not a safe default for Qwen.
- **OSSCAR** (2403.12983): combinatorial (MIQP-style) layer-wise reconstruction with local search and low-rank updates. Covers OPT-1.3B to 30B. Reports 125x lower ppl than ZipLM on OPT-2.7B [TF]. No Llama/Qwen numbers.
- **Olica** (ICML 2025, 2506.08436):
  - Attention: PCA/SVD on the W_q W_k^T and W_v W_o products (orthogonal neuron decomposition).
  - FFN: neuron pruning plus a **ridge "linear calibration"** of the residual error, stored as a low-rank (3%) extra term. That term is *not* standard architecture unless merged.
  - LLaMA-7B at 20% [TF]: ppl 15.35 / avg 64.54 (SlimGPT 16.99 / 63.81).
  - Cost: 256 x 128 calibration tokens, about 7 min, 3 GB.
- **DarwinLM** (2502.07780):
  - Second-order (ZipLM/OBS) layer-wise pruning of heads and MLP dims in multiples of 32. **K/V are not pruned under GQA.**
  - Evolutionary search over non-uniform per-layer sparsity, with KL-to-dense fitness and training-aware selection.

| Model | One-shot [TF] | After 10B tokens [REC] |
|---|---|---|
| Llama-3.1-8B → 4.6B | 51.6 (uniform 4.5B: 36.1; dense 72.8) | 63.7 |
| Qwen2.5-14B-Instruct → 8.4B | 59.4 (uniform 56.9; dense 78.6) | 68.4 |
| Llama-2-7B → 2.6B | n/a | 62.8, vs Sheared-LLaMA 62.6 with 50B tokens |

- **Týr-the-Pruner** (AMD, 2503.09657): builds a supernet of locally pruned layers at several sparsities, then searches the layer-wise sparsity distribution coarse-to-fine. Claims Llama-3.1-70B at 50% keeps 97% of performance. Independently it collapses on GSM8K at 20% (Llama-3.1-8B: 3.36, per NIRVANA).
- **Probe Pruning** (ICLR 2025, 2502.15618): *dynamic*, batch-wise channel pruning that probes a few hidden states [TF]. It does not produce a static smaller model, so it is irrelevant for a GGUF artifact.

## 8. Gradient / Taylor and learned-mask methods

### LLM-Pruner (Ma et al., NeurIPS 2023, 2305.11627)

- **Dependency graph:** a neuron depends on another if it is an out-neighbour with in-degree 1, or the reverse with out-degree 1. Groups:
  - MLP: gate row j + up row j + down col j.
  - Attention: a head's q/k/v rows + o cols.
  - Channel: a hidden dim across all layers.
- **Importance:** first-order Taylor I = \|ΔL\| ≈ \|(∂L/∂W)^T W\| (vector-wise), or element-wise \|g·w - ½ (g·w)²\|, where the second-order term is approximated by the Fisher diagonal. Summed over the group.
- **Calibration:** only 10 BookCorpus samples of 128 tokens.
- **Layer choice:** layers 1 to 3 and the last layer are skipped ("Block" strategy, layers 5 to 30 pruned at 20%). Channel pruning is worse because it cannot skip them.
- **Recovery:** LoRA r=8, 2 epochs on about 50k Alpaca, about 3 h on one GPU [REC].
- **LLaMA-7B at 20%:** zero-shot 56.82 [TF] → 60.07 [REC] (dense 63.25); ppl 19.77 → 17.37. No reasoning benchmarks in the paper.
- **Independent GSM8K:** Llama-3.1-8B at 20% gives **4.47** (dense 48.98) [TF]. Qwen2.5-7B at 20% gives MBPP 12.4 vs 64.2 dense [TF] (NIRVANA).
- **GQA:** supported since July 2024 for Llama-3/3.1. The README does not document the group handling.

### Others

- **NIRVANA** (2509.14230):
  - Saliency \|∂f/∂W · W\| with f = mean of max logits (NTK-motivated, loss-free), summed per head or MLP unit.
  - Global ranking with an attention/MLP ratio γ. Fitted γ: Llama-3.1-8B 3.36, Llama-3.2-3B 3.02, **Qwen2.5-7B 10.11**, meaning MLP is pruned far more aggressively than attention.
  - Dims rounded to multiples of 8. Picks the calibration batch with minimum KL.
  - Key finding: "Targeting only attention heads leads to a catastrophic performance collapse even at moderate sparsity." MLP-only pruning is stable up to a threshold.
  - **GSM8K, 8-shot, Llama-3.1-8B, 20%, [TF]:**

| Method | GSM8K |
|---|---|
| Dense | 48.98 |
| NIRVANA | 18.27 |
| LLM-Pruner | 4.47 |
| FLAP | 3.49 |
| Týr | 3.36 |

  - Qwen2.5-7B at 20% [TF]: avg 67.97 (dense 77.39). IFEval 37.05 (dense 38.73; FLAP 29.14).
- **RESP / "Think Before You Prune"** (2512.02185), Qwen3-8B, heads + MLP channels [TF]:
  - Importance I(w) = E\|∂L_dec/∂w ⊙ w\|, where L_dec masks out prompt tokens (decode-only loss). Scores are summed per structure and globally ranked.
  - **Calibration: 500 prompts per task with self-generated traces** (max 2048 decode tokens), regenerated progressively as sparsity rises.
  - With C4/WikiText calibration, every method falls below 10% GSM8K at 30%.

| Sparsity | Wanda | GISP | RESP |
|---|---|---|---|
| 0% (dense) | 96.74 | 96.74 | 96.74 |
| 20% | 85.9 | 90.5 | 95.5 |
| 30% | 16.4 | 79.7 | 91.4 |
| 40% | 3.6 | 14.4 | 81.3 |

- **Width-pruning dichotomy in Llama-3.2** (2512.22671):
  - Data-free GLU neuron score: peak-to-peak (max + \|min\|) of the gate row plus the same for the up row. L2 and other metrics collapsed at 10% on 1B.
  - Llama-3.2-3B base, MLP 8192 → about 7373 (10%): **GSM8K 26.8 → 14.2**, MMLU 56.1 → 43.3 [TF].
  - IFEval rose in base models but fell for 1B-Instruct (36.4 → 14.6 at 40%).
  - Batch-1 latency *rose* 12.7% in their HF setup, which suggests unaligned dims or framework overhead.
- **Sheared-LLaMA** (2310.06694):
  - Learned hard-concrete masks over layers, heads, intermediate and hidden dims. Lagrangian constraints force an exact target shape.
  - 0.4B tokens of pruning (about 5x slower per token than training), then **50B tokens** of continued pretraining with dynamic batch loading [REC].
  - 2.7B result: 32 layers, hidden 2560, MLP 6912, 20 heads; avg 56.7.
  - GSM8K only 2.4. No numbers without continued pretraining.
  - Too expensive here, apart from the idea of learned masks.
- **Compresso** (2310.05015): learned L0 masks plus LoRA during instruction tuning, with a "collaborative" prompt. LLaMA-7B → 5.4B, avg 59.5 (SlimGPT table) [REC].
- **DISP-LLM** (NeurIPS 2024, 2410.11988):
  - A hypernetwork learns *different* hidden-dim index subsets per block (dimension-independent). Weights are frozen and only the selection is learned.
  - Needs index-select/add ops in the residual stream, so it is **not a standard architecture**.
- **Bonsai** (2402.05406): forward-only perturbative pruning. Estimates module importance by regressing over sampled sub-models. Fits 7 to 8B at 50% on one A6000. Gradient-free, but slow.
- **MaskLLM** (2409.17481): learnable **2:4 semi-structured** masks via Gumbel-softmax with end-to-end training. Speedup requires sparse tensor cores, so there is **no benefit in llama.cpp/CPU**. Out of scope.

## 9. Implementation constraints for Qwen2.5-3B (verified in source, Nov 2026)

**HF transformers `modeling_qwen2.py`:**
- `Qwen2MLP` uses the scalar `config.intermediate_size`. There is no per-layer list, so non-uniform widths need custom modelling code (`trust_remote_code`) or zero-padding to the maximum width (exact but saves nothing).
- `o_proj`, `down_proj`, `gate_proj` and `up_proj` are `bias=False`; q/k/v are `bias=True`.
- `head_dim = getattr(config,"head_dim", hidden//num_heads)` and `num_key_value_groups = num_heads // num_kv_heads`. If you prune heads you **must set `head_dim: 128` explicitly** in config.json, or HF will compute 2048/12. You also need an equal number of query heads per KV group: query head i uses KV head i // n_rep, so keep heads contiguous per group.

**llama.cpp `src/models/qwen2.cpp`:**
- `create_tensor_qkv(layer, i, n_embd, n_embd, n_embd_gqa, ...)` and `wo {n_embd, n_embd}`: q and o are **hard-coded to n_embd**. Pruning heads (n_head·128 != 2048) or pruning hidden (n_embd != 2048 while heads stay 16x128) will not load.
- FFN uses `n_ff = hparams.n_ff()` (layer 0) for every layer, so **per-layer n_ff is ignored**.
- No `ffn_down.bias` (graph passes NULL) and no `attn_output.bias` is loaded.

**GGUF per-layer support exists elsewhere:**
- `feed_forward_length` and `attention.head_count` may be arrays (`get_key_or_arr` → `n_ff_arr`, `n_head_arr`). Only some archs use `hparams.n_ff(i)`: `openelm` and **`deci`** (the Llama-3.1-Nemotron-51B / NVIDIA Puzzle family).
- `deci` also supports per-layer `n_head_kv`, optional q/k/v biases, optional `attn_output.bias` and `ffn_down.bias`, and FFN-free or attention-free layers.
- It uses **NORM rope** (Qwen2 is NEOX), so exporting Qwen2 as `deci` or `llama` needs the Llama-converter q/k row permutation, applied to the q/k **biases** too.
- The `llama` arch has the `n_embd_head_k * n_head` q/o shapes and optional `wo_b`/`ffn_down_b`, but a single n_ff.
- So: non-uniform widths, head pruning or FLAP bias are possible in llama.cpp only via a `deci`-style re-export (custom converter, needs testing).
- The same per-layer flexibility is how NVIDIA ships Puzzle and Minitron-derived non-uniform models.

**Quantisation alignment:** `llama-quant.cpp` falls back to another type when ncols is not divisible by the block size ("ncols ... not divisible by 256 (required for type q4_K)"). ffn_down has ncols = n_ff, so keep n_ff a **multiple of 256**: 8192 or 8448, not 8218. Multiples of 128/256 are also GPU-friendly. Kim et al. note that odd dims (not divisible by 8) can make width-pruned models *slower* than dense.

**GQA head pruning:**
- 16q/2kv means 8 query heads per KV group. Legal uniform choices are 14 (7/7) or 12 (6/6). Minitron ranks heads within groups.
- DarwinLM and FASP leave K/V (and FASP also Q/K) untouched.
- KV-head pruning (2 → 1) is high-risk and needs training (GQA-style uptraining by mean-pooling K/V).
- Given 2.4% savings for 4 heads/layer plus the llama.cpp incompatibility, **skip head pruning**.

## 10. Width vs depth at equal budget

### Accuracy

- **Before recovery [TF]:** mixed.
  - Minitron: depth+width starts with lower loss than width-only, and the ranking flips after about 200 steps.
  - Kim et al. (Shortened LLaMA, 2402.02834), LLaMA-7B at 20% after LoRA [REC]: depth (PPL criterion) 17.7 ppl / 61.9 avg vs FLAP 17.0 / 59.5 vs LLM-Pruner 17.6 / 61.8. Depth is on par at moderate ratios.
  - With **continued pretraining** (Vicuna-7B → 3.7B), depth reaches 16.0 ppl / 57.1 vs LLM-Pruner+LoRA 38.8 / 50.1. The width baselines were not given CPT, so this is not like-for-like.
- **After real distillation [REC]:** width wins on reasoning.
  - Minitron-4B GSM8K: 41.2 vs 16.8 (base), 79.8 vs 71.1 (instruct).
  - Qwen2.5-0.5B → 0.4B (20%) with KD on Infinity-Instruct: GSM8K **48.6 (width) vs 37.7 (depth)** (dense 45.1).
  - At 30% (0.35B): width 44.4 vs **depth 5.6**, "catastrophic performance degradation, particularly on the GSM8K task" (2504.13471).
  - Same paper: depth was about 20% faster at equal accuracy on a narrow domain task.

### Speed

- Kim et al., bs=1, 12-in/128-out tokens, H100 [TF architectures]:

| Model | tok/s |
|---|---|
| Dense 7B | 53.7 |
| Depth 20% | 66.0 |
| Depth 35% | 80.1 |
| LLM-Pruner (width) 20% | **43.2** (slower than dense; irregular per-layer dims) |

  RTX 3090 shows the same pattern.
- Minitron (TensorRT-LLM, larger batch): depth 2.7x vs width 1.8x.
- **Memory-bound decode** (llama.cpp, edge): tok/s ≈ bandwidth / bytes per token. Bytes per token ≈ all block weights + the 311M tied LM head (the full vocab projection is read every token).
  - Both 20% options cut about 617M params, about 20% of bytes, for an ideal speedup of about 1.25x.
  - Depth additionally removes 8/36 = 22% of KV-cache reads and per-layer kernel/graph overhead. This matters most on GPU at bs=1 and at long context.
  - The Qwen2.5-3B KV cache is small (36 x 2 x 256 x 2 B = 36.9 KB/token at fp16), so the difference is modest until long contexts.
- **Prefill (compute-bound):** linear-layer FLOPs drop about 20% for both. Attention-score FLOPs drop only with depth or head pruning.

## 11. Suggested training-free pipeline for Qwen2.5-3B (MLP-only, 11008 → 8192 uniform)

1. **Calibration set:**
   - Chat-template prompts from GSM8K, ARC and logic train splits.
   - Use the **model's own greedy responses** (self-generated traces, RESP) and mix in some generic text (e.g. 25%).
   - Collect activations on response tokens only (decode-only mask).
   - Aim for 256 to 1024 sequences of 512 to 2048 tokens. You need far more than 11008 tokens for a well-conditioned Hessian.
2. **Hook the down_proj input** h = silu(g)⊙u per layer and accumulate:
   - (a) Σ\|h\| per sequence → Minitron score: L2 over sequences of the per-sequence mean \|h\|.
   - (b) Σh and Σh² → FLAP variance and mean.
   - (c) H = Σ h h^T (11008², fp32), for OBS or least squares.
3. **Scores to compare.** Rank per layer, keeping the top 8192:
   - Minitron (L2, mean) activation norm.
   - Wanda-sp: \|\|X_j\|\|_2 · Σ_i \|W_down[i,j]\|.
   - FLAP WIFV: var_j · \|\|W_down[:,j]\|\|²
   - OBS: \|\|W_down[:,j]\|\|² / [H^-1]_jj, with damping λ ≈ 1% of mean diag.
4. **Remove** rows j of gate_proj and up_proj and columns j of down_proj. Set `intermediate_size: 8192`.
5. **Compensate without bias:** W'_down = W_down H_{:,M} (H_{M,M} + δI)^-1 (FASP closed form), or the SlimGPT sequential OBS updates. Using the uncentred H partly absorbs the FLAP mean term.
6. **Evaluate** ppl and GSM8K/ARC/logic with the existing runner. Compare against the drop-16-23 depth model, which has the same budget.
7. **If recovery is allowed:**
   - Logit KD (KL) from the original Qwen2.5-3B-Instruct on its own responses. Minitron Best Practice #7: logit-only distillation is enough when depth is unchanged. Teacher correction is unnecessary when the teacher generated the data.
   - LoRA or full fine-tuning; expect width to overtake depth here.
8. **Optional non-uniform widths** (FLAP global threshold, or SlimGPT's log-increasing schedule with deeper layers pruned more, while protecting the first 3 and last layers per LLM-Pruner): only with a `deci`-style GGUF export or custom HF code.

## Sources

- Minitron: https://arxiv.org/abs/2407.14679
- Minitron Approach (Llama-3.1-Minitron-4B, MN-Minitron-8B): https://arxiv.org/abs/2408.11796
- NVIDIA Model-Optimizer `mcore_minitron.py`: https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/prune/plugins/mcore_minitron.py
- FLAP: https://arxiv.org/abs/2312.11983 ; code https://github.com/CASIA-IVA-Lab/FLAP (lib/prune.py)
- LLM-Pruner: https://arxiv.org/abs/2305.11627 ; https://github.com/horseee/LLM-Pruner
- SliceGPT: https://arxiv.org/abs/2401.15024 ; https://github.com/microsoft/TransformerCompression
- Sheared-LLaMA: https://arxiv.org/abs/2310.06694
- Shortened LLaMA (Kim et al.): https://arxiv.org/abs/2402.02834
- SlimGPT: https://arxiv.org/abs/2412.18110
- FASP: https://arxiv.org/abs/2501.09412
- Olica: https://arxiv.org/abs/2506.08436
- ZipLM: https://arxiv.org/abs/2302.04089
- OSSCAR: https://arxiv.org/abs/2403.12983
- DarwinLM: https://arxiv.org/abs/2502.07780
- Týr-the-Pruner: https://arxiv.org/abs/2503.09657
- Probe Pruning: https://arxiv.org/abs/2502.15618
- Bonsai: https://arxiv.org/abs/2402.05406
- DISP-LLM: https://arxiv.org/abs/2410.11988
- NIRVANA: https://arxiv.org/abs/2509.14230
- RESP / Think Before You Prune: https://arxiv.org/abs/2512.02185
- Width-pruning dichotomy in Llama-3.2: https://arxiv.org/abs/2512.22671
- From Large to Super-Tiny (Qwen2.5 width vs depth + KD): https://arxiv.org/abs/2504.13471
- Compresso: https://arxiv.org/abs/2310.05015 ; MaskLLM: https://arxiv.org/abs/2409.17481
- HF Qwen2 modelling: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py
- llama.cpp loaders: https://github.com/ggml-org/llama.cpp/tree/master/src/models (qwen2.cpp, deci.cpp, llama.cpp, openelm.cpp), src/llama-model.h (LLAMA_LOAD_LOCALS), src/llama-quant.cpp (fallback)

## Caveats / not verified

- The SliceGPT parameter estimate for Qwen2.5-3B is my calculation, assuming two adapters per layer as in the reference code. It is not from the paper.
- The `deci`/`llama` re-export path for pruned Qwen2 has not been tested. The q/k-bias permutation is required by the rope-type difference, but the stock converter may not handle biases.
- "Sparsity" in NIRVANA and RESP refers to their own prunable-parameter accounting (likely excluding embeddings), so it is not exactly the same as % of total parameters.
- Several papers have internal inconsistencies (Minitron width speedup 1.7x vs 1.8x; SlimGPT time 678 s vs "18 min"; FASP 15 vs 20 min).
