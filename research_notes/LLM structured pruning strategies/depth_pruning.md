# Depth (layer) pruning for decoder-only LLMs: notes for Qwen2.5-3B-Instruct

> **Research notes written on 22 Nov 2026, before any recovery training.** They are the source material for `reports/LLM structured pruning strategies.md`. Plans, recipes and "our current state" lines describe that date, not the final work. Final results are in the [README](../../README.md) and the [technical report](../../docs/technical_report.md).

Target: Qwen2.5-3B-Instruct (36 layers, d=2048, SwiGLU 11008, GQA 16Q/2KV, tied embeddings), remove about 20% of parameters, keep GSM8K and logic reasoning.

Compiled 2026-11-22. Every number below comes from the cited paper unless it is marked **[derived]** (my own arithmetic or inference) or **[unverified]** (from memory, not re-checked against a primary source).

---

## 0. TL;DR for our setting

1. **The parameter budget works out to 8 layers.** **[derived]** Each Qwen2.5-3B decoder layer has 77.08M params: attention 9.44M (q 4.19M+bias, k/v 0.52M each, o 4.19M), MLP 67.63M (3 x 2048 x 11008), norms 4k. 36 layers give 2.775B, plus embedding 151936 x 2048 = 311.2M (tied), so the total is 3.086B. Removing **8 layers = 616.6M = 20.0% of total params** (22.2% of non-embedding). Removing 7 layers = 17.5%.
2. **Training-free removal of about 20 to 25% of layers wipes out GSM8K in every paper that measures it.** Our results (88% to 10 to 14%, math 0%) are normal, not a bug:
   - Qwen3-8B, 8 of 36 blocks removed: GSM8K-CoT 0.94 to **0.00** (BI) and **0.03** (Jacobian-weighted BI). Llama-3.1-8B-IT: 0.67 to 0.00/0.05 (J-BI paper, arXiv 2611.00015).
   - Qwen2.5-7B-Instruct, 7 layers removed (BI): GSM8K 89.4% to **2.1%** (Shrestha et al., arXiv 2602.01997).
   - Llama2-7B with LLM-Streamline (trained replacement layer, 25%): GSM8K 16.5 to **1.82** (arXiv 2403.19135).
   - Gromov et al.: on Llama-2-70B, GSM8K degrades with *any* amount of pruning, while MMLU stays flat up to a cliff (arXiv 2403.17887).
   - Likelihood metrics such as ppl and multiple-choice log-likelihood hide this. Generation-based reasoning is what breaks (Song et al., arXiv 2510.02091; Shrestha et al.).
3. **Our three selection results match the literature:**
   - *BI picked layers 2 to 3 and collapsed.* BI is a local, token-averaged cosine. It is a known failure on the Qwen family: ShortGPT on Qwen1.5-14B reaches WikiText2 ppl **1237** (BlockPruner, arXiv 2406.10594), and ShortGPT on **Qwen2.5-3B** at 28 layers scores **0.175** against 0.636 dense (Kovalev & Tikhomirov, arXiv 2511.05085). Qwen2.5 massive activations are created in early FFNs (sec 2.1). Shortened LLaMA's Taylor+ works around this by protecting the first 4 and last 2 blocks.
   - *Contiguous block 16 to 23 gives the best ppl (10.1).* This matches Kovalev & Tikhomirov's finding on Qwen2.5-3B ("layers 17 to 24 were most often identified as the least significant"). It also matches Minitron (contiguous beats per-layer selection on downstream tasks) and the 2026 exact-optimum study (with linear repair the optimum is one contiguous block).
   - *Top-8 single-layer-ablation was worst (ppl 38.8).* This matches SLEB (one-shot scores pick interacting or consecutive blocks; iterative re-scoring fixes it) and Minitron (16 layers by per-layer importance gave Winogrande 0.50, contiguous 16 to 31 gave 0.595).
   - *Layer 1 alone gives +1690 ppl.* Every exhaustive study finds the first layers critical. The Repair paper reports the first group critical "in every enumerated setting".
4. **Practical path (my recommendation):**
   - **Selection:** pick a contiguous block, constrained to start >= 5 and end <= 33. Score candidates *after* a closed-form linear repair (ReplaceMe LS), using a **generation-relevant objective**: NLL of the dense model's own CoT answers on GSM8K-train and logic prompts, not C4 or wiki ppl.
   - **Repair:** ReplaceMe LS. It is folded into `down_proj`, so the architecture stays standard.
   - **Healing (mandatory for math):** logit-KL distillation from the dense model on self-generated reasoning traces.
   - **Fallback:** if GSM8K will not recover, use fewer layers (4 to 5) plus width pruning of the MLP to reach 20%. Minitron shows width pruning keeps GSM8K far better than depth (base 41.2 vs 16.8).

---

## 1. Master comparison table

"TF" = training-free. All results are on 7 to 8B models unless noted.

| Method (paper) | Selection criterion | One-shot / iterative | Replacement / repair | TF? | Headline result | GSM8K / reasoning | Standard arch (HF + GGUF)? |
|---|---|---|---|---|---|---|---|
| **ShortGPT** (Men et al., 2403.03853) | BI = 1 - E_t cos(x_i,t , x_{i+1},t) per layer | One-shot | None (plain removal) | Yes | Llama2-7B 27.1%: avg 41.24 vs 47.78 dense (86.3% retained), MMLU 43.96 vs 45.39 | Not reported. Authors say generative tasks (XSum, C3) go to about 0 at 25% | Yes |
| **Gromov et al.** (2403.17887) | Angular distance between input of layer l and input of l+n, last token; argmin over l | One-shot block | QLoRA healing on C4 | Selection TF, healing not | MMLU flat until cliff: about 45 to 55% (Llama-2), 35% (Mistral), 25% (Phi-2), **20% (Qwen)** | GSM8K degrades immediately with any pruning (Llama-2-70B) | Yes |
| **SLEB** (Song et al., 2402.09025) | Calibration NLL with block j removed from the *current* model | **Iterative greedy** | None | Yes | Llama-2-7B 20%: wiki ppl 9.14 (dense 5.47), zero-shot avg 56.80 (dense 69.00). 1.25 to 1.28x speedup | Not reported | Yes |
| **Shortened LLaMA** (Kim et al., 2402.02834) | Taylor+ (abs(grad x W) summed per block, first 4 and last 2 protected) or PPL (one-block-removed) | One-shot | LoRA, or CPT for aggressive ratios | Selection TF, healing not | LLaMA-7B 20% + LoRA: PPL crit wiki 17.7 / 61.9% acc. Taylor+ 20.2 / 63.5% (dense 12.6 / 66.3%) | Not reported. PPL criterion is better for generation | Yes |
| **Lu et al., Reassessing** (2411.15558) | 7 metrics. **Reverse-order (drop last layers)** most consistent at 25% | One-shot (iterative gives no clear gain) | **Partial-layer FT: lm_head + last 3 layers** | No (FT) | Llama-3.1-8B-It, 8/32 removed: avg 0.5807 (Alpaca) / 0.5977 (Dolly) vs 0.6299 dense. LoRA 0.5268 | Not reported (MC benchmarks only) | Yes |
| **LaCo** (Yang et al., 2402.11187) | Greedy merge from top down while cos(final hidden) > T | Iterative merge | RDSC parameter merge | Yes | Llama2-7B 27.1%: 80.3% retained | Not reported | Yes |
| **MKA** (2406.16330) | Manifold (diffusion-kernel) similarity + NPIB | Iterative merge | Weighted layer merge | Yes | Llama3-8B MMLU: 43.75% compression with -2.82% (MMLU only) | Not reported | Yes |
| **ReplaceMe** (MTS AI, 2505.02819) | Cosine distance h_i vs h_{i+n} (contiguous block) | One-shot block | **Linear T folded into down_proj** (LS closed form or cosine/Adam) | **Yes** | Llama-3-8B-Instruct 25%: 90.9% rel. perf, ppl 15.88 (UIDL: 82.5%, ppl 2217). Llama-2-7B: 92.5% | Not reported | **Yes** |
| **LLM-Streamline** (2403.19135) | Cosine of input vs output over contiguous n layers | One-shot block | Trained lightweight FFN (best) or transformer layer (MSE) | No (about 1 GPU-h) | Llama2-7B 25%: about 93% (FFN) / 92% (layer) cls. accuracy, about 77% generative | **GSM8K 16.5 to 1.82**. About 5.5M samples to recover 10.6 | Layer variant yes. FFN variant no |
| **LinearPatch** (2505.24680, NeurIPS'25) | Cosine (metric-agnostic) | One-shot block | Symmetric P = H D H^T at interface (Hadamard + channel scale) | Yes (+ optional 5K-sample KD) | Llama-3-8B, 5/32: 94.15% QA (vs 90.84% Streamline). With KD: 95.16% | Not reported | **No** (extra matmul). See sec 6 |
| **Prune&Comp** (2507.18212) | Any (BI in paper) + iterative | Iterative | Magnitude rescaling folded into weights | Yes | Llama-3-8B, 5 layers, BI: ppl roughly halved, 93.19% QA retained (+4.01) | Not reported | Yes (claimed zero overhead) |
| **What matters in transformers / LLM-Drop** (2406.15786) | 1 - cos(in, out) per **attention** or **MLP** sublayer | One-shot | None | Yes | Llama-3-8B, drop 8 attention: 67.4 vs 67.6. Llama-2-13B 8 attention: 68.1 vs 68.2 | Mistral-math OK below 8 attention dropped. MetaMath-7B degrades fast | **No** |
| **BlockPruner** (2406.10594) | Iterative ppl over 2L sublayers (MHA, MLP) | Iterative | None | Yes | Llama2-7B 22%: avg 60.17 vs ShortGPT 58.18. Qwen1.5-14B: 60.45 vs ShortGPT 44.72 | Not reported | **No** |
| **Exact optima / Rgs** (Su et al., 2610.30552) | Greedy search scored *after* LS repair. Rfs second-order score | Iterative (SLEB cost) | ReplaceMe-style LS, ridge | Yes | Ppl 20 to 66% lower than ReplaceMe. Qwen3-1.7B 7/28: 37.7 vs 53.7 | Task-objective variant up to +25 pts (MC tasks) | Yes |
| **J-BI** (2611.00015) | BI after Jacobian-lens transport | One-shot | None | Yes | Qwen3-8B k=8: acc 44.7 vs BI 38.2, ppl 40.7 vs 202 | **GSM8K about 0 for both** (Qwen3-8B 0.00 / 0.03) | Yes |
| **Accuracy-based relevance** (Hinostroza et al., 2605.14075, ICLR'26) | Actual task-accuracy drop per removal, greedy | Iterative | None | Yes | Llama-3-8B 25%: MMLU 58.04 vs cosine 44.07 (dense 65.11) | "Minimal" GSM8K degradation after 2 blocks. Cosine hurts GSM8K | Yes |
| **Iterative layer-wise distillation** (Kovalev & Tikhomirov, 2511.05085) | Task-score drop per removal, re-scored after each FT | Iterative + KD | KL(logits) + MSE(hidden) FT | No | **Qwen2.5-3B** 36 to 28 layers: 0.574 vs 0.636 dense (ShortGPT: 0.175, iter-BI+FT 0.352) | Not evaluated | Yes |
| **SHIFT-LLM** (2608.25068) | Any (6 criteria tested) | n/a | Linear Residual Adapter (closed-form LS, affine) at each cut | Yes | Up to +15.7 pts on Llama-3.1-8B-Instruct | Not reported | Probably not (adapter); unclear |
| **XMerge** (2609.02083) | Relative magnitude + angular change | One-shot | Local refit of adjacent block | Local fit only | Top on 6 of 7 backbones (0.5 to 8B Llama/Qwen) at k=4 | Not reported | Yes ("no architectural changes") |
| **Ghosted Layers** (2605.15491, NeurIPS'26) | Any | n/a | Unconstrained closed-form linear operator at boundary | Yes | Beats LinearPatch and other TF recovery "in most settings" | Not reported | Likely extra op; unclear |
| **Minitron depth** (2408.11796) | Winogrande acc. of contiguous 16-layer drops | One-shot | 94B-token KD | No | Llama-3.1-8B to 4B-Depth (32 to 16 layers) | Base GSM8K **16.8 (depth) vs 41.2 (width)**. After instruct 71.11 vs 79.76 | Yes |

---

## 2. Layer-selection criteria in detail

### 2.1 ShortGPT Block Influence (BI)
- **Formula:** BI_i = 1 - E_{X,t} [ X_{i,t}^T X_{i+1,t} / (||X_{i,t}||_2 ||X_{i+1,t}||_2) ]. This is the cosine between a layer's input and output hidden state at every token position t, averaged over tokens and samples. Calibration data was PG19. Remove the n layers with the lowest BI in one shot.
- **What it removes on Llama/Baichuan:** deep layers. Llama-2-7B, 9 layers: {27,26,25,28,24,29,23,21,22}. Llama-2-13B: {33,31,32,30,29,34,28,35,27,26}.
- **Results:** Llama2-7B at 27.1%: avg 41.24 (86.3% retained), MMLU 43.96/45.39. Llama2-13B at 24.6%: 91.6% retained. These beat LaCo, LLM-Pruner and SliceGPT on MC benchmarks. The paper reports **no GSM8K**. Its limitations section says XSum and C3 fall to nearly zero at 25% removal on 7B models (Llama2-7B XSum 0.67). Post-training with a lightweight gated MLP on 50B tokens recovers only from 41.22 to 43.16.
- **Known failure modes:**
  - **It is local.** It scores how much a block rotates its own input, not whether that change matters downstream (J-BI paper 2611.00015; Hinostroza et al. 2605.14075). Cosine-vs-actual-drop correlation: Pythia R=-0.46, Mistral -0.23, OLMo -0.15. It misranks layer relevance in 93.8% of pairwise cases.
  - **It is unstable on Qwen.** ShortGPT on Qwen1.5-14B gives WikiText2 ppl 1237 and avg 44.72 (BlockPruner gets 60.45). On Qwen2.5-3B at 28/36 layers it scores 0.175 vs 0.636 dense, worse than every other method compared (2511.05085). J-BI paper, Qwen3-8B k=8: BI ppl 202. Gemma-3-12B: about 1.6e6.
  - **Massive activations and attention sinks: probable mechanism for our early-layer pick [derived/inference].** Massive activations are created by a specific early "step-up" FFN block and carried by the residual stream to the end, where "step-down" blocks cancel them (Sun, Canziani, LeCun, Zhu 2026, arXiv 2603.05498). In their numbering (odd = attention, even = FFN, 1-based), Qwen2.5-7B step-up blocks are 8 and 10, meaning the **FFNs of layers 3 and 4 (0-based)**. Llama-2-7B and Llama-3-8B use block 4 (FFN of layer 1). Attention sinks form in the layer after emergence. A step-up layer writes a huge value into a few dimensions of only the BOS or delimiter tokens. When BI averages cosine over all tokens, that one token's drastic change is diluted, so the layer *looks* redundant (low BI). Removing it destroys the sink that every later attention layer relies on. Qwen2.5-3B is likely similar, with step-up around layers 2 to 4. **Check this:** log max|h| per layer on the BOS token. Never remove the step-up layer(s) or the final step-down layers.
  - **Fixes from the literature:**
    - Protect the first ~4 and last ~2 layers (Shortened LLaMA Taylor+).
    - Use downstream-aware scores (J-BI, accuracy-drop).
    - Use contiguous selection with a min start index. ReplaceMe's config defaults to `min_distance_layer: 20` in its sample yaml.
    - Use iterative re-scoring (SLEB, Prune&Comp).

### 2.2 Gromov et al. 2024, "The Unreasonable Ineffectiveness of the Deeper Layers" (arXiv 2403.17887, ICLR'25)
- **Angular distance (Eq. 7):** d(x^(l), x^(l+n)) = (1/pi) * arccos( x_T^(l) . x_T^(l+n) / (||x_T^(l)|| ||x_T^(l+n)||) ). Here x^(l) is the *input* to layer l, and **only the last token T** of each sequence is used, averaged over C4 samples. Algorithm: pick n, compute d for every l, set l* = argmin_l d, drop layers l* .. l*+n-1, then optionally heal.
- **Simpler heuristic:** drop layers L-n .. L-1, keeping the final layer. It needs healing but no similarity computation.
- **Healing:** QLoRA (4-bit) on C4, 164M or 328M tokens (about 5000 steps, global batch 16). Cosine LR, 100 warmup steps. LoRA on FFN modules. Default rank 64; tuned ranks: Llama-2-7B r=2, Mistral-7B r=4, Llama-2-70B r=8. Peak LR 3e-4 (Phi-2 2e-4, Mistral 3e-6, 70B 3e-5).
- **Models:** Llama-2 7/13/70B, Qwen 7/14B (Qwen-1), Mistral-7B, Phi-2.
- **MMLU vs GSM8K:**
  - MMLU and BoolQ are flat, then fall sharply to random. The MMLU transition comes at about 45 to 55% pruned (Llama-2), 35% (Mistral), 25% (Phi-2), and **about 20% (Qwen)**. The Qwen family is the *least* robust, and our 22% sits right at that cliff.
  - Healing adds a little on MMLU and more on BoolQ. Healing mainly repairs C4 loss and ppl.
  - **GSM8K (CoT) degrades immediately with any pruning** (Llama-2-70B). There is no flat region. Knowledge-QA tolerance does not transfer to multi-step reasoning.
- **Our result (16 to 23, ppl 10.1, math 0%)** fits this exactly. A good ppl and MMLU-like proxy does not guarantee multi-step generation.

### 2.3 SLEB (Song et al., ICML 2024, arXiv 2402.09025)
- **Metric:** score(j) = -(1/K) sum_k log p(w_k | w_<k) evaluated with block j removed from the **current** pruned model M'. Remove the lowest-scoring block, then repeat until the target count is reached. Calibration: 128 random WikiText-2 train samples (eval length 2048).
- **Why iterative:**
  - Metric 1 (1-cos, BI-like) gives a large ppl blow-up.
  - Metric 2 (ppl scored once on the dense model) picks consecutive blocks (OPT-6.7B: 3 to 8, 10) and degrades.
  - Metric 3 (iterative) picks non-consecutive blocks (6,7,3,24,18,30,11) and keeps ppl low. This mirrors our single-layer-ablation failure.
- **Results:** Llama-2-7B 20%: C4 ppl 12.32 (dense 7.26), wiki 9.14 (5.47), zero-shot avg 56.80 (69.00). Speedup 1.28x prompt, 1.25x generation (A100). LoRA (r=8, Alpaca, 1 epoch) lifts it to C4 10.50 and avg 61.07. No GSM8K.
- **Cost:** Llama-2-7B 20% = 113 s on 1 A100. 13B = 279 s. 70B = about 1.5 h on 2 GPUs.
- **Caveat:** for a 36-layer model removing 8, the greedy loop runs sum_{k=0..7}(36-k) = 260 single-removal evaluations **[derived]**.

### 2.4 Shortened LLaMA (Kim et al., Nota AI, arXiv 2402.02834)
- **Taylor:** weight-level importance |dL/dW * W| (first-order, second-order omitted), aggregated to the output-neuron level and summed over the block. **Taylor+** adds a heuristic that never prunes the first 4 or last 2 blocks; plain Taylor and Magnitude remove early blocks and collapse. **PPL criterion:** remove each block in turn and measure calibration ppl. **One-shot ranking**; the authors argue the retraining choice matters more than iterative vs one-shot.
- **Retraining:**
  - LoRA: r=8, lr 1e-4, bs 64, 2 epochs on 50K refined Alpaca. About 2 h on 1 A100 for 7B at 20%.
  - CPT: full-parameter on SlimPajama, 8 H100, 6 to 12 days.
- **Results (LLaMA-7B, LoRA):**
  - 20%: PPL criterion wiki 17.7 / avg 61.9%. Taylor+ 20.2 / 63.5% (dense 12.6 / 66.3%).
  - 35%: PPL 23.1 / 55.2%. Taylor+ 33.2 / 55.4%.
  - PPL criterion gives better generation; Taylor+ is slightly better at commonsense MC.
  - Vicuna-7B at 60% pruned: CPT 17.1 ppl / 55.0% vs LoRA 68.9 / 40.1%. LoRA cannot heal aggressive depth pruning.
  - 2.7B CPT model: about 2x tokens/s vs 7B on H100.
- **Other finding:** block-level pruning beats module-level (separate MHA/FFN) pruning for models under 5B.

### 2.5 Taylor / gradient-based layer importance (general)
- **Block Taylor score:** sum over block weights of |g * W|, or the activation form |dL/dh * delta_h|.
- **Second-order repaired-block score (Rfs, 2610.30552):** s(a,b) = sum_t (g_t . delta_t)^2, where g_t = dL/d(residual at position t) and delta_t = the residual error left after the LS repair of block [a,b]. It needs one forward and one backward pass of the intact model, and was within 5% of the best block at 19 of 22 block lengths. This is a cheap, principled way to rank contiguous blocks under repair.
- **Pitfalls:**
  - Plain gradient-times-weight importance is biased toward early blocks (Kim et al.); protect them.
  - Lu et al. found Taylor and magnitude worse than reverse-order and PPL at 25%.
  - On a T4 you cannot hold fp16 weights + weight grads + optimizer for 3B comfortably. Prefer activation-gradient forms (hooks on the residual stream, `requires_grad` on activations only), which need about 1x extra memory for activations, not weights **[derived]**.

### 2.6 Lu et al., "Reassessing Layer Pruning in LLMs: New Insights and Methods" (arXiv 2411.15558)
- **Metrics compared:** Random, Reverse-order, Magnitude-l1/l2, Taylor, PPL, BI. At 25%, **reverse-order (drop the deepest layers)** was most consistent: +5.30% avg over the second-best (PPL) across Vicuna-7B-v1.5, Qwen1.5-7B, Gemma2-2B-It, Llama-3.1-8B-It. They call it "simple yet foolproof". Caveat: this was measured *after* fine-tuning and on MC benchmarks.
- **Fine-tuning:** partial-layer FT of **lm_head + last 3 layers** beat LoRA and QLoRA. Llama-3.1-8B-It: 0.5807 vs LoRA 0.5268. It also trains faster (7931 s vs 10440 s for 2 epochs on 2 A100). QLoRA was slightly worse and much slower.
- **Iterative vs one-shot:** no clear benefit (e.g. 0.5455 vs 0.5268 for LoRA on Llama), not worth the compute.
- **Released models:** Llama-3.1-6.3B-It-Alpaca / -Dolly: 8 of 32 layers removed, FT on Alpaca-cleaned (12.74M tokens) or Dolly-15k (14.96M tokens). Scores 0.5807 / 0.5977 vs 0.6299 dense. Dataset choice matters: an MMLU-train FT gave 0.4165.
- **Gaps:** no GSM8K or generation eval; their qualitative generations look partly incoherent. Shrestha et al. 2026 later tested reverse-order on generative reasoning and found weak recovery.
- **Qwen2.5-3B caveat [derived]:** with tied embeddings, "train lm_head" also trains the input embedding. Either freeze the embedding (train only the last layers) or untie it (+311M params on disk, which defeats the purpose). Last 3 layers = 231M trainable params, about 3.7 GB of fp32 Adam state, which fits a T4.
- **Our evidence vs theirs:** our data says deep-but-not-last (16 to 23) is the low-ppl block, and Kovalev & Tikhomirov say final layers are "highly undesirable" to remove on Qwen2.5-3B. Treat reverse-order as a cheap baseline to compare against after healing, not the default.

### 2.7 Accuracy/task-based and exact-search criteria (2025 to 2026)
- **Hinostroza et al. (ICLR'26, 2605.14075):**
  - Relevance = real accuracy drop when a layer is removed, applied greedily with re-scoring.
  - Llama-3-8B 25%: MMLU 58.04 vs cosine 44.07 (dense 65.11). GSM8K shows "minimal degradation" after 2 blocks with the accuracy criterion, while cosine hurts GSM8K.
  - Cost: 4.6 h vs 8.6 min (L40S).
- **Su et al., "Repair Changes Which Layers to Remove: Exact Optima for Depth Pruning" (2610.30552):**
  - Exhaustive enumeration of about 53k pruned models (Qwen3-1.7B, Gemma-3-4B, Llama-3.1-8B-Instruct, Qwen3-14B, plus a 27B check).
  - Without repair, the optimum is split into 2 to 3 runs, and the best contiguous block can be up to 588% worse (Qwen3-1.7B, 6 groups). **With LS repair, the optimum becomes one contiguous block** (or a block plus a short run).
  - ReplaceMe's cosine pick is 11 to 189% worse than the repaired optimum.
  - Greedy search scored on the repaired model (Rgs, SLEB cost) gives ppl 20 to 66% lower than ReplaceMe. A task-objective version (Rgs-T, CE of the correct option on 200 items/task) is up to +25 pts.
  - **The first layer is never removable** (a run starting at layer 0 cannot be repaired), and the first group was critical in every setting.
  - **Key lesson:** choose layers under the repair you will deploy, with the objective you care about.
- **Kovalev & Tikhomirov (2511.05085), directly on Qwen2.5-3B:**
  - Method: iterative removal by task-score drop, with KD after each removal (KL on logits / 100 + MSE on hidden states).
  - 36 to 28 layers (2.47B): 0.574 vs 0.636 dense, about 9.7% drop (Qwen2.5-1.5B: 0.601). 24 layers: 0.519.
  - Baselines at 28 layers: ShortGPT 0.175, iterative BI 0.142, iterative removal without KD 0.179, iterative BI + FT 0.352.
  - Layers 17 to 24 were most often least significant.
  - Benchmarks are MMLU plus Russian/translation tasks, **no GSM8K**.
  - Code: github.com/kaengreg/layer-wise_distillation. Model: kaengreg/Qwen2.5-2B-layerwise-distilled.

---

## 3. Layer merging

### LaCo (Yang et al., 2402.11187)
- **RDSC merge:** theta*_l = theta_l + sum_{k=1..m} (theta_{l+k} - theta_l). The C=m+1 consecutive layers collapse into layer l, with attention and MLP merged independently.
- **Procedure:** go top-down over [L,H]. Accept a merge only if the cosine of the final hidden states vs the dense model, on a few calibration sentences, stays above T (0.65 for Llama2-7B). Then jump back I=2 layers. C=4 (7B), 6 (13B). Calibration: 10 Wikipedia sentences.
- **Results:** Llama2-7B 27.1%: 37.46 avg (80.3% retained). Under ShortGPT's harness it is weaker: 38.41 vs ShortGPT 41.24, MMLU 26.45 (near random). Post-training on about 1B tokens: 37.46 to 40.33.
- **Fit for us:** the architecture stays standard. It is weaker than plain block removal plus repair on knowledge tasks, and has no reasoning evidence.

### MKA (Liu et al., 2406.16330, v2 2025)
- Manifold learning (diffusion kernel) + Normalized Pairwise Information Bottleneck similarity to choose and weight layer merges.
- Llama3-8B MMLU: 43.75% compression with -2.82%. This is MMLU-only. Given the Gromov result, MMLU retention says little about GSM8K. Architecture stays standard.

### Other merge / cut-and-stitch variants (not verified in depth)
- GeLaCo (evolutionary layer compression, 2507.10059).
- GPTailor (cut and stitch layers across fine-tuned variants, 2506.20480).
- "Layer as Puzzle Pieces" (layer concatenation, 2510.15304).
- XMerge (2609.02083): cross-axis selection plus local reconstruction of the adjacent block, Llama/Qwen 0.5 to 8B, never collapsed across 14 settings.

---

## 4. Block replacement with a cheap module

### ReplaceMe (Shopkhoev et al., MTS AI, arXiv 2505.02819)
- **Selection:** contiguous block of n layers. The cut index i* = argmin_i of the cosine distance between hidden states before block i and after block i+n-1, computed per token and averaged over calibration data.
- **Linear transform:** with M_i = MLP output of layer i (the last kept layer before the cut), Y_i = residual stream + attention output of layer i, and L_{i+n} = hidden state after the removed block, fit T so that M_i T + Y_i ~ L_{i+n}.
  - **LS closed form:** T* = (M^T M)^-1 M^T (L_{i+n} - Y_i). Only the 2048x2048 Gram matrix M^T M and the cross term need to be accumulated, so it streams over any number of tokens. Optional ridge alpha.
  - **Cosine objective:** maximize cos(M_i T, L_{i+n} - Y_i). No closed form; Adam, lr 1e-4, bs 1024, 10 epochs. This needs stored activations.
- **Fold:** T is merged into layer i's `down_proj` (W_down' = T^T W_down in HF `nn.Linear` convention **[derived]**). **The architecture is unchanged**, just n fewer layers. Qwen2 `down_proj` has no bias, so the fold is exact.
- **Calibration:** about 1k to 16k samples. Instruction data (SlimOrca) beat web text (FineWeb). Accuracy is stable from about 1k samples; ppl keeps improving with more. Rule of thumb: about d^2 tokens (about 4M for d=2048 **[derived]**).
- **Results (training-free, 25%):**
  - Llama-3-8B-Instruct: cosine 90.9% rel. perf, ppl 15.88. LS 89.9%, ppl 20.23. UIDL (Gromov, no heal) 82.5%, ppl 2217.
  - Llama-2-7B: 92.5% vs LLM-Streamline (healed) 92.0%, LaCo 82.7%.
  - At 50%: 38.6 vs UIDL 30.4; healing needed.
  - Multi-LT for non-consecutive groups: better ppl (13.95), worse accuracy.
- **Not reported:** no GSM8K or math. No timings (A100-40GB; also tested on a Kaggle P100).
- **Code:** github.com/mts-ai/ReplaceMe. Configs `method: lstsq|cosine`, `layers_to_skip` (default 8), `min_distance_layer` (default 20), `num_A`, `alpha`, `use_4bit`. Hugging Face: MTSAIR/Llama2-5B-ReplaceMe.
- **Weakness:** the selection is still cosine-based. Su et al. show repair-aware greedy selection does much better (sec 2.7).

### LLM-Streamline (Chen et al., arXiv 2403.19135, ICLR'25)
- **Selection:** contiguous n layers whose input and output are most cosine-similar (500 SlimPajama samples).
- **Replacement:** a lightweight network trained with MSE to map the block input to the block output, with original weights frozen.
  - The randomly initialized FFN was best.
  - The other option is a transformer layer initialized from the first pruned layer.
  - Training: 30k samples, about 1 GPU-hour, about 27 GB.
- **Results:** Llama2-7B 25%: about 93% (FFN) / 92% (layer) classification retention, about 77% generative retention. **GSM8K 16.5 to 1.82**. Even 5.5M samples of post-training reach only 10.6.
- **Architecture:** the "layer" variant (a full Qwen2DecoderLayer) is standard. An FFN-only replacement is not a standard Qwen2 layer.
- **Stability metric:** the authors argue accuracy overstates pruned-model quality, and propose a metric that counts agreement with the dense model.

### LinearPatch (Chen et al., NeurIPS 2025, 2505.24680)
- **Diagnosis:** most of the post-pruning loss comes from **activation-magnitude mismatch at the cut**, driven by outlier (massive-activation) channels on special tokens.
- **Patch:** P = H D H^T, where H is a Hadamard matrix that spreads outliers and D = diag(||X^(l*+n)_{:,k}||_1 / ||X^(l*)_{:,k}||_1). P is one symmetric matrix applied to the residual stream at the interface. Init takes about 30 s for 7B.
- **Optional:** KD on 5K samples (top-100 logits, about 30 min on one V100).
- **Results:** Llama-3-8B 5/32: 94.15% QA training-free, 95.16% with KD. Llama-2-7B 7/32: ShortGPT ppl 33.87 to 24.59. Llama-3-8B 7/32: LLM-Streamline ppl 2839 to 85.
- **Not reported:** no GSM8K (it does test DeepSeek-R1-Distill-Qwen-7B and -Llama-8B in an appendix table).
- **Architecture:** **not standard** as published (an extra GEMM). See sec 6 for an exact fold that breaks tied embeddings.
- **Code:** github.com/chenxinrui-tsinghua/LinearPatch.

### Other 2025 to 2026 training-free repair modules
- **Prune&Comp (2507.18212):** estimates the magnitude gap from removing a layer and rescales the remaining weights offline (zero runtime overhead), inside an iterative prune-and-compensate loop. Llama-3-8B 5 layers: ppl about halved, 93.19% QA retained, +4.01 over BI baseline.
- **SHIFT-LLM (2608.25068):** "Linear Residual Adapter" at each cut (identity + closed-form LS affine correction), low-rank or mergeable across consecutive cuts. Up to +15.7 pts on Llama-3.1-8B-Instruct, 5 families, 6 selection criteria. Whether it folds into standard weights is unclear from the abstract.
- **Ghosted Layers (2605.15491, NeurIPS'26):** unconstrained closed-form linear boundary-alignment operator, claimed optimal for the alignment objective and better than LinearPatch.
- **Not found:** I could not find papers named "Taco" or "LLM-Shift" for layer pruning. The closest matches are SHIFT-LLM (distribution-shift correction) and the LaCo/merge family. Treat those names as unconfirmed.

---

## 5. Pruning attention vs MLP sublayers

- **"What Matters in Transformers? Not All Attention is Needed" (He et al., 2406.15786; code CASE-Lab-UMD/LLM-Drop):**
  - Score each sublayer by 1 - cos(input, output), one-shot (iterative is about the same).
  - Attention is highly redundant. Llama-2-13B, 8 attention dropped: 68.1 vs 68.2. Llama-3-8B, 8 dropped: 67.4 vs 67.6. Mistral-7B, 12 dropped: 67.3 vs 70.3 at 1.40x. Llama-2-70B, 40/80 dropped: 71.5 vs 73.9 at 1.48x.
  - Block and MLP drop degrade fast: Llama-2-13B, 8 blocks gives 60.7.
  - Joint drop removes attention first (up to about 14 to 18 layers), then MLP.
  - Deeper (not last) attention layers go first.
  - **GSM8K:** MetaMath-Mistral-7B holds below 8 attention layers dropped, breaks format at 10, fails at 12. MetaMath-7B (Llama-2) degrades quickly.
  - KV cache is halved when half the attention layers are dropped.
- **Siddiqui et al., "A deeper look at depth pruning of LLMs" (2407.16286, NVIDIA):**
  - Self-attention is more prunable than FFN: Mistral-7B can lose 33% of attention layers with no MMLU loss.
  - Adaptive metrics (Shapley) trade one task against another.
  - Simple learned additive biases or low-rank linear adapters emulate pruned layers, giving up to +5% MMLU.
- **BlockPruner (2406.10594):** iterative ppl search over 2L sublayers.
  - It removes MHA first; beyond about 17% sparsity, further MHA removal becomes harmful.
  - Llama2-7B 22%: 60.17 vs ShortGPT 58.18. Qwen1.5-14B: 60.45 vs ShortGPT 44.72.
  - Cost: about 45 min (7B, 2x RTX 4090). Speedup 1.47x at 24%.
  - Removing the iterative search costs a lot (Qwen1.5-14B 60.45 to 40.80).
- **Why it does not fit our goal [derived]:**
  - (a) **Parameter math:** attention is only 9.44M of 77.08M per Qwen2.5-3B layer (12%). Dropping *all 36* attention sublayers removes only 340M = 11% of params. Attention-drop cannot reach 20% params; it is a speed and KV-cache optimization. MLP-only drop gives 67.6M each (9 MLPs = 609M = 19.7%), but MLP is the fragile part.
  - (b) **Not a standard architecture:** a Qwen2 decoder layer without attention (or without MLP) does not exist in HF `Qwen2ForCausalLM` or llama.cpp's `qwen2` arch. LLM-Drop loads such models through custom modeling code (`drop_attn_list` / `drop_mlp_list` in config + `auto_map`, `trust_remote_code=True`). GGUF conversion would need a custom arch.
  - Hack: zeroing `o_proj` (Qwen2 `o_proj` has no bias) makes attention contribute exactly zero, which keeps the standard architecture. It saves no parameters or FLOPs in llama.cpp, only correctness-preserving "disable" semantics, so it is useless for compression.

---

## 6. Standard-architecture compatibility (HF transformers + llama.cpp GGUF)

| Technique | Output | HF loads without custom code | GGUF via convert_hf_to_gguf.py |
|---|---|---|---|
| Plain whole-layer removal (ShortGPT, Gromov, SLEB, Shortened, Lu, accuracy-greedy, Minitron) | Fewer identical Qwen2DecoderLayers | Yes | Yes |
| LaCo / MKA merging | Fewer layers with merged weights | Yes | Yes |
| ReplaceMe (T folded into down_proj), Su et al. Rgs (same repair) | Fewer layers, modified down_proj | Yes | Yes |
| Prune&Comp (offline rescale), XMerge (refit neighbour) | Fewer layers, modified weights | Yes (as described) | Yes |
| LLM-Streamline "layer" variant (full decoder layer) | Standard layer | Yes | Yes |
| LLM-Streamline FFN variant | FFN without attention | No | No |
| LinearPatch / SHIFT-LLM LRA / Ghosted Layers as published | Extra matrix at interface | No (custom module) | No |
| Attention-only / MLP-only drop (LLM-Drop, BlockPruner, joint drop) | Heterogeneous layers | No (trust_remote_code) | No |
| Healing with LoRA / partial FT / KD | Merge LoRA then save | Yes | Yes |

**Notes [derived]:**
- **Folding a full-residual patch P (LinearPatch-style)** into standard weights is possible because the residual stream is linear: h = embed + sum of all `o_proj`/`down_proj` outputs. Right-multiply P into `embed_tokens` and into every `o_proj` and `down_proj` *before* the cut. With **tied embeddings** (Qwen2.5-3B), modifying `embed_tokens` would also change `lm_head`. You would have to untie, which adds 311M params (10% of the model), so this is not worth it. ReplaceMe's design (T on the MLP output only) avoids the problem.
- **HF mechanics:** after `del model.model.layers[i]`:
  - set `config.num_hidden_layers`;
  - renumber `layer.self_attn.layer_idx` (the KV cache is indexed by it);
  - if the installed transformers version's Qwen2Config has a per-layer `layer_types` list or `max_window_layers` (sliding window is disabled in Qwen2.5 anyway), truncate or keep it consistent;
  - keep `tie_word_embeddings=True`.
  - Saving with `save_pretrained` and reloading is the cleanest check.
- **llama.cpp:** `convert_hf_to_gguf.py` reads `num_hidden_layers` and the per-layer tensors, so a uniformly shortened Qwen2 converts normally. Quantize afterward (ShortGPT shows removal and quantization are roughly orthogonal: Llama2-7B removal then 4-bit gives MMLU 41.2 vs 44.0 removal-only).

---

## 7. Rough cost on one T4 (16 GB, fp16, no bf16) for Qwen2.5-3B [derived estimates]

**Assumptions:**
- fp16 weights take about 6.2 GB.
- A forward pass costs about 2 x 3.1e9 = 6.2 GFLOP per token.
- A T4 sustains roughly 15 to 25 TFLOPS in fp16 HF prefill, so about 3 to 4k tokens/s.
- One "eval" = 64 samples x 512 tokens = 32k tokens, about 10 s.
- T4 lacks native bf16, so run in fp16 and watch for inf/NaN from massive activations. Upcast RMSNorm and logits, and check the BOS-token hidden norms.

| Method | Work | Approx. T4 time |
|---|---|---|
| BI / angular distance / cosine block search | 1 forward with `output_hidden_states` | 1 to 3 min |
| Single-layer ablation ppl (36 evals) | 36 x eval | 6 to 10 min |
| Contiguous block of n=8 by real ppl (29 candidate starts) | 29 x eval | 5 to 8 min |
| SLEB iterative, 8 layers | 260 evals (cache the prefix before the earliest candidate to save about 30 to 50%) | 45 to 75 min (at 32k tokens/eval). Several hours at SLEB's 128 x 2048 |
| Taylor (activation-gradient form) | 1 fwd + bwd over calibration, with gradient checkpointing | 5 to 15 min |
| ReplaceMe LS | Stream about 1 to 4M tokens, accumulate M^T M (2048^2, fp64) and M^T(L - Y), solve 2048x2048 | 10 to 25 min. Solve under 1 s |
| ReplaceMe cosine | Store about 0.5M tokens x 2 x 2048 fp16 (about 4 GB), Adam on T | 15 to 30 min |
| Su et al. Rgs (greedy scored after LS repair) | About 260 x (LS fit + eval). LS stats can be reused since the cut boundaries are the same | 1 to 3 h |
| Accuracy/generation-based greedy (GSM8K subset as objective) | 260 x short generation eval | Many hours. Use NLL of dense-model CoT answers as a cheap proxy instead |
| LLM-Streamline replacement FFN/layer | 30k samples MSE training | About 3 to 6 h (1 h on A100) |
| Partial-layer FT (last 3 layers, embedding frozen) | 231M trainable, fp32 Adam about 3.7 GB + activations | About 10 to 15M tokens in about 3 to 6 h |
| QLoRA healing (Gromov-scale, 164M tokens) | n/a | Days on T4. Not feasible; use 5 to 20M tokens of targeted data |
| KD on self-generated GSM8K CoT (e.g. 7.5k problems x a few samples, about 5 to 10M tokens) | Teacher logits precomputed (top-k) or teacher on CPU/offline | About 3 to 8 h |

---

## 8. What helps reasoning survive (evidence-ranked)

1. **Healing on reasoning-shaped, self-generated data is required for GSM8K**, and recovery is partial even then. Shrestha et al. (2602.01997), BI with 7 to 8 layers removed:
   - Task-aligned full FT on 59.8k self-generated GSM8K solutions (2 epochs): Qwen2.5-7B-Instruct 2.1% to **65.2%** (dense 89.4%), Llama-3.1-8B-It 0.9% to 51.5% (dense 79.3%).
   - QLoRA was comparable to full FT for Qwen.
   - RLVR on top gave small, unstable gains.
   - Minitron-4B-Depth, even after 94B KD tokens: GSM8K retention 49%. Arithmetic fell 58% to 13% and did not recover.
   - Generic Alpaca SGR kept about 91% classification but about 63% generative retention.
2. **Selection should use a generation-aware objective.** Cosine and ppl criteria under-protect reasoning layers (Hinostroza et al.; Song et al. 2510.02091: reasoning relies on middle and deep layers, knowledge on shallow ones; likelihood metrics hide the fragility).
3. **Prune less depth, and take the rest from width.** Minitron base GSM8K: depth 16.8 vs width 41.2. After instruct tuning: 71.1 vs 79.8. Shrestha et al.: losses grow disproportionately with more layers removed, while throughput gains from a few layers are modest.
4. **Repair the cut before healing.** ReplaceMe or LinearPatch-style alignment gives a much better starting point than plain removal (ppl 2839 to 85 in the LinearPatch example), and Su et al. show selecting under repair moves the optimum.
5. **Distillation loss:** KL on dense-model logits beat MSE on features (LinearPatch, Kovalev & Tikhomirov). The best Qwen2.5-3B recipe was KL/100 + MSE on the hidden states of the last trainable layer and the final layer.

### Suggested experiment ladder for Qwen2.5-3B (about 20%, 8 layers)
- **A.** Plain removal of 16 to 23 (done): ppl 10.1, math 0%. This is the baseline.
- **B.** Same block plus ReplaceMe LS repair (SlimOrca or the dense model's own chat outputs, about 1 to 4M tokens). Measure ppl, the 50-question eval and GSM8K. Expect better ppl; math will probably still be near 0 (no paper shows training-free GSM8K survival at 20%+).
- **C.** Repair-aware block search: for each start s in [5, 28], with blocks constrained to [5, 33], fit LS and score NLL on dense-model GSM8K/logic CoT completions. Optionally run greedy Rgs for split patterns, or the Rfs second-order score (1 fwd + 1 bwd).
- **D.** Heal with KD (KL on logits from dense Qwen2.5-3B-Instruct) on self-generated GSM8K-train and logic CoT. Train with LoRA on all layers, or full FT of the layers around the cut plus the last 2 to 3 layers (embedding frozen because it is tied). Compare with Lu et al.'s reverse-order baseline under the same healing.
- **E.** If GSM8K after D stays far below the dense model, try 4 to 5 layers depth plus MLP-intermediate width pruning to reach 20%, and compare.

---

## 9. Code repositories
Verified in this session:
- ReplaceMe: https://github.com/mts-ai/ReplaceMe
- LLM-Drop (What Matters in Transformers): https://github.com/CASE-Lab-UMD/LLM-Drop
- LinearPatch: https://github.com/chenxinrui-tsinghua/LinearPatch
- Qwen2.5-3B iterative layer-wise distillation: https://github.com/kaengreg/layer-wise_distillation

From memory, **[unverified]**:
- SLEB: github.com/jiwonsong-dev/SLEB
- Shortened LLaMA: github.com/Nota-NetsPresso/shortened-llm
- Lu et al.: github.com/yaolu-zjut/Navigation-LLM-layer-pruning
- LaCo: github.com/yangyifei729/LaCo
- LLM-Streamline: github.com/RUCKBReasoning/LLM-Streamline
- ShortGPT and Gromov et al.: no official code that I know of (unofficial reimplementations exist; ReplaceMe ships an unofficial UIDL implementation).

## 10. Sources
- ShortGPT: https://arxiv.org/abs/2403.03853 (HTML v3)
- Gromov et al., Unreasonable Ineffectiveness of the Deeper Layers: https://arxiv.org/abs/2403.17887
- SLEB: https://arxiv.org/abs/2402.09025
- Shortened LLaMA: https://arxiv.org/abs/2402.02834
- Lu et al., Reassessing Layer Pruning: https://arxiv.org/abs/2411.15558
- LaCo: https://arxiv.org/abs/2402.11187
- MKA (Pruning via Merging): https://arxiv.org/abs/2406.16330
- ReplaceMe: https://arxiv.org/abs/2505.02819
- LLM-Streamline: https://arxiv.org/abs/2403.19135
- LinearPatch: https://arxiv.org/abs/2505.24680
- Prune&Comp: https://arxiv.org/abs/2507.18212
- What Matters in Transformers: https://arxiv.org/abs/2406.15786
- A deeper look at depth pruning of LLMs: https://arxiv.org/abs/2407.16286
- BlockPruner: https://arxiv.org/abs/2406.10594
- Minitron (Nemotron-15B): https://arxiv.org/abs/2407.14679
- Llama-3.1-Minitron (depth vs width, GSM8K): https://arxiv.org/abs/2408.11796
- On the Limits of Layer Pruning for Generative Reasoning (Shrestha et al., 2026): https://arxiv.org/abs/2602.01997
- Repair Changes Which Layers to Remove (Su et al., 2026): https://arxiv.org/abs/2610.30552
- Rethinking Layer Relevance Beyond Cosine Similarity (ICLR 2026): https://arxiv.org/abs/2605.14075
- Output-Aware Block Influence (J-BI): https://arxiv.org/abs/2611.00015
- Iterative Layer-wise Distillation (Qwen2.5-3B): https://arxiv.org/abs/2511.05085
- Demystifying the Roles of LLM Layers: https://arxiv.org/abs/2510.02091
- Spike, Sparse and Sink (massive activations): https://arxiv.org/abs/2603.05498
- SHIFT-LLM: https://arxiv.org/abs/2608.25068
- XMerge: https://arxiv.org/abs/2609.02083
- Ghosted Layers: https://arxiv.org/abs/2605.15491
