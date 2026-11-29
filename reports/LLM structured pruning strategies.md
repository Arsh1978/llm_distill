# Structured pruning of Qwen2.5-3B-Instruct at about 20% while keeping reasoning

> **Written on 22 Nov 2026, before any recovery training.** This was the research that chose which pruning strategies to test. Where it says "our queue" or proposes a T4 recipe, that is the plan at the time, not the final work. What we actually did: we tested 7 strategies at a 20% budget, MLP width pruning with least-squares compensation won (the report's first pick), and we then went further to a 44% cut recovered with logit distillation on 187M tokens. Final results are in the [README](../README.md) and the [technical report](../docs/technical_report.md).

Synthesised from four research notes (depth, width, reasoning/recovery, Qwen-specific constraints), compiled 2026-11-22. Labels: **[TF]** means training-free (calibration plus closed-form fits only). **[REC]** means after recovery training. **[est]** means our own arithmetic or estimate. **(abstract only)** means the notes read only the abstract. Our own numbers are marked **[ours]**.

## Executive summary

- **Our collapse is normal.** In every paper that measures it, training-free removal of 20 to 25% of layers takes GSM8K to about 0, while ppl and MMLU barely move. Our 88% → 10 to 14% (math 0%) **[ours]** matches this. Qwen is the most fragile family: its MMLU cliff comes at about 20% of layers removed ([Gromov et al.](https://arxiv.org/abs/2403.17887); the Qwen figure is snippet-level). Our 8 of 36 layers is 22% of layers.
- **Budget.** 8 layers = 616.6M params, 20.0% of the model. MLP 11008 → 8192 = 622.9M, 20.2%. That gives a clean equal-budget comparison, and 8192 is a multiple of 256, so it is GGUF-friendly **[est]**.
- **Width beats depth for reasoning after recovery.** Minitron-4B GSM8K: 41.2 width vs 16.8 depth (base), 79.8 vs 71.1 (instruct) [REC] ([2408.11796](https://arxiv.org/abs/2408.11796)). Qwen2.5-0.5B at 20% after KD: 48.6 vs 37.7 [REC] ([2504.13471](https://arxiv.org/abs/2504.13471)). Depth wins on speed: 2.7x vs 1.8x in TensorRT-LLM. For memory-bound batch-1 llama.cpp decode, both should give about 1.25x **[est]**.
- **Calibration data is the biggest training-free lever.** Self-generated reasoning traces, scored with a loss on response tokens only, kept Qwen3-8B structured-pruned GSM8K at 95.5% at 20% sparsity. With C4 calibration, every method fell below 10% at 30% [TF] ([RESP](https://arxiv.org/abs/2512.02185)).
- **Recovery is mandatory for math.** The best cheap method is LoRA SFT on the dense model's own rejection-filtered solutions (self-data distillation). At 8 blocks on Llama-3.1-8B-It it reached 57.7 GSM8K vs 29.6 for ground-truth SFT [REC] ([2410.09982](https://arxiv.org/abs/2410.09982)). Generic-text healing fixes ppl but not GSM8K.
- **Qwen-specific hazards.** Layer 1 creates the attention sink (removing it alone gives +1690 ppl). Layer 2's MLP writes the massive activation: channel 318 on token 0 goes from 36 to about 2,560. Layer 35 cancels it. BI ranks layer 2 as the *most* removable layer **[ours, local run]**. Protect layers {0,1,2,3,34,35}, probably 30 as well, and the sink channels.
- **Format constraints.** Stock HF Qwen2 and the llama.cpp `qwen2` arch accept only fewer layers, a uniform smaller FFN, or fewer KV heads. Q-head pruning, hidden-size pruning, per-layer FFN widths, FLAP bias, SliceGPT and attention-only drop all break one or both.
- **Test these 5 strategies (ranked):** (1) Minitron-score MLP→8192 with LS compensation; (2) a hybrid of a 4-layer block plus MLP→9472 with LS; (3) a contiguous 8-layer block chosen *under ReplaceMe LS repair* using a CoT-NLL objective; (4) protected greedy (SLEB-style) depth removal on self-calibration; (5) an OBS/SlimGPT-scored MLP→8192 as a second width criterion. All use self-generated calibration and **the same short self-distillation LoRA recovery**, and are compared pre- and post-recovery. Our queue covers 1 to 4 but has **no recovery step and no OBS variant**.

---

## 1. Why reasoning collapses under pruning

| Mechanism | Evidence |
|---|---|
| Errors compound over long generations. MCQ needs one stable argmax; CoT needs hundreds of correct tokens | [Demystifying…](https://arxiv.org/abs/2603.24652) (abstract only): the deviations are amplified by the softmax and accumulate over decoding steps |
| Arithmetic lives in middle layers | [Shrestha et al.](https://arxiv.org/abs/2602.01997): removing middle layers lowers first-token digit accuracy even without generation. On Qwen2.5-7B, removing layer 23 raises parenthesis errors. [Nepal et al.](https://arxiv.org/abs/2506.22638): Qwen math-critical layers are fixed in pre-training (layer 23 in the 7B), and ablating them costs 60 to 80% of math vs 10 to 30% of TriviaQA |
| Termination and format break (rambling, no final answer) | Seen in our own outputs **[ours]**. [2510.22228](https://arxiv.org/abs/2510.22228): removing 1 to 2 layers sends the loop fraction from 0.1 to 1.0, and SFT does not fix logical loops |
| Likelihood metrics hide the damage | Minitron-Depth MMLU 60.87 vs 61.38 but GSM8K 76.8 → 29.95 [REC] ([UniComp](https://arxiv.org/abs/2602.09130)). Llama-3.1-8B-It with 6 blocks removed: OpenLLM 74.7% retained, GSM8K 75.6 → 1.29 [TF] ([2410.09982](https://arxiv.org/abs/2410.09982)) |
| Qwen is especially fragile | Qwen2.5-0.5B: ShortGPT GSM8K 0.2 at **10%** pruning [TF] ([COMPACT](https://arxiv.org/abs/2509.06836)). ShortGPT, SliceGPT and one-shot pruning score 0 on Qwen2.5-7B math even after RL [REC] ([PTL](https://arxiv.org/abs/2602.04919)) |

Consequence: never select or rank by wiki ppl alone. Use NLL on the dense model's own CoT, plus greedy-decode accuracy and a "parsable final answer" rate on GSM8K-*train* dev items.

## 2. Depth pruning methods compared

| Method | Selection | Repair | TF? | Key result | Reasoning evidence | Std arch? |
|---|---|---|---|---|---|---|
| [ShortGPT](https://arxiv.org/abs/2403.03853) BI | 1 − E_t cos(x_i, x_{i+1}), one-shot | none | yes | Llama2-7B 27%: 86% avg retained | Qwen2.5-3B at 28 layers scores 0.175 vs 0.636 dense ([2511.05085](https://arxiv.org/abs/2511.05085)). Picks our sink layers **[ours]** | yes |
| [Gromov](https://arxiv.org/abs/2403.17887) angular | (1/π)·arccos of the last-token cosine between input of l and input of l+n, argmin over l | QLoRA on C4 | selection only | MMLU flat until the cliff | GSM8K drops with *any* pruning | yes |
| [SLEB](https://arxiv.org/abs/2402.09025) | Iterative: NLL with block j removed from the *current* model | none | yes | Llama-2-7B 20%: wiki 9.14 vs 5.47 | not reported | yes |
| [Shortened LLaMA](https://arxiv.org/abs/2402.02834) | Taylor+ (protect first 4 and last 2) or PPL | LoRA / CPT | no | 20%+LoRA: PPL criterion 17.7 ppl / 61.9% | PPL criterion better for generation | yes |
| [Lu et al.](https://arxiv.org/abs/2411.15558) | Reverse-order (drop the last layers) | lm_head + last 3 layers FT | no | Best on MC after FT | On generation after recovery, BI beats reverse (Qwen 0.468 vs 0.263) ([Shrestha](https://arxiv.org/abs/2602.01997)) | yes |
| [ReplaceMe](https://arxiv.org/abs/2505.02819) | Cosine over a contiguous block | Linear T folded into down_proj | **yes** | Llama-3-8B-It 25%: 90.9% retained, ppl 15.9 vs 2217 unrepaired | not reported | **yes** |
| [Su et al. (repair-aware)](https://arxiv.org/abs/2610.30552) | Greedy or exhaustive, scored *after* LS repair | ReplaceMe LS | yes | ppl 20 to 66% below ReplaceMe. With repair, the optimum is one contiguous block. Layer 0 is never removable | task objective gives up to +25 pts (MC) | yes |
| [Accuracy-based](https://arxiv.org/abs/2605.14075) | Real task-accuracy drop, greedy | none | yes | Llama-3-8B 25%: MMLU 58.0 vs cosine 44.1 | "minimal" GSM8K loss at 2 blocks | yes |
| [Iterative layer-wise KD](https://arxiv.org/abs/2511.05085) | Task drop, re-scored after each KD | KL/100 + hidden MSE | no | **Qwen2.5-3B** 36→28 layers: 0.574 vs 0.636 dense. Layers 17 to 24 least important | no GSM8K | yes |
| [LinearPatch](https://arxiv.org/abs/2505.24680) | any | Hadamard-scaled patch at the cut | yes | Llama-3-8B 7/32: ppl 2839 → 85 | not reported | **no** (folding needs untying, +311M) |
| [LLM-Streamline](https://arxiv.org/abs/2403.19135) | cosine | trained FFN or layer | no | ~93% classification retained | **GSM8K 16.5 → 1.82** | layer variant only |
| [LLM-Drop](https://arxiv.org/abs/2406.15786) / [BlockPruner](https://arxiv.org/abs/2406.10594) | sublayer (attn / MLP) | none | yes | Dropping 8 attention sublayers costs about 0 | MetaMath breaks at 10+ attention drops | **no**. All 36 attention sublayers = only 11% of params |
| [LaCo](https://arxiv.org/abs/2402.11187) / [MKA](https://arxiv.org/abs/2406.16330) | merging | parameter merge | yes | weaker than removal+repair; MKA results are MMLU only | none | yes |

**What our data says:** contiguous 16 to 23 (ppl 10.1) beat BI (18.5), and the top-8 single-ablation set was worst (38.8) **[ours]**. This matches Minitron (contiguous Winogrande 0.595 vs 0.50 for per-layer selection), SLEB (one-shot scores pick interacting blocks), and Kovalev & Tikhomirov's 17 to 24 finding on Qwen2.5-3B. But 16 to 23 is mid-network, exactly where arithmetic lives, so a post-recovery comparison against a later block (24 to 31 or 26 to 33) is warranted ([Shrestha](https://arxiv.org/abs/2602.01997)).

## 3. Width pruning methods compared

All rows are 20% on 7 to 8B models unless noted. Numbers are comparable only within a paper.

| Method | Importance | Compensation | TF result | GSM8K | Qwen2.5-3B fit |
|---|---|---|---|---|---|
| [Minitron](https://arxiv.org/abs/2407.14679) | Activation norm of the down_proj input, L2 over batch, mean over seq | none (KD after) | meant as a ranking before distillation; loss 7.18 at its high TF ratio | 41.2 after KD (4B width) | uniform MLP: **yes** |
| [Wanda-sp](https://arxiv.org/abs/2312.11983) | ‖X_j‖₂·Σ_i\|W_ij\| | none | 63.35 avg, ppl 22.1 | n/a | yes |
| [FLAP](https://arxiv.org/abs/2312.11983) | var(X_j)·‖W_:,j‖² + a global non-uniform threshold | bias B0 = W((1−M)⊙X̄) | ppl 14.6, 62.1 avg | Llama-3.1-8B **3.49** ([NIRVANA](https://arxiv.org/abs/2509.14230)) | **no**: Qwen2 has no down_proj/o_proj bias; non-uniform widths break the format |
| [FASP](https://arxiv.org/abs/2501.09412) | Wanda-sp | ridge LS on the kept down_proj columns | ppl 6.56 vs FLAP 7.40; 3 min | n/a | **yes** |
| [SlimGPT](https://arxiv.org/abs/2412.18110) | structured OBS ‖W_:,p‖²/[H⁻¹]_pp | sequential OBS update | 63.8 avg (dense 66.1) | n/a | yes (no bias). Hessian per layer is about 485 MB |
| [Olica](https://arxiv.org/abs/2506.08436) | PCA plus ridge low-rank correction | extra low-rank term | 64.5 avg | n/a | only if the term is merged |
| [LLM-Pruner](https://arxiv.org/abs/2305.11627) | group Taylor | LoRA | 56.8 → 60.1 [REC] | **4.47** [TF] | yes (uniform) |
| [NIRVANA](https://arxiv.org/abs/2509.14230) | NTK-style saliency; fitted MLP:attn ratio 10.1 on Qwen2.5-7B | none | Qwen2.5-7B 68.0 vs 77.4 | **18.27** | non-uniform |
| [RESP](https://arxiv.org/abs/2512.02185) | E\|∂L_dec/∂w ⊙ w\| on self-traces | none | Qwen3-8B **95.5** vs 96.7 dense | best TF | possible as uniform MLP |
| [SliceGPT](https://arxiv.org/abs/2401.15024) | PCA rotation | shortcut Q matrices | MBPP 0.0 on Llama-3.2-3B | n/a | **no**: untying leaves only about 5.7% net saving **[est]** |
| [DarwinLM](https://arxiv.org/abs/2502.07780) / [ZipLM](https://arxiv.org/abs/2302.04089) | OBS + evolutionary search | OBS | ZipLM *loses* to uniform pruning on Qwen2.5-14B (49.4 vs 56.9) | n/a | non-uniform |
| [Llama-3.2 dichotomy](https://arxiv.org/abs/2512.22671) | peak-to-peak GLU score | none | 10% MLP: GSM8K 26.8 → 14.2 | bad | caution at 3B |

Head pruning buys only 2.4% for 4 heads per layer, and it breaks `qwen2` GGUF. Skip it.

## 4. Width vs depth at equal budget

| Aspect | Depth (8 layers) | Width (MLP → 8192) | Source |
|---|---|---|---|
| Before recovery | Mixed. Both collapse on GSM8K | Mixed; with self-calibration width can hold up (RESP) | [Minitron](https://arxiv.org/abs/2407.14679): the ranking flips after about 200 retraining steps |
| After light LoRA, 20% | ≈ on par on MC (17.7 ppl / 61.9 vs FLAP 17.0 / 59.5) | ≈ | [Kim et al.](https://arxiv.org/abs/2402.02834) |
| After KD, reasoning | GSM8K 16.8 / 71.1; Qwen-0.5B 37.7 (and 5.6 at 30%) | **41.2 / 79.8; Qwen-0.5B 48.6 (44.4 at 30%)** | [2408.11796](https://arxiv.org/abs/2408.11796), [2504.13471](https://arxiv.org/abs/2504.13471) |
| IFEval after KD | 66.8 | 79.5 | 2408.11796 |
| Decode speed | Larger-batch TRT 2.7x; H100 bs=1 +23% at 20% | 1.8x; irregular widths can be *slower* than dense (43.2 vs 53.7 tok/s) | [Kim](https://arxiv.org/abs/2402.02834), Minitron |
| llama.cpp bs=1 (memory-bound) | about 1.25x, plus 22% less KV and per-layer overhead | about 1.25x if uniform and 256-aligned | **[est]** |

Hybrid (4 layers + MLP → 9472 on the remaining 32 layers) = 308.3M + 302.0M = 610.3M = 19.8% **[est]**. It follows the literature's fallback advice: take less depth and make up the rest with width ([Shrestha](https://arxiv.org/abs/2602.01997), Minitron).

## 5. Calibration data

| Finding | Source |
|---|---|
| Self-generated traces with a decode-only loss beat C4 by a large margin for structured pruning of Qwen3-8B (GSM8K 92.7 vs <10 at 30%) [TF]. Regenerating traces partway through pruning helps further (65.1 → 83.2 at 40%) | [RESP](https://arxiv.org/abs/2512.02185) |
| Self-generated beat math data, which beat C4 (MATH500 89.9 / 86.7 / 78.3; unstructured). Correct, medium-length traces work best; traces from a *stronger* model are worse | [2511.18864](https://arxiv.org/abs/2511.18864) |
| A reasoning calibration mix raised SparseGPT GSM8K from 36.9 to 55 | [UniComp](https://arxiv.org/abs/2602.09130) |
| Calibration matters more than the pruning method. About 128 samples is the plateau; more samples lower variance | [Ji et al.](https://arxiv.org/abs/2410.17711) |
| Calibration matters more than the search algorithm for Qwen3 depth pruning; ppl is a weak proxy | [Kim et al. 2026](https://arxiv.org/abs/2604.24938) |
| Instruction data (SlimOrca) beat FineWeb for ReplaceMe. LS needs about d² ≈ 4M tokens **[est]** | [ReplaceMe](https://arxiv.org/abs/2505.02819) |

Recipe: 128 to 500 GSM8K-train prompts (plus non-eval logic and instruction prompts), the dense model's chat-formatted, correctness-filtered answers, loss on response tokens only, sequence length 512 to 1024. Decontaminate: never use GSM8K test or the BBH subtasks we evaluate on, and run an n-gram overlap check.

## 6. Qwen2.5-specific findings and format constraints

**Layer roles [ours, local run]:** L0 has BI 0.95. Removing L1 gives +1690 ppl and garbage output, because the sink never forms. **L2's MLP writes the massive activation** (MLP intermediate 4,288 at channel 3189; residual channel 318 → 2,560) and gets BI 0.040, the lowest of all layers. L3-4 amplify it. L30 has a second spike. L35 cancels it (residual 2,160 → 116). Our BI set {2,3,19 to 23,34} removed the sink amplifiers and L34, which is a plausible cause of the 10% result. Removing {2} or {2,3} alone stayed coherent on one prompt (not proof of safety). Published Qwen2.5-7B ablations also show layer 2 removal causing incoherence ([Shrestha](https://arxiv.org/abs/2602.01997), [Nepal](https://arxiv.org/abs/2506.22638)). On Qwen, magnitude does not locate super-weights ([2607.08733](https://arxiv.org/pdf/2607.08733), snippet only). Hard-protect down_proj input channel 3189 in L2 (and the L30/L35 spike channels) during width pruning. Activation-norm scores keep them naturally; weight-magnitude scores may not.

| Change | HF stock `Qwen2ForCausalLM` | GGUF `qwen2` |
|---|---|---|
| Remove whole layers | ✅ renumber `self_attn.layer_idx` and set `num_hidden_layers` and `layer_types` (otherwise `DynamicCache` raises IndexError or strict validation fails) | ✅ |
| Uniform FFN ↓ | ✅ | ✅. Use a multiple of 256 (8192, 9472, 8448), otherwise k-quants fall back (Q4_K → Q5_0) |
| ReplaceMe T folded into down_proj | ✅ (down_proj has no bias, so the fold is exact) | ✅ |
| Q heads ↓ / hidden ↓ | ✅ only with explicit `head_dim: 128` | ❌ (wq/wo hard-coded to n_embd). Relabel as `llama` arch (untested) |
| Per-layer FFN widths, FLAP bias | ❌ (`per_layer_config` raises `AmbiguousGlobalPerLayerAttributeError`) | ❌. `deci` arch only (untested) |
| SliceGPT, LinearPatch, attention-only drop | ❌ | ❌ |
| Vocab trimming | ✅ | ✅ if the tokenizer is rebuilt. Low ROI at 3B (64k vocab saves 5.8%); do last |

Other quirks: tied embeddings mean LoRA or edits to lm_head also change the input embedding, so freeze it. Full-vocab logits cost 311 MB per 512-token sequence in fp32, so use `logits_to_keep` or top-k KD. fp16 on the T4 is safe for inference (max 3,300 residual / 4,908 intermediate vs the 65,504 limit **[ours]**). Re-check `isfinite` after training. `llama-quantize --prune-layers` allows quick CPU tests of depth candidates.

## 7. Recovery recipe on a free T4

Ranking of recovery methods for math, consistent across sources: on-policy or self-generated distillation (± RLVR) > logit KD ≈ self-data distillation > SFT on external ground truth >> C4/CPT healing ([COMPACT](https://arxiv.org/abs/2509.06836): CPT gives GSM8K 0.0, SDD gives 11.3).

| Step | Setting | Cost **[est]** |
|---|---|---|
| Data | Dense Qwen2.5-3B-It answers all ~7.3k GSM8K-train questions (minus dev); keep the correct ones; 2 to 4 samples each. Add 5 to 15k Dolly/Alpaca prompts and non-eval logic prompts. Every target ends with `<|im_end|>` | 20 to 60 min with vLLM fp16; HF `generate` is several times slower |
| Train | fp16 LoRA (no 4-bit needed; the 2.47B student is 4.9 GB) on q,k,v,o,gate,up,down. r 16 to 64, α = r to 2r, lr 1e-4 to 2e-4 cosine, 3% warmup, effective batch 32 to 64, seq 512 to 1024, grad checkpointing, response-only loss. fp32 LoRA params + GradScaler, RMSNorm in fp32. Embedding/lm_head frozen (tied) | about 700 to 1,600 tok/s, so 13 to 29M tokens in 5 h |
| Ranking probe | Same 300-500-step recipe for every candidate before choosing (Minitron rankings settle after about 300 to 400 steps) | 30 to 45 min per candidate |
| Optional | Top-k (20 to 50) teacher-logit forward-KL (Minitron: logit KL alone is best). Partial full FT of the layers next to the cut (about 1.2 GB per layer of Adam state) | teacher + student fit only at micro-batch 1 to 2 |
| Not feasible | Gromov-scale QLoRA (164M tokens), CPT or Minitron-scale KD, RLVR within a day | n/a |

Expected outcome **[est, from the notes]**: GSM8K recovers to about 35 to 70% of dense for 22% depth pruning. Published 7 to 8B anchors are 73 to 76% retention with task-aligned self-distillation [REC] ([Shrestha](https://arxiv.org/abs/2602.01997), [Thangarasa](https://arxiv.org/abs/2410.09982)). No paper reports Qwen2.5-**3B** depth pruning with GSM8K recovery. Width should retain more.

## 8. Ranked shortlist (equal ~20% budget)

Notation: h = silu(x W_gateᵀ) ⊙ (x W_upᵀ) is the down_proj input, collected on the self-calibration set over response tokens only. Pruning neuron j removes row j of gate_proj and up_proj and column j of down_proj.

| # | Strategy | Importance formula | Implementation notes |
|---|---|---|---|
| 1 | **Width: Minitron MLP 11008→8192 + LS compensation** | score_j = sqrt( Σ_b ( mean_s \|h_{b,s,j}\| )² ) ([ModelOpt](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/prune/plugins/mcore_minitron.py)). Keep the top 8192 per layer (uniform) | LS (FASP form): with H = Σ h hᵀ (uncentred, 11008², fp32/fp64) and kept set M, set W'_down = W_down H_{:,M} (H_{M,M} + δI)⁻¹, δ ≈ 1% of mean diag. This absorbs FLAP's mean term without a bias. Force-keep L2 channel 3189 and the L30/L35 spike channels. Set `intermediate_size: 8192` |
| 2 | **Hybrid: 4-layer contiguous block + MLP→9472 + LS** | depth as in #3 with n=4; width as in #1 on the remaining 32 layers | 19.8% of params **[est]**. Hedges arithmetic loss from depth while keeping some of depth's speed. Do depth first, then recompute activations for width |
| 3 | **Depth: contiguous 8-block chosen under ReplaceMe LS, with a generation objective** | For each start s with the block inside [4, 33] (protect 0 to 3, 34 to 35): fit T* = (MᵀM)⁻¹ Mᵀ(L_{s+n} − Y_s), where M = MLP output of layer s−1 (the last kept layer before the cut), Y = residual + attention output of that layer, L = hidden state after the block. Score = response-token NLL of the dense model's CoT. Optional cheap ranker: Rfs s(a,b) = Σ_t (g_t·δ_t)² ([Su](https://arxiv.org/abs/2610.30552)) | Fold W'_down = Tᵀ W_down (HF convention). Accumulate the 2048² Gram in fp64 over about 1 to 4M tokens; the solve takes under 1 s. About 26 candidates × (fit + eval): roughly 1 to 2 h **[est]**. With repair, the optimum is contiguous, so no split search is needed |
| 4 | **Depth: protected iterative greedy (SLEB)** | score(j) = −(1/K) Σ log p(w_k \| w_<k) on self-traces with block j removed from the *current* model; remove the argmin and repeat 8 times; layers 0 to 3, 34 to 35 excluded | 260 evaluations, 45 to 75 min **[est]**; cache the prefix. Best Qwen GSM8K retention after recovery in [Shrestha](https://arxiv.org/abs/2602.01997) came from task-driven iterative removal (0.581 vs BI 0.329). Optionally score after LS repair (Su's Rgs) |
| 5 | **Width: OBS / SlimGPT MLP→8192** | err_j = ‖W_down[:,j]‖² / [H⁻¹]_jj with damped H; sequential OBS update Δ = −W_:,p/[H⁻¹]_pp · [H⁻¹]_{p,:}; groups shrink from 1024 to 8 | A second width criterion that is reconstruction-aware. About 485 MB Hessian per layer. Caveat: ZipLM (also OBS) lost to uniform pruning on Qwen2.5-14B, so it may not beat #1 |
| ref | Plain 16 to 23 removal (done), and reverse-order (drop 26 to 33, keep 34 to 35) under identical recovery | n/a | Lu et al.'s cheap post-FT baseline |

Do not test: BI or single-ablation sets (already failed), SliceGPT, FLAP with bias or non-uniform widths, head pruning, attention-only drop, LinearPatch as published.

## 9. How our queued experiments map

| Queued | Shortlist # | Comment |
|---|---|---|
| `depth_block8_self` | #3 without repair | Repair-free baseline. Constrain the start to ≥ 4 |
| `depth_block8_replaceme_self` | #3 (partly) | Make sure selection is done *after* the LS fit (Su et al.); ReplaceMe's own cosine pick is 11 to 189% worse |
| `depth_greedy8_self` (protect 0 to 3, 34 to 35) | #4 | Matches. Consider also protecting 30 |
| `width_minitron8192_self` | #1 without LS | Good ablation of compensation |
| `width_minitron8192_ls_self` | #1 | Primary candidate. Verify sink channels are kept |
| `width_minitron8192_wiki` | calibration ablation | Expected to lose clearly (RESP, Bandari) |
| `hybrid_block4_minitron9472_ls_self` | #2 | Matches. Budget 19.8% |

**Gaps:**
1. **No recovery stage.** Every literature ranking that matters for GSM8K is post-recovery, and rankings flip. Add the identical self-distillation LoRA probe (300 to 500 steps) to the top 3 to 4 TF results, then run a full recovery on the winner.
2. No OBS/SlimGPT width variant (#5).
3. No later-block or reverse-order depth reference under recovery (does mid-network 16 to 23 hurt arithmetic?).
4. Metrics: add a parsable-final-answer / ramble rate and dev-set CoT NLL. Use a larger GSM8K-train-derived dev set; 50 questions gives about ±7 pts of noise **[est]**.
5. Measure bs=1 llama.cpp tok/s for each artifact (speed is the main argument for depth).
6. Check GGUF conversion and quantisation (Q4_K_M) for each artifact.

## 10. Limitations

- Almost all GSM8K evidence is from 7 to 8B models or 0.5B. No paper reports Qwen2.5-3B pruning plus GSM8K recovery.
- Several sources were read only as abstracts or snippets: Demystifying, ReCal, SHIFT-LLM, Ghosted Layers, Gromov's Qwen "~20% cliff", the super-weight replication. The SimDiff Qwen2.5-3B rows look duplicated from the 1.5B rows; do not cite them.
- RESP/NIRVANA "sparsity" excludes embeddings, so it is not the same as our percentage of total params.
- All T4 timings and throughput numbers are estimates to be measured. The `llama` and `deci` GGUF re-export routes are code-read only.
- Our local sink and ablation probes used one or two prompts with greedy decoding. The 88% baseline is on our own 50-question set; compare *retention* ratios with the literature, not absolute numbers.
