# Structured pruning vs. math/reasoning, and recovery training

> **Research notes written on 22 Nov 2026, before any recovery training.** They are the source material for `reports/LLM structured pruning strategies.md`. Plans, recipes and "our current state" lines describe that date, not the final work. Final results are in the [README](../../README.md) and the [technical report](../../docs/technical_report.md).

Research notes, compiled 2026-11-22. Target: Qwen2.5-3B-Instruct, about 20% of params removed, free Colab T4 (16 GB, fp16 only), about one day of compute. Eval: GSM8K-style math, BBH logic subtasks, instruction following.

Our current state: layers 16 to 23 (8 of 36) removed. Held-out ppl went from 5.58 to 10.1, but GSM8K-style accuracy fell from 100% to 0% before any recovery. The model rambles and gives no final answer.

Legend: **[pre]** means before any recovery training. **[post]** means after recovery (LoRA/SFT/KD/CPT). **[est]** marks my own estimate, not a paper result. Unless noted, sources were read via arXiv HTML or abstract pages. For several 2026 papers only the abstract was read; they are marked (abstract only).

---

## 0. TL;DR for our project

1. **Our 0% is expected, not a bug.** Removing a contiguous 20 to 25% of layers drives GSM8K to about 0 [pre] in several 7 to 8B studies, while perplexity and MMLU barely move. Examples:
   - Llama-3.1-8B-Instruct with 8 of 32 blocks removed: GSM8K 75.6 → **0.00** [pre].
   - Qwen2.5-7B-Instruct with 7 of 28 layers removed: about 2% [pre].
   - Qwen2.5-0.5B under ShortGPT at only 10% pruning: GSM8K **0.2** [pre].
2. **Qwen is the most fragile family for depth pruning.** Gromov et al. found the Qwen family's MMLU cliff at about 20% of layers removed, the earliest of all families tested. We removed 22% (8/36).
3. **Perplexity picked our block, but perplexity is the wrong selector for math.** Removing *middle* layers specifically damages arithmetic: first-answer-token accuracy on single-digit problems drops (Shrestha et al. 2026). Our block 16 to 23 is mid-network.
4. **Recovery is partial at best.** Best published GSM8K numbers after recovery from about 25% depth pruning:

   | Setup | GSM8K [post] | Baseline | Retention |
   |---|---|---|---|
   | Llama-3.1-8B-It, 8 blocks, self-data distillation | 57.7 | 75.6 | about 76% |
   | Qwen2.5-7B-It, 7 layers, GSM8K-only full recovery | 65.2 | 89.4 | about 73% |
   | Qwen2.5-7B-It, BI + self-generated SFT | n/a | n/a | about 33% |
   | Qwen2.5-7B-It, + RLVR | n/a | n/a | about 42% |

   Plain SFT on ground-truth data is much worse: 29.6 vs 57.7 for self-distillation in the same Llama setup.
5. **Best cheap recovery for math is sequence-level self-distillation.** Have the *unpruned* model answer the training prompts, ideally keeping only correct answers, then LoRA-SFT the pruned model on those answers. This consistently beats SFT on human or other-model ground truth, and beats generic-text healing (C4/CPT), which fixes perplexity but not GSM8K.
6. **The ranking of pruning choices can change after healing, and ranking on perplexity or classification does not predict generative or math ranking.** Before committing, run a short recovery probe on 2 to 3 candidate layer sets and compare them on GSM8K (Minitron: rankings settle after about 300 to 400 steps).
7. **Calibration data for picking layers or channels should be reasoning data, ideally the dense model's own GSM8K-train solutions, not wikitext/C4.** Large effects are reported (C4 → under 10% vs self-generated → 92.7% GSM8K at 30% sparsity on Qwen3-8B [pre]). About 128 to 500 samples is enough.
8. **Realistic expectation [est]:** with about 4 to 6 GPU-hours of LoRA self-distillation on the T4, GSM8K plausibly recovers to about 35 to 70% of dense accuracy for a 22%-depth-pruned 3B Qwen. Getting close to 100% probably needs (a) fewer layers removed plus some width pruning, or (b) a better-chosen layer set, not just more training.

---

## 1. Perplexity and MMLU are poor proxies for reasoning under pruning

| Source (date) | Model(s) | Finding | Pre/Post |
|---|---|---|---|
| Gromov et al., *Unreasonable Ineffectiveness of the Deeper Layers* (arXiv 2403.17887, Mar 2024; ICLR 2025) | Llama-2, Qwen, Mistral, Phi | MMLU flat until a sharp cliff: Llama-2 45 to 55% of layers, Mistral-7B 35%, Phi-2 25%, **Qwen about 20%**. GSM8K (tested on Llama-2-70B) shows immediate degradation with any pruning. Healing (QLoRA on C4) "significantly restores" C4 loss and moves the MMLU cliff only slightly. Authors call Qwen "strange", with high-similarity "islands" in shallow blocks. | mostly post (C4-healed) |
| Jaiswal et al., LLM-KICK, *Compressing LLMs: The Truth is Rarely Pure and Never Simple* (arXiv 2310.01382, Oct 2023; ICLR 2024) | Vicuna/Llama | Perplexity "fail[s] to capture subtle change in their true capabilities." Pruning degrades knowledge-intensive tasks at only 25 to 30% sparsity. N:M fails. Quantization holds up better. | pre |
| Sreenivas et al., *LLM Pruning and Distillation in Practice: The Minitron Approach* (arXiv 2408.11796, Aug 2024) | Llama-3.1-8B → 4B | After 94B-token KD, base models: MMLU 65.3 → 58.7 (depth) / 60.5 (width), but **GSM8K 48.6 → 16.8 (depth)** / 41.2 (width). | post (KD) |
| UniComp (arXiv 2602.09130, Feb 2026) | Llama-3.1-8B, Qwen2.5-7B | MMLU near baseline for Minitron-Depth (60.87 vs 61.38), but **GSM8K 76.8 → 29.95** and MATH-500 30.2 → 5.6. Ordering of losses: multi-step reasoning (largest), then multilingual, then instruction following (IFBench 28.3 → 14.0). Knowledge MCQ is most robust ("knowledge bias"). | post (KD), pre for SparseGPT/Wanda |
| Shrestha et al., *On the Limits of Layer Pruning for Generative Reasoning* (arXiv 2602.01997, v4 Aug 2026) | Gemma2-2B, Llama-3.1-8B, Qwen2.5-7B, Mistral-7B | 25% layer pruning plus recovery keeps about 80 to 90% on classification but often under 65% on generative tasks. Qwen BI + self-generated SFT: classification 0.805 retention vs **GSM8K 0.329**. Mechanisms: arithmetic loss when middle layers are removed (first-token logprob drops even without generation), plus syntax errors in code. Degeneration (repetition) alone does **not** explain the failures. | post |
| *When Fewer Layers Break More Chains* (arXiv 2510.22228, Oct 2025, v2 Jul 2026) | Qwen3-8B, s1.1-7B (Qwen2.5-7B base) | Removing 1 to 2 layers barely affects MMLU but collapses AIME and test-time scaling. Loop fraction 0.1 → 1.0 with 2 layers removed. SFT (LoRA or full, 1k to 10k long-CoT samples) does **not** restore it. It removes verbatim loops but logical loops remain. | pre and post |
| *Demystifying When Pruning Works via Representation Hierarchies* (arXiv 2603.24652, Mar 2026) (abstract only) | n/a | Embeddings and logits are robust to pruning perturbations. The logit → softmax step amplifies the deviations and they **accumulate over generation steps**. So pruned models do fine on MCQ/retrieval but fail at generation. | theory |
| Thangarasa et al., *Self-Data Distillation for Recovering Quality in Pruned LLMs* (arXiv 2410.09982, Oct 2024; NeurIPS 2024 workshop) | Llama-3.1-8B-It | 6 of 32 blocks removed [pre]: OpenLLM-v1 average still 74.7% of baseline, but **GSM8K 75.59 → 1.29**. With 8 blocks: **0.00**. | pre |
| COMPACT (arXiv 2509.06836, Sep 2025) | Qwen2.5-0.5B | "GSM8K accuracy collapses for all baselines at only a 10% pruning ratio": ShortGPT 0.2, LaCo 0.4, SliceGPT 0.0 (dense 34.9). | pre |

**Why math goes first** (synthesis of the above):
- (a) Errors compound over long autoregressive generation. One wrong token in a chain ruins the final answer, whereas MCQ needs only one stable argmax.
- (b) Arithmetic computation appears to live in middle layers. Removing them hurts digit prediction even for one-token answers (Shrestha et al.).
- (c) Long-CoT behaviors (verification, backtracking, stopping) are fragile and distributed across many layers (2510.22228).
- (d) Format and termination break: the model rambles and never emits a final answer. This matches our observation, and the same paper finds rambling and loop rates jump after pruning.
- (e) Perplexity is averaged over mostly "easy" tokens, so it hides damage at the few high-stakes reasoning tokens. ReCal (arXiv 2610.11332, Oct 2026, abstract only) explicitly targets "heavily affected tokens".

**Implication for us:** never select or evaluate pruning by wikitext perplexity alone. Add a cheap GSM8K-proxy metric to layer selection, for example teacher-forced loss or answer-token accuracy on held-out GSM8K-*train* solutions, or a short greedy-decode accuracy on about 100 train items.

---

## 2. Calibration data for importance scoring

| Source (date) | Setting | Finding |
|---|---|---|
| Bandari et al., *Is C4 Dataset Optimal for Pruning?* (arXiv 2410.07461, EMNLP 2024) | Llama-2-Chat-7B / Llama-7B, unstructured (Wanda/SparseGPT) | C4 is robust but not optimal; the Pile was better. **Arithmetic datasets used as calibration match or beat pretraining data.** In-context-learning-formatted calibration helps across all task types. ICL + chain-of-thought calibration helps **only arithmetic** tasks (GSM8K/SVAMP/MAWPS). |
| Williams & Aletras, *On the Impact of Calibration Data in PTQ and Pruning* (arXiv 2311.09755, ACL 2024) | various | Downstream performance varies substantially with the calibration set. |
| Williams, Chrysostomou & Aletras, *Self-calibration for LM Quantization and Pruning* (arXiv 2410.17170, NAACL 2025) | various | Model-generated (synthetic) calibration text is consistently competitive and often beats real data. |
| Ji et al., *Beware of Calibration Data for Pruning LLMs* (arXiv 2410.17711, ICLR 2025) | DCLM-7B, Llama-2/3, unstructured and semi-structured | Calibration data matters **more than the choice of advanced pruning method** at high sparsity. Data closer to the pretraining distribution is better (DCLM > C4 > SlimPajama > Wikipedia). Sample count 64 to 2048 changes the mean by only 0.1 to 0.2% (plateau around 128) but lowers variance. Self-generated synthetic data gives up to +2.7 points at 60% sparsity. A short prefix (1 to 4 tokens) works best, and filtering out the 10 to 20% highest-perplexity generations helps a little. |
| RESP, *Think Before You Prune: Self-Reflective Structured Pruning for Reasoning LMs* (arXiv 2512.02185, Dec 2025) | **Qwen3-8B, structured** (dense GSM8K 96.74) | C4 calibration: GSM8K **under 10% at 30% sparsity for all methods** [pre]. Task (GSM8K) calibration helps at 20%. Self-generated reasoning traces (500 train prompts, temp 0.6, up to 2048 decode tokens, **loss on decoded tokens only, prompt masked**): GSM8K **95.5 / 92.7 / 65.1%** at 20/30/40% sparsity vs GISP **90.5 / 79.7 / 14.4%** [pre]. Regenerating traces from the partly pruned model at 40% sparsity raised GSM8K 65.1 → 83.2. Gradient-based criteria benefit far more from task calibration than OBS/reconstruction-based ones. |
| *Think Before You Prune: Selective Self-Generated Calibration for Pruning LRMs* (arXiv 2511.18864, Nov 2025) | R1-Distill-Qwen-7B, R1-Distill-Llama-8B; unstructured 50% | MATH500 for Qwen-7B (dense 92.3), SparseGPT: C4 78.3 → math data 86.7 → self-generated 89.0 → selected self-generated 89.9 [pre]. Harder problems and **medium-length** traces calibrate best. Correct traces beat incorrect ones (but incorrect still help). Traces from a *stronger* model (Qwen3-14B) were worse than self-generated. Used 128 sequences × 16k tokens. |
| UniComp (arXiv 2602.09130, Feb 2026) | Llama-3.1-8B | Reasoning calibration set (MATH + GSM8K + ARC-c) raised SparseGPT-pruned GSM8K **36.9 → 55%** [pre]. No gain for quantization. |
| Kim et al., Shortened LLaMA (arXiv 2402.02834, v2 Jun 2024) | Llama-7B, depth | For PPL-based *block* selection, **10 BookCorpus samples × 128 tokens** was enough: results stable from 10 to 1,000 samples. Taylor+ is less stable. |
| Lu et al., *Reassessing Layer Pruning* (arXiv 2411.15558, Nov 2024; ICLR 2026) | Llama-3.1-8B | Layer-metric stability across 1 to 50 calibration samples is poor for BI and Taylor (wikitext ppl swings 43 to 60). Stability should itself be a selection criterion. |
| Minitron (arXiv 2407.14679, Jul 2024) | Nemotron-15B | 1,024 samples, forward-only activation importance. |

**Takeaways for our block and channel selection:**
- Calibration set: about 128 to 500 GSM8K-*train* prompts paired with the **dense Qwen2.5-3B-Instruct's own chat-formatted solutions** (keep the correct ones). Mix in some BBH-*style* logic and instruction prompts from *non-eval* sources. Sequence length 512 to 1024 covers GSM8K CoT.
- Score with loss on response tokens only (prompt masked).
- Compare candidate layer blocks by that loss and by a 100-item greedy-decode accuracy on held-out *train* items, not by wikitext perplexity.
- If doing iterative removal (one layer at a time), regenerate or refresh traces partway (RESP). Shrestha et al. found task-driven iterative greedy removal gave the best Qwen GSM8K retention after recovery (0.581 vs 0.329 for BI).

---

## 3. Does the ranking of pruning criteria change after healing?

**Yes, often. And the ranking also depends on whether you measure classification or generation.**

| Source | Before healing / on classification | After healing / on generation |
|---|---|---|
| Minitron (2407.14679) | Depth-pruned candidates look competitive zero-shot. | After retraining, width beats depth (LM loss 2.049 width vs 2.155 depth). Candidate-architecture rankings **flip around 200 steps** and stabilize after about 300 to 400 steps (about 1.8B tokens). Recommendation: lightly retrain every candidate before choosing. |
| Minitron-Llama-3.1 (2408.11796) | Removing the 16 layers with lowest per-layer LM-loss impact gives the best LM loss. | Downstream, that non-contiguous choice is worse. A **contiguous block (16 to 31)** gives Winogrande 0.595 vs 0.50. Choose depth pruning by downstream accuracy, not LM loss. This matches our result: contiguous 16 to 23 beat BI on ppl (10.1 vs 18.5). |
| Kim et al., Shortened LLaMA (2402.02834) | n/a | After LoRA, Llama-7B at 20%: Taylor+ has better accuracy (63.5 vs 61.9) but worse ppl (20.2 vs 17.7) than PPL-criterion. At 35% the accuracy gap shrinks to 0.2. Under aggressive pruning, PPL-criterion plus continued pretraining is the robust choice. LoRA collapses at 80% (ppl 1002) while CPT keeps 20.5. |
| Lu et al. (2411.15558) | n/a | After LoRA (25% pruned), average accuracy over 8 mostly classification tasks: **reverse-order (drop last layers) best on 3 of 4 models**. Llama-3.1-8B-It: reverse 0.527 vs Taylor 0.480, PPL 0.477, BI 0.408, random 0.311. On Gemma2-2B, Taylor (0.507) edged out reverse (0.503). |
| Shrestha et al. (2602.01997) | Reverse-order is competitive with BI on *classification*. | On *generative* tasks after recovery, **BI beats reverse-order**: Llama 0.634 vs 0.366; Qwen 7 layers 0.468 vs 0.263. At only 2 layers on Qwen, reverse is best (0.904 vs BI 0.796). For Qwen GSM8K, iterative greedy beats both (0.581). "Classification rankings do not reliably predict generative performance." |
| Gromov et al. (2403.17887) | Similarity (angular distance) block selection beats naive deepest-first before healing. | After QLoRA healing, **simple deepest-first nearly matches** similarity-informed pruning (on QA/MMLU). |
| Siddiqui et al., *A deeper look at depth pruning of LLMs* (arXiv 2407.16286, Jul 2024) (abstract only) | Adaptive metrics (e.g., Shapley) trade off performance *between tasks*. Self-attention is more prunable than MLP: 33% of attention sublayers removed in Mistral-7B with no MMLU loss. | Simple additive-bias or low-rank linear stand-ins for removed blocks give up to +5% MMLU. |
| ReCal (arXiv 2610.11332, Oct 2026) (abstract only) | n/a | Reweighting calibration toward tokens the pruned model gets wrong improves post-on-policy-distillation math (up to +16.7 points AIME). Choose structure with the *recovery* stage in mind. |

**Practical consequence:** our pre-healing ranking (contiguous 16 to 23 > BI) is not guaranteed to hold after healing. Middle-layer removal is specifically bad for arithmetic (Shrestha et al.), so it is worth comparing 2 to 3 candidate sets after a short identical recovery run (e.g., 300 to 500 steps each, [est] 30 to 45 min each on a T4):
- (i) 16 to 23 (current)
- (ii) a later contiguous block, e.g. 24 to 31 or 26 to 33 (keeping the last 2 to 3 layers)
- (iii) a GSM8K-loss-greedy set (iterative one-layer removal scored on self-generated GSM8K-train traces)

---

## 4. Recovery methods and their effect on reasoning

### 4.1 Numbers

**Self-data distillation (SDD) vs SFT** (Thangarasa et al. 2410.09982). Llama-3.1-8B-It, contiguous angular-distance block removal, LoRA r=8, lr 1e-4, 5 epochs, batch 64. GSM8K 5-shot, dense 75.59:

| Blocks removed | No FT [pre] | SFT on OpenMathInstruct ground truth [post] | Self-data distillation [post] |
|---|---|---|---|
| 2 | 67.39 | 44.95 | 69.97 |
| 4 | 56.18 | 44.35 | 69.44 |
| 6 | 1.29 | 43.82 | 66.64 |
| **8** | **0.00** | **29.64** | **57.70** |
| 10 | 0.00 | 15.39 | 44.58 |

- SFT on external ground truth actively *hurts* when pruning is mild (67.4 → 45.0 at 2 blocks), because of distribution shift.
- OpenLLM-v1 average at 6 blocks: SFT 81.7% vs SDD 91.2% retention.
- Bigger self-distilled sets help (50k OpenMathInstruct was best).
- SLERP-merging a math-SDD model with an Alpaca-SDD model adds about 1.4 points (93.3% vs 91.9%).

**Self-generated responses (SGR) vs open SFT data** (Shrestha et al. 2602.01997). QLoRA NF4, lr 2e-4, batch 8, seq 8192.
- Qwen2.5-7B-It GSM8K retention:
  - Reverse + Alpaca 0.012
  - BI + Alpaca 0.097
  - BI + Dolci 0.270
  - BI + self-generated Dolci 0.329
  - **Iterative + self-generated Dolci 0.581**
  - BI + self-generated + **RLVR on GSM8K 0.418** (Mistral: 0.395 → 0.61)
- Task-aligned "favorable" setting (GSM8K calibration, GSM8K-train SFT with 8 responses per item, about 2 epochs): Qwen 2.1% → **65.2%** (dense 89.4); Llama 0.9 → 51.5 (dense 79.3).
- QLoRA ≈ LoRA ≈ full fine-tune for a 7-layer-pruned Qwen.
- Even Minitron-4B-Depth (about 380 to 400B tokens of KD) has single-digit arithmetic at 13% vs 58% for the teacher. More tokens did not fix arithmetic.

**Minitron KD** (2407.14679, 2408.11796):
- Logit forward-KL alone is best. Adding cross-entropy does not help. Reverse KL, MSE and cosine are worse.
- Intermediate-state losses help only when depth is cut a lot.
- KD beats conventional training at iso-compute: 4B MMLU 42.45 (KD from 8B) vs 24.57 (conventional LM loss).
- Budgets: 94B tokens for Llama-3.1-Minitron-4B; about 1.8B tokens is enough for candidate ranking.
- Instruct versions after alignment: GSM8K 0-shot 71.1 (depth) / 79.8 (width) vs 83.8 teacher; IFEval 66.8 (depth) / 79.5 (width) vs 80.4.

**Kim et al.** (2402.02834): LoRA on 50k refined Alpaca (r=8, lr 1e-4, 2 epochs, about 2 h on one GPU for a 7B) is fine at about 20% pruning. Continued pretraining on SlimPajama (37B to 271B tokens, 8×H100) is far better at 45%+: Vicuna-7B at 45% scores 57.1 vs 47.0 average accuracy for LoRA.

**Lu et al.** (2411.15558), Llama-3.1-8B-It at 25% reverse-order, Alpaca:
- Partial-layer fine-tuning (lm_head + last 3 layers, full params) gets 0.581, beating LoRA (0.527) and QLoRA (0.517), and is faster (7,931 s vs 10,440 s on 2×A100).
- Dolly-15k (0.598) > Alpaca-cleaned (0.581) >> MMLU-train (0.417).
- Caveat: they pruned the *last* layers, so the "last layers" were adjacent to the cut. Gemma2-2B was excluded because of **tied embeddings**. **Qwen2.5-3B also has `tie_word_embeddings: true`.**

**COMPACT** (2509.06836), Qwen2.5-0.5B at 35%: GSM8K 0.5 [pre] → 11.3 with SDD vs **0.0 with continued pretraining** [post]. Generic-text CPT does not bring back math.

**Long-CoT** (2510.22228): LoRA r=16 or full FT on 1k to 10k reasoning traces cut verbatim loops but did not restore test-time scaling. Full FT > LoRA and 10k > 1k, but the gap remained large.

**Small Qwen2.5 depth vs width with KD recovery** (*From Large to Super-Tiny*, arXiv 2504.13471, v3 May 2025). Qwen2.5-0.5B-It → 0.4B, KD from Qwen2.5-7B-It on Infinity-Instruct-7M, 2 epochs, packed 7,168-token sequences [post]:
- Average retention: width 90.5%, depth 78.4%.
- GSM8K: dense 45.11; width 48.60 (20%) / 44.35 (30%); depth 37.68 (20%) / **5.61 (30%)**.

**Training-free stand-ins for removed blocks:**
- ReplaceMe (arXiv 2505.02819, NeurIPS 2025) fits one linear map from calibration activations and folds it into the network. About 90% retention at 25% pruning "without any healing", on mostly classification benchmarks; GSM8K not verified.
- Siddiqui et al. report low-rank or bias stand-ins.
- LLM-Streamline (arXiv 2403.19135) trains a lightweight replacement network.

These are cheap initializations before LoRA. Unverified for math.

### 4.2 What this means

- **Ranking of recovery methods for math** (consistent across sources): on-policy / self-generated distillation (± RLVR) > logit KD (when affordable) ≈ self-data distillation > SFT on external CoT ground truth >> generic-text healing (C4/CPT) for GSM8K.
- Generic-text healing is what fixes perplexity, and it is what we would get "for free". It will not fix GSM8K (COMPACT: CPT → 0.0).
- **LoRA vs full vs partial:**
  - At about 20 to 25% depth pruning: LoRA ≈ QLoRA ≈ full fine-tune for SGR recovery (Shrestha), and partial-layer full FT can beat LoRA on classification (Lu).
  - For long-CoT: full FT > LoRA (2510.22228).
  - Under severe pruning: CPT/KD at billions of tokens is needed (Kim, Minitron). That is out of our budget.
- **Data sizes reported:**
  - 8k to 50k samples (SDD)
  - 50k Alpaca (Kim)
  - 15k Dolly / 50k Alpaca, about 13 to 15M tokens (Lu)
  - about 50k to 90k (Shrestha)
  - 1k to 10k long-CoT (2510.22228)
  - versus 1.8B to 400B tokens for KD/CPT (Minitron, Kim)

  On a T4 we are in the **2 to 30M token** regime ([est] in §5), so we are firmly in "SFT/self-distillation with LoRA" territory.

---

## 5. Practical recipe for Qwen2.5-3B-Instruct on one T4

### Model facts (from `config.json`)

- hidden 2048, intermediate 11008, 36 layers, 16 query heads / 2 KV heads, vocab 151,936
- **tied embeddings**; native dtype bf16

[est] Parameter arithmetic:
- About 77.1M params per decoder layer (attention about 9.4M, MLP about 67.6M) and 311M for embeddings, about 3.09B total.
- Removing 8 layers drops about 617M params, which is **20.0%**. That leaves about 2.47B params, about 4.9 GB in fp16.
- So **plain fp16 LoRA fits on a T4 without 4-bit quantization.** QLoRA is optional. Lu et al. measured QLoRA about 1.65× *slower* than LoRA.

### Step 0: decontamination rules (do before anything else)

- **Never** use GSM8K test (1,319 items) for calibration, layer selection, SFT, or hyperparameter tuning. Carve a dev set (e.g., 200 to 300 items) out of GSM8K **train**.
- BBH has no train split. Do not generate calibration or SFT data from the BBH subtasks you evaluate on. If you want logic data, use other sources, or hold out disjoint BBH subtasks and say so. Same for ARC: only the ARC *train* split.
- MetaMathQA (395k, MIT) is augmented only from GSM8K/MATH *train* ("None of the augmented data is from the testing set"). Rephrasings can still be near-duplicates of test items, so run an n-gram overlap check.
- OpenMathInstruct-2 (about 14M pairs from about 600k questions, CC-BY-4.0) is seeded on GSM8K/MATH train and decontaminated against the test sets (lm-sys pipeline plus manual check).
- Before training, run a 13-gram (or 8-gram) overlap check between all training/calibration text and the eval sets.
- Check whether our existing calibration set for layer selection touched any eval items.

### Step 1: re-check layer choice with reasoning calibration (about 1 to 2 h)

- Calibration: 128 to 500 GSM8K-train prompts, dense-model chat-formatted solutions, loss on response tokens only (§2).
- Compare 16 to 23 against a later contiguous block and a greedy GSM8K-loss set, using:
  - (a) response-token loss
  - (b) greedy-decode accuracy on about 100 dev items after (c) a short identical LoRA probe of about 300 to 500 steps (§3)
- Optional: initialize the "seam" with a ReplaceMe-style least-squares linear map. It is 2048×2048, fit from layer-15 output to layer-23 output on calibration activations, then folded into an adjacent linear. It costs minutes. Its benefit for math is unverified, so A/B it.

### Step 2: build the recovery set by self-distillation (about 1 to 2 h generation [est])

- Prompts:
  - All 7,473 GSM8K-train questions (minus dev)
  - Optionally 10 to 30k MetaMathQA or OpenMathInstruct-2 GSM8K-derived questions
  - Plus 5 to 15k general instruction prompts (Dolly-15k / Alpaca-cleaned / a Dolci-style mix) to protect instruction following
  - Plus some non-eval logic prompts
- Responses: generated by the **unpruned Qwen2.5-3B-Instruct** in its own chat template, greedy or temp 0.6 to 0.7. For math, keep only responses whose final answer matches the ground truth (rejection sampling). Optionally take 2 to 4 samples per question (Shrestha used 8 responses per item in the task-aligned run).
- Why self-generated: it gives the matching style and termination (fixes "rambles, no final answer"), avoids the distribution-shift penalty of ground-truth SFT (§4.1), and is the best-supported cheap method.
- Throughput [est]: GSM8K CoT about 200 to 300 tokens per answer, so 7.5k answers is about 2M tokens. With vLLM (supports T4 in fp16) and batched decoding, this is plausibly 20 to 60 min. Plain HF `generate` is several times slower. Measure first.

### Step 3: LoRA SFT on the pruned model (about 4 to 6 h)

Settings are a synthesis of the cited papers' settings, adjusted for a T4 [est]:
- LoRA on all linear projections (q, k, v, o, gate, up, down)
- r = 16 to 64, alpha = r to 2r, dropout 0.05
- lr 1e-4 to 2e-4, cosine schedule, 3% warmup, 2 to 3 epochs over the math portion
- Effective batch 32 to 64 (micro-batch 4 to 8 × grad accumulation)
- max_seq_len 512 to 1024 with packing, or length-grouped batching
- Gradient checkpointing on
- Loss on response tokens only
- Make sure each target ends with the EOS / `<|im_end|>` token, so the model learns to stop

Variants worth a single A/B:
- (a) **Partial-layer full FT** of the layers adjacent to the cut (e.g., layers 14 to 15 and the new 16 to 17), instead of or on top of LoRA. Analogous to Lu et al.'s "last layers next to the cut". About 77M params per layer × 16 bytes for fp32 master weights plus Adam is about 1.2 GB per layer, which is feasible. Do **not** train the tied embedding/lm_head (311M params plus Adam is about 5 GB, and it changes the input embeddings too).
- (b) Train separate math and general LoRAs and SLERP/linear-merge them, as in SDD.

**fp16 on T4:**
- Qwen2.5 was trained in bf16, and fp16 can overflow to inf/NaN.
- Our fp16 inference already works (baseline 88%), but for training:
  - use fp16 autocast with **fp32 trainable LoRA params** and dynamic loss scaling
  - keep RMSNorm computations in fp32
  - if NaNs appear, try `attn_implementation="eager"` and a lower lr
  - watch grad-scaler skip counts
- Community reports only; I found no Qwen2.5-specific T4 study.

**Throughput [est]:**
- LoRA training is about 4 to 6 × 2.47B ≈ 10 to 15 GFLOP per token (with checkpointing).
- T4 fp16 tensor peak is 65 TFLOPS. Assuming about 15 to 25% sustained utilization gives about **700 to 1,600 tokens/s**.
- 5 h is then about 13 to 29M tokens, i.e. about 3 to 8 epochs over a 4-5M-token mix.
- Benchmark the first 50 steps and size the dataset from that.

### Step 4 (optional, if time remains): logit KD

- Teacher (3.09B fp16, about 6.2 GB) plus student (about 4.9 GB) fits on 16 GB only with micro-batch 1 to 2 and short sequences.
- Full-vocab logits are about 151,936 × seq × 4 bytes per sequence: about 311 MB at 512 tokens in fp32.
- Cheaper: precompute and store the teacher's **top-k (e.g., 20 to 50) logits** on the SFT data, and use forward KL on those plus CE. Minitron's finding: forward KL on logits is best.
- On-policy distillation (student samples, teacher scores, reverse KL; GKD, ReCal) and RLVR/GRPO on GSM8K-train give further gains in the literature (Shrestha: +0.09 to +0.21 retention). But they are generation-bound and probably too slow on a T4 within a day [est].

### Step 5: evaluate

- Use the same eval harness as baseline (512-token limit, answer-format hints).
- Report pre- and post-recovery numbers side by side, for GSM8K, BBH subtasks, instruction-following, and perplexity.
- Also track the ramble/termination rate (fraction of outputs with a parsable final answer before the token limit). Pruning failures show up there first (2510.22228).

### If results plateau far below target

The literature points to **changing the structure rather than training longer**:
- Remove fewer layers (e.g., 4 to 5) and make up the rest of the 20% with MLP-width pruning. Minitron and the Super-Tiny paper both find width far better for GSM8K after recovery.
- For reference [est]: cutting the MLP intermediate size about 25% (11008 → about 8200) across all 36 layers alone removes about 20% of params.
- Trade-off: depth pruning gives larger batch-1 latency gains (Kim et al.).

---

## 6. Qwen-specific evidence (2024 to 2026)

| Source | Qwen model | Result |
|---|---|---|
| Gromov et al. 2024 | Qwen 7B/14B (Qwen1) | Earliest MMLU collapse of all families, at about 20% of layers. Healing gives only modest help. |
| Lu et al. 2024 | Qwen1.5-7B, 25% | After LoRA: reverse-order 0.504 vs PPL 0.408, BI 0.419, Taylor 0.487 (dense 0.597). Partial-layer (lm_head + last 3) 0.545 > LoRA 0.504 > QLoRA 0.480. |
| Shrestha et al. 2026 | **Qwen2.5-7B-Instruct**, 7/28 layers | GSM8K retention after recovery: 0.27 (BI + Dolci SFT), 0.33 (BI + SGR), 0.42 (+RLVR), 0.58 (iterative + SGR). GSM8K-only recovery 2.1 → 65.2% (dense 89.4). With 2 layers removed, reverse-order is best for generation (0.904 average retention). |
| UniComp 2026 | Qwen2.5-7B | Low-Rank Clone KD (43% compression, about 20B tokens): GSM8K 86.7 → 64.3, MATH-500 75.6 → 15.8 [post]. |
| COMPACT 2025 | Qwen2.5-0.5B | Layer-pruning baselines (ShortGPT/LaCo) give GSM8K about 0 at 10% [pre]. SDD recovery helps (0.5 → 11.3 at 35%) while CPT does not. |
| Super-Tiny 2025 | Qwen2.5-0.5B-It | After KD: depth 20% GSM8K 37.7, 30% 5.6; width 20% 48.6 (dense 45.1). |
| RESP 2025 | Qwen3-8B, structured | Self-generated-trace calibration: GSM8K 92.7% at 30% structured sparsity [pre] vs under 10% with C4. |
| 2510.22228 | Qwen3-8B, s1.1-7B (Qwen2.5-7B-It base) | 1 to 2 layers removed collapse long-CoT. SFT doesn't restore it. |
| Selective self-generated calibration 2025 | R1-Distill-Qwen-7B (unstructured 50%) | Self-generated calibration gives MATH500 89.9 vs 78.3 for C4 [pre]. |

I found no paper reporting Qwen2.5-**3B** depth pruning plus GSM8K recovery. Interpolating from 0.5B and 7B results is the best available.

---

## 7. Open questions / caveats

- Most "post" numbers are on 7 to 8B models. Smaller models are usually *more* fragile under pruning (Gromov; Compact at 0.5B).
- Several 2026 sources were read as abstracts only (Demystifying 2603.24652, ReCal 2610.11332, OverRep 2609.06974, Self-Distillation-as-Recovery 2604.15794). Do not quote their numbers beyond what is here.
- Our "100% → 0%" baseline uses our own GSM8K-style set. Literature numbers are GSM8K test with 0/5/8-shot. Compare retention ratios, not absolutes.
- Throughput, generation-time and memory figures in §5 are estimates to be measured in the first run.

## Sources

- Gromov et al. 2024, https://arxiv.org/abs/2403.17887
- Jaiswal et al. (LLM-KICK) 2023, https://arxiv.org/abs/2310.01382
- Kim et al. (Shortened LLaMA) 2024, https://arxiv.org/abs/2402.02834
- Muralidharan et al. (Minitron) 2024, https://arxiv.org/abs/2407.14679
- Sreenivas et al. (Minitron approach) 2024, https://arxiv.org/abs/2408.11796
- Siddiqui et al. 2024, https://arxiv.org/abs/2407.16286
- Lu et al. (Reassessing Layer Pruning) 2024, https://arxiv.org/abs/2411.15558
- Thangarasa et al. (Self-Data Distillation) 2024, https://arxiv.org/abs/2410.09982
- Bandari et al. (Is C4 optimal?) 2024, https://arxiv.org/abs/2410.07461
- Williams & Aletras 2023/2024, https://arxiv.org/abs/2311.09755
- Williams et al. (Self-calibration) 2024, https://arxiv.org/abs/2410.17170
- Ji et al. (Beware of Calibration Data) 2024, https://arxiv.org/abs/2410.17711
- RESP 2025, https://arxiv.org/abs/2512.02185
- Selective Self-Generated Calibration 2025, https://arxiv.org/abs/2511.18864
- UniComp 2026, https://arxiv.org/abs/2602.09130
- Shrestha et al. (Limits of Layer Pruning) 2026, https://arxiv.org/abs/2602.01997
- When Fewer Layers Break More Chains 2025, https://arxiv.org/abs/2510.22228
- Demystifying When Pruning Works 2026, https://arxiv.org/abs/2603.24652
- COMPACT 2025, https://arxiv.org/abs/2509.06836
- From Large to Super-Tiny 2025, https://arxiv.org/abs/2504.13471
- ReplaceMe 2025, https://arxiv.org/abs/2505.02819
- LLM-Streamline 2024, https://arxiv.org/abs/2403.19135
- ReCal 2026, https://arxiv.org/abs/2610.11332
- OverRep 2026, https://arxiv.org/abs/2609.06974
- Width Pruning Dichotomy in Llama-3.2 2025, https://arxiv.org/abs/2512.22671 (width pruning: GSM8K/MMLU degrade, IFEval can improve)
- Qwen2.5-3B-Instruct config, https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/config.json
- MetaMathQA, https://huggingface.co/datasets/meta-math/MetaMathQA
- OpenMathInstruct-2, https://arxiv.org/abs/2410.01560
