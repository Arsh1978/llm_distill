# Qwen-specific pruning results and engineering constraints (Qwen2.5-3B-Instruct focus)

> **Research notes written on 22 Nov 2026, before any recovery training.** They are the source material for `reports/LLM structured pruning strategies.md`. Plans, recipes and "our current state" lines describe that date, not the final work. Final results are in the [README](../../README.md) and the [technical report](../../docs/technical_report.md).

Compiled 2026-11-22. Target: Qwen2.5-3B-Instruct (36 layers, hidden 2048, FFN 11008, 16 Q / 2 KV heads, head_dim 128, qkv bias, no o_proj bias, tied embeddings, RMSNorm, RoPE theta 1e6, vocab 151936).

Evidence labels used throughout:
- **[LOCAL-RUN]**: I executed it in this repo's `edge_env` (transformers 5.23.0, torch 2.15.0+cpu) against `models/qwen2.5-3b-instruct`.
- **[CODE-READ]**: read from the current source on GitHub (transformers `main`, llama.cpp `master`, both Nov 2026). Not executed.
- **[PAPER]** / **[CARD]** / **[BLOG]**: claimed by the source. Not reproduced.
- **[SNIPPET]**: seen only in a search-result snippet, not in the full text. Low confidence.
- **[ESTIMATE]**: my own arithmetic.

---

## 0. Key takeaways for this project

1. **In Qwen2.5-3B, Block Influence (BI) ranks the massive-activation layer (layer 2) as the most removable layer.** [LOCAL-RUN] Layer 2's MLP writes the attention-sink activation: on token 0 the residual stream at channel 318 jumps from 36 to about 2,560. BI averages over all tokens, so this one-token event barely registers, and layer 2 gets BI 0.040, the lowest in the model. The BI-v1 removal set in this repo (`results/pruning_info_bi_v1.json`: layers 2, 3, 19 to 23, 34) removes both layer 2 and layer 3, the layer that keeps amplifying the sink. That is a plausible contributor to the collapse to 10%. Removing layer 2 alone, or layers 2 and 3, still produced coherent greedy output on a GSM8K prompt, but the sink magnitude fell from 2,928 to 422 and then to 215. Published work on Qwen2.5-7B reports the same pattern: removing layer 2 causes sharp drops, incoherence and repetition (§2).
2. **Layers 0, 1 and 35 must never be removed.** [LOCAL-RUN + repo data] Layer 0 has BI 0.95. Ablating layer 1 alone raises perplexity by 1,690, and generation collapses into digit and garbage strings; layer 1 is where the sink first forms. Layer 35 has BI 0.47 and is the layer that cancels the massive activation before the final norm: the residual max drops from 2,160 to 116. Layers 30 and 35 also host secondary MLP spikes of about 2,000.
3. **Published Qwen layer pruning is brutal on GSM8K without heavy recovery.** On Qwen2.5-7B-Instruct, removing 7 of 28 layers with BI and then fine-tuning recovers only 27 to 42% of baseline GSM8K, and even ~94B tokens of Minitron-style distillation leaves the analogous Llama model at 49% retention [PAPER, NYU 2026]. ShortGPT, SliceGPT and one-shot pruning give 0 on GSM8K for Qwen2.5-7B even after RL recovery [PAPER, PTL 2026]. The only near-lossless Qwen2.5-7B result uses iterative prune-then-tune with 64 GPU-hours of recovery: 85.7 to 84.9 GSM8K at about 40% fewer parameters [PAPER, PTL].
4. **Hugging Face constraint [LOCAL-RUN]: stock `Qwen2ForCausalLM` needs every layer to have the same width.** `intermediate_size` must be an int, a list is rejected by the strict dataclass validation. `per_layer_config` exists in transformers 5.x, but Qwen2 modeling reads the global attribute and raises `AmbiguousGlobalPerLayerAttributeError`. Uniform Q-head pruning works if you add `head_dim: 128` to config.json. That key is accepted, round-trips through save/load, and the attention and rotary code read it.
5. **llama.cpp constraint [CODE-READ]: the `qwen2` GGUF architecture hard-codes the Q and O projections to `n_embd x n_embd`.** That means `n_head * head_dim` must equal `hidden_size`, so **pruning Q heads, or shrinking the hidden size while keeping the heads, breaks `qwen2` GGUF loading**. What converts cleanly as `qwen2`:
   - fewer layers;
   - a smaller *uniform* FFN width;
   - fewer KV heads.

   Per-layer widths exist in llama.cpp only for some architectures, notably `deci` (Nemotron-NAS) and `openelm`. `llama`, `qwen2` and `qwen3` use one global `n_ff`.
6. **The parameter budget for the 3B is almost all in the FFN.** [ESTIMATE, matches the repo's parameter counts exactly] Each layer has 77.08M parameters: FFN 67.63M (87.7%), attention 9.44M (12.2%). So at ~20% compression the realistic options are 8 fewer layers (−616.6M) or FFN width 11008 → 8192 (−623.4M). Q-head pruning 16 → 12 saves only about 75M (2.4%), and it is the dimension that breaks `qwen2` GGUF.
7. **fp16 on a T4 is numerically safe for Qwen2.5-3B.** [LOCAL-RUN] On a 512-token input in fp16, the maxima were 3,300 in the residual stream and 4,908 at the MLP intermediate, about 13x below the fp16 limit of 65,504, with no inf or NaN. This repo's T4 fp16 baseline (88%) agrees. Larger Qwens have larger peaks (7B ≈ 13k, 32B ≈ 31k) [PAPER], so headroom shrinks with model size.

---

## 1. Published results of pruning Qwen-family models (2024 to 2026)

| Source (date) | Model | Method / amount | Result | Label |
|---|---|---|---|---|
| Shrestha et al., *On the Limits of Layer Pruning for Generative Reasoning in LLMs*, arXiv 2602.01997 (v4, Aug 2026, NYU Abu Dhabi) | Qwen2.5-7B-Instruct (28 layers) | BI or "reverse-order" pruning at 25%, and BI removing 7 layers for GSM8K/RLVR. Recovery via SFT (Alpaca, Dolci), SGR (self-generated responses, QLoRA), full FT, and RLVR | **GSM8K retention (fraction of baseline):** Reverse+Alpaca 0.012, BI+Alpaca 0.097, BI+Dolci 0.270, SGR 0.329, SGR+RLVR 0.418. **Task-aligned full FT on self-generated GSM8K:** 89.4% → 2.1% after pruning → peak 65.2% after FT. For reference, Llama-3.1-Minitron-4B-Depth (~94B distillation tokens + SGR) reaches only 23.9% GSM8K (49.2% retention) | [PAPER] |
| Same paper, layer-level analysis | Qwen2.5-7B-Instruct | Single-layer removal | Early layers in Qwen "can be removed with minimal effect", **except** that removing **layer 2** coincides with a sharp drop and more repetition. Removing **layer 23** sharply increases parenthesis-matching errors. Removing deeper layers in Qwen causes frequent arithmetic failures. Layer 0 is skipped as always destructive | [PAPER] |
| Nepal et al., *Layer Importance for Mathematical Reasoning is Forged in Pre-Training and Invariant after Post-Training*, arXiv 2506.22638 (2025) | Qwen2.5-7B base / Instruct / R1-Distill-Qwen-7B / Open-Reasoner-Zero-7B; 1.5B and 3B Instruct in the appendix | Single-layer ablation, evaluated on GSM8K / MATH500 | For Qwen, "ablating the first layer breaks fluency". Qwen2.5-7B base has its biggest drop at **layer 2**, with incoherent output. **Layer 23** is the critical math layer: output stays coherent but makes arithmetic errors. Math accuracy collapses by 60 to 80% when critical layers are removed, versus 10 to 30% for TriviaQA. Critical layers stay **invariant** across instruct tuning, distillation and RL, and sit at "relatively similar positions" across 1.5B/3B/7B (indices not given in the text) | [PAPER] |
| Zhao et al., *Gradually Compacting LLMs for Reasoning Like a Boiling Frog* (PTL), arXiv 2602.04919 (Feb 2026) | Qwen2.5-7B | Iterative prune-tune loop: FFN-neuron (width) plus whole-layer (depth) pruning, ~40% fewer parameters, recovery by continual pre-training on CoT data or GRPO | **GSM8K 85.7 → 84.9**, MATH-500 61.0 → 61.2, Minerva 26.1 → 24.1, with 64 GPU-hours of recovery. **ShortGPT, SliceGPT and Prune-Once score 0 on all math benchmarks even after RL recovery.** CT-only gives GSM8K 70.9, and CT + RL-Zero gives 86.9. The authors note that Qwen's strong math makes recovery with open data hard | [PAPER] |
| Kwek & Yin, *COMPACT*, arXiv 2509.06836 (v3, Oct 2025; IJCAI 2026) | Qwen2.5-0.5B | Joint vocabulary trimming of rare tokens and FFN-channel pruning, training-free; standard architecture is kept | GSM8K 34.9 → 28.7 at 11% pruning (vocab 151936 → 99968, FFN 4864 → 4736), 26.3 at 20%, 0.5 at 37% (vocab 49536, FFN 3456). "GSM8K collapses for all baselines at only 10% pruning." Self-data distillation recovers GSM8K from 0.5 to 11.3 at 37% | [PAPER] |
| Shopkhoev et al., *ReplaceMe*, arXiv 2505.02819 (NeurIPS 2025) | Qwen2.5-7B-Instruct | Remove 7 contiguous layers and replace them with a linear map fitted on slim_orca calibration data, no training | ppl 7.92 and avg-acc 0.591 with the cosine/approx loss, versus ppl 10.60 and 0.580 with the original loss. The extracted text has no Qwen baseline numbers. The authors claim it consistently beats UIDL on Qwen2.5-7B | [PAPER] |
| NVIDIA blog, *Pruning and distilling LLMs using TensorRT Model Optimizer* (7 Oct 2025) | Qwen3-8B (36 layers) | Depth: 36 → 24 layers (~6B), with the layers chosen automatically from 1,024 calibration samples. Width: hidden 4096 → 3584 and FFN 12288 → 9216 (~6B). Distilled from Qwen3-8B on ~90B ClimbMix tokens, about 6K H100-hours | Depth-pruned 6B: **MMLU 72.5 vs Qwen3-4B's 70.0**, and 30% faster than the 4B (FP8, TRT-LLM). No width-variant results and no GSM8K reported. Base models only. Note that width pruning is generally more accurate while depth pruning gives more latency gain | [BLOG] |
| NVIDIA Megatron-Bridge docs (`modelopt/pruning`, v0.4 to 0.6) | Qwen3-8B → 6B example | Minitron NAS-style search | Defaults: 1,024 samples from nemotron-post-training-dataset-v2, at most 20% depth and at most 40% width per hyperparameter, top-10 candidates ranked by MMLU. Exports a HF checkpoint. "Knowledge Distillation is required to recover the performance." | [DOCS] |
| Kim et al., *Rethinking Layer Redundancy: Calibration Matters More Than Search*, arXiv 2604.24938 (v3, May 2026) | Qwen3-8B | Remove 7 or 9 blocks, comparing search algorithms and calibration sets, no fine-tuning | Zero-shot average 74.09 dense → 56 to 62 (M=7) and 52 to 60 (M=9). The calibration configuration matters more than the search algorithm, and perplexity is a weak proxy for reasoning. Search methods agree poorly on Qwen3 (0.36) | [PAPER] |
| Chen et al., *SimDiff*, arXiv 2604.19520 (Apr 2026) | Qwen2.5-0.5B / 1.5B / 3B | Depth pruning (8, 10 or 12 layers), compared against ShortGPT | Qwen2.5-3B with 12 layers removed: SimDiff 41.42 vs ShortGPT 37.26 average. **Caution:** the extracted 3B rows duplicate the 1.5B numbers exactly, which suggests a table-extraction or paper error. Verify before citing | [PAPER, low confidence] |
| Gromov et al., *The Unreasonable Ineffectiveness of the Deeper Layers*, arXiv 2403.17887 (2024) | Qwen (1.x) family | Prune deep blocks with angular distance, then QLoRA heal | The Qwen family shows a sharp MMLU transition to random at roughly 20% pruned. **GSM8K degrades immediately at any pruning level** | [SNIPPET] |
| ShortGPT (Men et al., ACL Findings 2025) | Llama2 / Baichuan2 (not Qwen) | BI pruning at 25% | GSM8K and generative tasks fall off sharply, which motivated ShortGPT-gen | [PAPER, via snippet] |

### Hugging Face releases and pruned checkpoints (Nov 2026)
- **No official Qwen-team pruned checkpoints exist, and I found no NVIDIA/AMD/Intel-released pruned Qwen2.5 checkpoints.** NVIDIA publishes only *recipes* for Qwen3 (above). [Search, HF API]
- From an HF API search for "qwen2.5 pruned" (90 hits, all with few downloads and almost no model cards):
  - `StreetMath/Qwen2.5-3B-pruned-9-Layers` (no card, ~2B params, F16).
  - `friendshipkim/Qwen2.5-14B-Instruct-pruned-h1664-i6656-…`: uniform **width** pruning of hidden and intermediate size, plain `Qwen2ForCausalLM`, transformers 4.46.3. It shows hidden and FFN width pruning stays loadable as stock Qwen2.
  - `layerfuse/qwen2.5-7b-laco-pruned-*`: LaCo layer merging to 14 to 24 layers.
  - `paloalma/Qwen-2.5-72B-Instruct-Pruned`: mergekit passthrough with `layer_range [0,49]` and `[59,79]`. The end is exclusive, so this drops layers 49 to 58 **and the final layer 79**, which is a probable bug.
  - `ra225/Qwen2.5-7B-pruned-{50..90}p-rmsnorm-finetuned`.
  - Several Russian/coding vocab- or layer-trimmed 0.5B models.
  - `TheGardener/MLP-Embedding-Block-pruned-Qwen2.5-0.28B`.

  None reports a usable GSM8K result. Treat them only as examples of what loads. [CARD / HF API]
- Qwen3 community examples: `LiamCarter/grasprune_qwen3-8b_ratio0.2`, `parmanu-lcs2/Qwen3-6B` (SNIPER, 25%), and `enCoder/qwen3-5-4b-mlp7808-distilled` (Qwen3.5-4B FFN 9216 → 7808 plus logit KD). [SNIPPET/CARD]

---

## 2. Which Qwen layers are redundant or critical: literature plus local measurements

### 2a. Local measurement on Qwen2.5-3B-Instruct [LOCAL-RUN]
Setup: bf16 on CPU, one GSM8K chat prompt (68 tokens), forward hooks on `down_proj` input and output, plus the residual stream (`output_hidden_states`).

| Layer | Max \|residual\| (token, channel) | Max \|MLP intermediate\| (down_proj input) | Note |
|---|---|---|---|
| 0 | 9.4 | 22 | |
| 1 | 36 (tok 0, ch 318) | 17 | Sink starts here (channel 318 on token 0) |
| **2** | **2,560 (tok 0, ch 318)** | **4,288 (tok 0, ch 3189)** | **Massive-activation ("ME") layer**: the MLP writes the sink |
| 3 to 4 | 2,768 to 2,816 | 370, 100 | Keep amplifying the sink |
| 5 to 29 | ~2,830 to 2,930 plateau | 5 to 73 | "Jump-and-plateau" pattern, as reported for Qwen2.5 by Chen et al. 2026 |
| **30** | 2,416 (last tokens) | **2,032 (tok 0)** | Second MLP spike |
| 31 to 34 | 2,400 → 2,160 | 56 to 98 | |
| **35** | **116** | **1,896** | Final layer **cancels** the massive activation before the final norm |

The repo's existing data on the same model (`results/layer_selection.json`, 512-token calibration, baseline ppl 5.58):
- BI: L0 = 0.95, L35 = 0.47, L1 = 0.099, **L2 = 0.040, the lowest of all**. The next lowest are L21 (0.044), L22 (0.046) and L19 (0.049).
- Single-layer ablation Δppl: **L1 = +1,690**. All other layers are below +3.1. The largest after L1 are L33 (+3.04), L34 (+2.70), L32 (+2.41), L31 (+2.17), L12 (+2.05) and L27 (+2.05). L3 (+0.56) and L4 (+0.72) are the smallest.
- Candidate 8-layer sets: BI {2,3,19 to 23,34} gives ppl 18.5. BI-protect {17 to 23,34} gives 15.1. A **contiguous block {16 to 23} gives 10.1**. The single-ablation top-8 {3 to 7,10,17,19} gives 38.8. This reproduces the literature: summing independent single-layer scores fails, and a contiguous mid-depth block is best.

Ablation probe [LOCAL-RUN], greedy, 40 new tokens on the GSM8K prompt:

| Removed | Token-0 residual max | Output |
|---|---|---|
| none | 2,928 | correct step-by-step |
| {1} | 207 (sink never forms) | **garbage** ("urvi\n10201975630…0000") |
| {2} | 422 | coherent and on track |
| {2, 3} | 215 | coherent and on track |

**Interpretation:**
- The **existence** of the sink (set up by layer 1) is critical.
- Its **magnitude**, set by layers 2 to 3, is partly redundant on a single prompt.
- But layer 2 is a high-risk choice once combined with other removals. The literature on Qwen2.5-7B also finds that removing layer 2 causes incoherence and repetition.

Recommendation: **protect layers {0, 1, 2, 3, 34, 35}** and probably 30, and search for removal blocks only inside roughly layers 4 to 29. Validate on generation (GSM8K), not on perplexity alone.

### 2b. Literature on Qwen massive activations and attention sinks
- **Chen et al., *Measuring Maximum Activations in Open LLMs*, arXiv 2605.15572 (Jun 2026)** [PAPER]. Global max \|activation\|:
  - Qwen2.5-1.5B: 7,968; Qwen2.5-7B: 13,248; Qwen2.5-32B: 30,848; Qwen2.5-VL-7B: 8,256.
  - Qwen3-1.7B: 14,208; Qwen3-8B: 17,664; Qwen3-32B: 35,328; Qwen3-30B-A3B MoE: 1,512.

  Qwen2.5 shows a "jump-and-plateau" profile (rises sharply early, then stays high), and the residual stream carries the global max in 22 of 24 checkpoints. No per-layer index is given for Qwen. My 3B measurement (peak ~4.3 to 4.9k at L2) fits below the 1.5B figure. Note that model size and prompt both differ, so this is not a contradiction.
- **"ME layer" mechanism** (arXiv 2605.08504, 2026) [SNIPPET]: massive activations arise in one early layer from the RMSNorm plus FFN weights, and propagate through the residual stream to create attention sinks. Sun et al. (arXiv 2603.05498) [SNIPPET]: spike tokens and channels act as implicit bias parameters, and the normalization configuration controls them.
- **Qwen2.5-Omni sink dims** (arXiv 2603.14337) [SNIPPET]: outlier and sink dimensions overlap, with dims 458 and 2570 most prominent. Those are for a different hidden size, so don't map them to the 3B's channel 318.
- **Super weights** (Yu et al., arXiv 2411.07191, 2024): zeroing one scalar can destroy Llama. A **2026 replication (arXiv 2607.08733) found that zeroing the top-magnitude `down_proj` entries in Qwen2.5-1.5B-Instruct had no measurable effect** [SNIPPET]. Magnitude alone does not locate Qwen's super weights. For width pruning, this means: **don't trust magnitude/Wanda scores for the channels feeding the sink. Explicitly protect `down_proj` input channel 3189 in L2 (and the analogous L30 and L35 channels) and residual channel 318.** (Hidden-size pruning must never drop channel 318.)

### 2c. Practical consequence for width pruning
- With FFN-channel scores based on activation norms (Wanda/Minitron style), the sink channels have huge activations, so they are kept automatically. That is good.
- With scores averaged over tokens, or with weight-magnitude scores, they can be dropped. Hard-protect them.
- Hidden-size (embedding-channel) pruning has to keep residual channel 318. Minitron-style channel scoring keeps it naturally because of its magnitude.

---

## 3. Qwen2.5 quirks relevant to pruning

| Quirk | Facts | Pruning implication |
|---|---|---|
| **QKV bias** | `q_proj/k_proj/v_proj` have `bias=True`, `o_proj` has `bias=False`, and the MLP has no biases [CODE-READ + LOCAL-RUN, transformers 5.23.0 `modeling_qwen2.py` lines 181 to 184] | Head pruning must slice the bias vectors together with the weight rows. The K bias is known to be large in Qwen (sink-related; general knowledge, not re-verified here). Layer removal is unaffected |
| **GQA 16:2** | 8 Q heads per KV group | Q-head pruning must keep the Q count divisible by the KV count. [LOCAL-RUN] Using 3 Q heads with 2 KV heads fails inside SDPA with a shape error. Prune in whole multiples of the group, for example 16 → 12 means 6 per group. Pruning KV heads 2 → 1 is drastic (halves KV capacity). KV cache is already tiny: 36 layers × 2 × 2 heads × 128 × 2 bytes = **36 KB/token in fp16** [ESTIMATE] |
| **Tied embeddings** | `tie_word_embeddings: true`. [LOCAL-RUN] `save_pretrained` writes **no `lm_head.weight`** to safetensors. `_tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}` [CODE-READ]. GGUF stores only `token_embd`, and llama.cpp reuses it as the output layer (`TENSOR_DUPLICATED`) [CODE-READ qwen2.cpp/llama.cpp] | Any edit to `lm_head` (LoRA on lm_head, vocab surgery on one side) is silently lost or mirrored, because both names share one tensor. If you untie (e.g. to distill the head), set `tie_word_embeddings: false` and save `lm_head` explicitly, which adds 311M parameters. llama-quantize gives the tied `token_embd` the *output* quant type (Q6_K by default for k-quant ftypes) because it is also the LM head [CODE-READ llama-quant.cpp] |
| **Huge vocab** | config vocab 151,936 (the tokenizer has about 151.6k real tokens; the rest are padding rows). Embedding = 151,936 × 2048 = **311.2M parameters = 10.1% of 3.086B** [ESTIMATE, matches the card's 3.09B total / 2.77B non-embedding] | Logits are big: 512 tokens × 151,936 × 4 bytes = **311 MB per sequence in fp32**. For calibration, use the hidden states and skip the LM head (`logits_to_keep=1`, or call `model.model(...)`). For KD over the full vocab, use top-k logits. See §7 for vocab trimming |
| **RoPE theta 1e6, no sliding window** | `use_sliding_window: false`, `sliding_window: 32768`, `max_window_layers: 70` (larger than 36, so it is moot). Every `layer_types` entry is `full_attention` [CODE-READ config] | Dropping layers needs no SWA bookkeeping, but `layer_types` still has to be kept consistent (§4) |
| **fp16 on T4** | The T4 (Turing, sm_75) has no native bf16 tensor cores. FP16 is 65 TFLOPS mixed precision, 16 GB GDDR6, 320 GB/s [NVIDIA datasheet]. [LOCAL-RUN] Qwen2.5-3B in **fp16 on 512 tokens: all hidden states and logits finite, max residual 3,300, max MLP intermediate 4,908** (L2), versus the fp16 limit of 65,504. HF `Qwen2RMSNorm` upcasts to fp32 before squaring. That matters because 3,300² = 1.1e7 would overflow fp16 [CODE-READ, general knowledge] | Safe for inference and calibration in fp16. Risks: (a) larger Qwens (7B ≈ 13k, 32B ≈ 31k) have less headroom; (b) after aggressive pruning plus fine-tuning, activations can drift up, so re-check `isfinite` after recovery training; (c) "!!!!" output plus "probability tensor contains inf/nan" is the classic fp16-overflow signature in the Qwen2-VL family (transformers issue #33294, Qwen2-VL-7B HF discussion #20) [ISSUE]. Training on a T4: fp16 AMP with fp32 trainable (LoRA) parameters and a GradScaler. Don't train fp16 parameters directly (general knowledge) |
| **Final layer cancels the sink** | L35 brings the residual max from 2,160 to 116 [LOCAL-RUN] | Never remove the last layer. Note that the mergekit passthrough example above accidentally does this, because `layer_range` is end-exclusive |

---

## 4. Hugging Face transformers constraints (verified on 5.23.0, the version in `edge_env`; PyPI latest is 5.24.0, 21 Nov 2026)

### 4a. Config shape rules [LOCAL-RUN unless noted]
- `Qwen2Config` is a `@strict` dataclass in 5.x. `intermediate_size: int`, so **a list is rejected** (`StrictDataclassFieldValidationError: expected int, got list`). `num_attention_heads` and `num_key_value_heads` are global ints too.
- **`per_layer_config`** (5.x "Heterogeneous model configurations" docs) records per-layer overrides and round-trips through save/load. But the docs say it "does not by itself change the modules a model creates". [LOCAL-RUN] `Qwen2ForCausalLM(Qwen2Config(..., per_layer_config={1: {"intermediate_size": 128}}))` raises **`AmbiguousGlobalPerLayerAttributeError`**, because Qwen2MLP reads `config.intermediate_size` globally. **Non-uniform width needs custom modeling code.** Options:
  - a `trust_remote_code` modeling file;
  - a model-surgery wrapper applied after load;
  - an existing heterogeneous architecture such as Nemotron-NAS/DeciLM `block_configs` (remote code).

  Zero-padding pruned channels back to a uniform width does preserve the function exactly (silu(0)·0 = 0) but saves nothing.
- **Head dimension:** Qwen2Attention uses `self.head_dim = getattr(config, "head_dim", hidden_size // num_attention_heads)`, and rotary uses `getattr(config,"head_dim",None) or hidden//heads` [CODE-READ lines 79, 176]. Qwen2.5's config.json has **no `head_dim`**. If you prune Q heads (16 → 12) without adding `"head_dim": 128`, head_dim silently becomes 2048 // 12 = 170 and loading fails on shape mismatch. [LOCAL-RUN] Adding `head_dim` as an extra key works: `PreTrainedConfig` is `@strict(accept_kwargs=True)`, the key survives save/load, the projections and rotary pick it up, and `generate` runs.
- **Hidden-size pruning** (as in `friendshipkim/...-h1664-i6656`) is fine in HF, as long as `head_dim` is set explicitly whenever `n_head * head_dim != hidden_size`.

### 4b. Dropping layers correctly
- `Qwen2Model.__init__`: `ModuleList([Qwen2DecoderLayer(config, i) for i in range(config.num_hidden_layers)])`. Each attention module stores `self.layer_idx` and calls `cache.update(k, v, self.layer_idx)`. The decoder layer reads `config.layer_types[layer_idx]` [CODE-READ].
- The forward pass picks each layer's mask with `causal_mask_mapping[self.config.layer_types[i]]`, enumerating over `self.layers` [CODE-READ, line 382]. So `layer_types` must have at least as many entries as there are layers.
- **`DynamicCache(config=...)`**, which `generate` creates, **pre-allocates one cache slot per `layer_types` entry** [CODE-READ cache_utils.py]. Lazy growth only happens when no config is passed. So:
  - If you delete layers but leave `layer_idx` un-renumbered and trim `layer_types`, `cache.layers[layer_idx]` raises **IndexError** for indices at or above the new length.
  - If you renumber nothing and trim nothing, it works but wastes slots, and `num_hidden_layers` is wrong.
  - **Correct recipe:** renumber `layer.self_attn.layer_idx = new_i`, set `config.num_hidden_layers = len(keep)`, and set `config.layer_types = [old[i] for i in keep]`. This repo's `scripts/pruning.py` and `prune_layers.py` already do all three.
- **Validation** [LOCAL-RUN]: `validate_layer_type` raises `StrictDataclassClassValidationError` when `num_hidden_layers != len(layer_types)`. The *original* Qwen2.5 config.json has no `layer_types`, but **any config re-saved by transformers 4.5x+/5.x contains a 36-entry `layer_types`** (verified: the saved config has `layer_types`). So hand-editing `num_hidden_layers` in config.json, or tools like mergekit that only rewrite `num_hidden_layers`, break loading unless `layer_types` is edited too. The same check existed in 4.57 (`layer_type_validation(self.layer_types, self.num_hidden_layers)`). In 5.x there is also an `mlp_layer_types` field, validated the same way if present.
- `max_window_layers` is irrelevant while `use_sliding_window=false`.
- The safetensors names are `model.layers.{i}.…`. After deletion, `save_pretrained` writes consecutive indices from the new ModuleList, so on-disk names are clean.

---

## 5. llama.cpp / GGUF constraints [CODE-READ, master Nov 2026]

The converter is now split: `convert_hf_to_gguf.py` is only an entry point, and the architecture classes live in `conversion/*.py`, for example `conversion/qwen.py`, `conversion/llama.py`, `conversion/deci.py` and `conversion/base.py`.

### 5a. Conversion (HF → GGUF)
- `Qwen2Model` (`conversion/qwen.py`) handles `Qwen2ForCausalLM`. It has no per-layer logic, does nothing special for tied embeddings or lm_head, and inherits `TextModel.set_gguf_parameters`.
- `TextModel.__init__` reads `block_count` from `num_hidden_layers` and builds the tensor-name map for that many blocks. `set_gguf_parameters` writes **scalar** `feed_forward_length` (from `intermediate_size`), `head_count`, `head_count_kv`, and `key_length`/`value_length` **only if `head_dim` is in the config**. Unmappable tensors raise `ValueError("Can not map tensor …")`.
  - **Fewer layers:** fine, as long as `num_hidden_layers` matches the tensors (indices 0..N-1).
  - **Uniform smaller FFN:** fine.
  - **Fewer KV heads:** fine, since `n_embd_gqa = head_dim × n_head_kv`.
- Per-layer arrays are written by only a few converters, for example `DeciModel`, which computes per-layer `n_head`, `n_head_kv` and `n_ff` from `block_configs` and calls `add_head_count(list)` and `add_feed_forward_length(list)`. DeciModel permutes `q_proj/k_proj` **weights and biases**.

### 5b. Loading (GGUF → llama.cpp)
- `load_hparams` reads `feed_forward_length`, `head_count` and `head_count_kv` with `get_key_or_arr(..., n_ff_arr / n_head_arr / n_head_kv_arr, n_layer)`, so the **GGUF format itself allows per-layer arrays for any architecture**. `llama_hparams` exposes `n_ff(il)`, `n_head(il)` and `n_head_kv(il)`, with `LLAMA_MAX_LAYERS = 512`.
- But **each architecture's tensor creation decides whether it honours them**:
  - **`qwen2`** (`src/models/qwen2.cpp`): FFN tensors use the global `n_ff`. `create_tensor_qkv(layer, i, n_embd, n_embd, n_embd_gqa, n_embd_gqa)` and `wo {n_embd, n_embd}` mean **the Q width is hard-coded to `n_embd`, so `n_head·head_dim` must equal `hidden_size`**. The graph uses the global `n_head` and `n_head_kv`. Consequences:
    - **Q-head pruning breaks it.**
    - **Hidden-size pruning with unchanged heads breaks it.**
    - **Per-layer FFN breaks it**, with the error `check_tensor_dims: tensor 'blk.N.ffn_up.weight' has wrong shape`, the same class of error that Llama-3.1-Minitron-4B-Width hit in 2024.
  - **`llama`** (`src/models/llama.cpp`): Q is `n_embd_head_k · n_head` and `wo` is `{n_embd_head_k·n_head, n_embd}`, so **decoupled head_dim is supported**. FFN is global `n_ff`. **q/k/v biases are optional** (`TENSOR_NOT_REQUIRED` inside `create_tensor_qkv`), and the generic `build_qkv` adds `wq_b/wk_b/wv_b` when present. The LlamaModel converter permutes `q_proj/k_proj` weights **and biases**. → **Workaround for a head-pruned or hidden-pruned Qwen2.5:** convert it as `LlamaForCausalLM` (relabel `architectures` in a copy of config.json, keep `rope_theta`, add `head_dim`). The Q/K bias permutation handles RoPE layout (NEOX in qwen2 vs NORM-with-permutation in llama). *Unverified end-to-end: check the result with `llama-perplexity` against HF.*
  - **`qwen3`**: decoupled head_dim (`n_embd_head_k·n_head`) is supported, but `attn_q_norm/attn_k_norm` are **required**, so it is not a target for Qwen2.5 weights.
  - **`deci`** (`src/models/deci.cpp`): fully per-layer. It uses `n_head(i)`, `n_head_kv(i)` and `n_ff(i)`. `n_head==0` means an attention-free layer, `n_head>0 && n_head_kv==0` means a linear replacement (`wo` only, which is exactly a ReplaceMe-style linear block!), and `n_ff==0` means an FFN-free layer. Biases are optional. → **The only practical GGUF route to non-uniform per-layer FFN widths or KV heads for a pruned Qwen.** Caveats:
    - Q-head count per layer is the global `num_attention_heads`, because the converter derives `n_head_kv = n_heads / n_heads_in_group`.
    - The converter derives `n_ff = round_up(int(2·ffn_mult·n_embd/3), 256)`, so per-layer FFN widths must be multiples of 256 (for n_embd 2048, `ffn_mult = 8.0625` gives 11008). Otherwise write the GGUF directly with `gguf-py`.
    - On the HF side, DeciLM is remote code, so the HF artifact and the GGUF artifact would differ. *Unverified for Qwen weights.*
  - `openelm` also reads per-layer heads and FFN (known from its HF architecture; not re-read here).

### 5c. Quantization gotchas [CODE-READ `src/llama-quant.cpp`]
- k-quants need the row length (`ncols`) divisible by 256 (QK_K). Otherwise the quantizer warns "not divisible by" and falls back: Q4_K → Q5_0, Q5_K → Q5_1, Q6_K → Q8_0, Q2_K/Q3_K → Q4_0, IQ* → IQ4_NL, and F16 if even that doesn't divide. For `ffn_down` the row length **is the FFN width**, so **pick a pruned `intermediate_size` that is a multiple of 256** (11008 = 43×256; candidates: 9984, 9472, 8960, 8192, 7680…). Hidden and head dims (2048, 128·n) are already fine.
- Tied embeddings: `has_tied_embeddings` defaults to true until `output.weight` is seen. The tied `token_embd` gets the output-tensor type (Q6_K for most ftypes, Q8_0 if the row length doesn't divide).
- `llama-quantize --prune-layers 20,21,22 in.gguf out.gguf copy` removes blocks **inside GGUF**, renumbers the remaining `blk.N`, updates `block_count`, and remaps imatrix names. The list must be sorted. This is a quick way to test depth-pruning candidates on CPU without re-exporting HF checkpoints, though recovery training still has to happen in HF.

### 5d. Summary: what survives the full pipeline (HF stock + GGUF `qwen2`)

| Change | HF stock Qwen2 | GGUF `qwen2` arch | Workaround |
|---|---|---|---|
| Remove whole layers | ✅ (renumber `layer_idx`, fix `num_hidden_layers` and `layer_types`) | ✅ | n/a |
| Uniform FFN width ↓ | ✅ | ✅ (use a multiple of 256) | n/a |
| Uniform KV heads ↓ (2 → 1) | ✅ (slice k/v weight and bias) | ✅ | no (quality risk) |
| Uniform Q heads ↓ | ✅ (add `head_dim:128`) | ❌ (`wq`/`wo` hard-coded to n_embd) | Convert as `llama` arch |
| Hidden size ↓ | ✅ (add `head_dim`) | ❌ unless heads are shrunk proportionally so n_head·128 = hidden | `llama` arch |
| Per-layer FFN / KV widths | ❌ (needs custom code; `per_layer_config` is ignored) | ❌ | `deci` arch GGUF + custom HF code |
| Vocab trimming | ✅ (resize the tied matrix and rebuild the tokenizer) | ✅ if the tokenizer is rebuilt consistently (§7) | n/a |
| Layer → linear map (ReplaceMe) | Fuse into a neighbouring weight: ✅ | ✅ if fused | `deci` linear-attention block if not fused |

---

## 6. Vocab trimming for Qwen2.5

- **Size impact on the 3B** [ESTIMATE]: each 10k tokens removed saves 20.5M parameters (0.66%). Trimming 151,936 → 64k saves about 180M (5.8%), and → 32k saves about 245M (7.9%). It is **tied, so it is counted once**. In a Q4_K_M GGUF that is roughly 0.1 to 0.15 GB saved out of ~2 GB. The payoff is much bigger for the 0.5B, where the embedding is about 136M of ~494M.
- **Evidence:**
  - COMPACT on Qwen2.5-0.5B [PAPER]: 151,936 → 49,536 changes the tokenization of only 3.5 to 5.7% of words on the benchmarks, with small accuracy loss at moderate ratios.
  - A cross-tokenizer KD paper [SNIPPET, arXiv 2512.14954]: trimming Qwen2.5-1.5B-Instruct to 16k tokens shrinks the LM head from 445 MB to 45 MB, about 13.5% of memory.
  - Tools: `asahi417/lm-vocab-trimmer`, the HF blog "Introduction to Trimming" (lbourdois), and NVIDIA TensorRT-Edge-LLM `reduce-vocab` (Qwen support, `input_aware` method; you supply the mapping).
- **Engineering gotchas** (general knowledge plus the code reads above; not executed here):
  1. The BPE `merges.txt` and `tokenizer.json` must be rewritten consistently. Every kept token must stay reachable through kept merges, otherwise the tokenizer emits different splits or unknown pieces. Always keep all 256 byte-level base tokens so any text still encodes.
  2. Special tokens (`<|endoftext|>` 151643, `<|im_start|>` 151644, `<|im_end|>` 151645, the tool and vision tokens) get new IDs. Update `config.json` `bos/eos`, `generation_config.json`, and the chat template.
  3. llama.cpp identifies the pre-tokenizer by hashing the tokenizer's output on a probe string (`chkhsh`). A trimmed vocabulary can change that hash, which gives the "BPE pre-tokenizer was not recognized" class of error. You may need to force `tokenizer_pre = qwen2`.
  4. Resize **one** tied matrix (`resize_token_embeddings` keeps the tie) and gather rows in the new ID order.
  5. For a GSM8K-focused English model, keep digits, math symbols and the whole English and code range. Choose the vocab from target-task corpora (COMPACT-style frequency), not from a generic corpus.
- **Verdict for the 3B:** the ROI is low compared with FFN or depth pruning, and it carries tokenizer-pipeline risk. Do it last, if at all.

---

## 7. Minimum calibration and evaluation cost on a free Colab T4 (Qwen2.5-3B)

| Item | Number | Label |
|---|---|---|
| Weights in fp16 | 3.086B × 2 bytes = **6.17 GB** (2.47B after removing 8 layers = 4.94 GB) | ESTIMATE (parameter counts from the repo's `pruning_info_bi_v1.json`) |
| Forward FLOPs, 512 tokens | ≈ 2 × 3.09e9 × 512 ≈ **3.2 TFLOP** (+ <5% attention) | ESTIMATE |
| Forward time, 512 tokens, batch 1 | ≈ **0.1 to 0.2 s** at a realistic 20 to 35 TFLOPS of the 65 peak | ESTIMATE |
| 64 × 512-token calibration (BI, angular, Wanda statistics) | ≈ **10 to 20 s** of GPU time, plus about 25 s model load | ESTIMATE |
| Single-stream decode upper bound | 6.17 GB ÷ 320 GB/s ≈ 19 ms/token, so **≤ ~50 tok/s** (memory-bound) | ESTIMATE |
| KV cache | 36 KB/token in fp16, so batch 16 × 1k tokens ≈ 0.6 GB | ESTIMATE |
| Logits | fp32 full-vocab logits are **311 MB per 512-token sequence**. Batch 8 means 2.5 GB, which often dominates calibration memory. Avoid computing them | ESTIMATE |
| Measured in this repo | 50-question eval (GSM8K/ARC/logic), **batched 16, fp16 T4: 77.6 s total**, 88% accuracy. Model load ≈ 21 to 24 s | LOCAL (results/eval_A_original_gpu_summary.json; that file's `dtype: "float32"` field is hard-coded in `run_eval.py` line 185 and is wrong for the GPU run) |
| CPU reference (this laptop, Ryzen 5 5600U) | fp16 CPU forward of 512 tokens took **101 s** (fp16 on CPU is slow, so use fp32/bf16 on CPU) | LOCAL-RUN |
| Distillation on a T4 | Teacher (6.2 GB fp16) + student (~4.9 GB) + LoRA/optimizer state + activations fits in 15 GB only with short sequences (≤512), gradient checkpointing and top-k teacher logits. Alternatives: precompute teacher outputs offline, or use self-generated-response SFT (the NYU paper's SGR) | ESTIMATE + PAPER |
| Not available on a T4 | FlashAttention-2 (needs Ampere or newer); use SDPA. Native bf16. Full fine-tuning of 3B (Adam ≈ 16 bytes/param ≈ 49 GB) | general knowledge |

---

## 8. Open questions and unverified items
- The `llama`-arch relabel route for a head-pruned Qwen2.5 and the `deci`-arch route for per-layer widths are **code-read only**. Neither has been converted and checked with `llama-perplexity`.
- I could not read Qwen's own critical-layer indices for 1.5B/3B in arXiv 2506.22638 (they are only in figures). This repo's 3B data (L1 catastrophic, L2/L3 sink amplifiers, L30/L35 spikes, late layers 31 to 34 with the largest Δppl) is the best available evidence.
- The local probes used one or two prompts and greedy decoding. The {2} and {2,3} removals look coherent on one prompt, but that is not proof of safety. Evaluate on the 50-question set.
- The SimDiff Qwen2.5-3B numbers look duplicated from the 1.5B rows. Gromov et al.'s Qwen "~20% transition" is snippet-level only.

## Sources
- Shrestha et al., On the Limits of Layer Pruning for Generative Reasoning: https://arxiv.org/html/2602.01997
- Nepal et al., Layer Importance for Mathematical Reasoning is Forged in Pre-Training: https://arxiv.org/html/2506.22638v2
- Zhao et al., Gradually Compacting LLMs for Reasoning Like a Boiling Frog: https://arxiv.org/html/2602.04919v1
- Kwek & Yin, COMPACT: https://arxiv.org/html/2509.06836 ; https://www.ijcai.org/proceedings/2026/0641.pdf
- Shopkhoev et al., ReplaceMe: https://arxiv.org/html/2505.02819v4 ; code https://github.com/mts-ai/ReplaceMe
- Kim et al., Rethinking Layer Redundancy: Calibration Matters More Than Search: https://arxiv.org/html/2604.24938
- Chen et al., SimDiff: https://arxiv.org/html/2604.19520
- Gromov et al., The Unreasonable Ineffectiveness of the Deeper Layers: https://arxiv.org/pdf/2403.17887
- Men et al., ShortGPT: https://aclanthology.org/2025.findings-acl.1035.pdf
- Chen et al., Measuring Maximum Activations in Open LLMs: https://arxiv.org/html/2605.15572
- ME-layer / attention sink papers: https://arxiv.org/html/2605.08504 ; https://arxiv.org/html/2603.05498v1 ; https://arxiv.org/pdf/2603.14337
- Super Weight: https://arxiv.org/html/2411.07191v2 ; replication https://arxiv.org/pdf/2607.08733
- ReCal (Qwen3 structured pruning + on-policy distillation): https://arxiv.org/abs/2610.11332
- NVIDIA blog, Pruning and Distilling LLMs Using TensorRT Model Optimizer (Oct 2025): https://developer.nvidia.com/blog/pruning-and-distilling-llms-using-nvidia-tensorrt-model-optimizer/
- NVIDIA Megatron-Bridge pruning docs: https://docs.nvidia.com/nemo/megatron-bridge/latest/modelopt/pruning.html
- Minitron papers: https://arxiv.org/pdf/2407.14679 ; https://arxiv.org/html/2408.11796v3
- Qwen2.5-3B-Instruct config: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/config.json
- transformers Qwen2 code: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py ; configuration_qwen2.py ; cache_utils.py ; v4.57.1 configuration_qwen2.py
- transformers heterogeneous configs: https://huggingface.co/docs/transformers/main/heterogeneous_configurations
- llama.cpp: https://github.com/ggml-org/llama.cpp : `src/llama-hparams.h`, `src/llama-model.cpp`, `src/models/{qwen2,qwen3,llama,deci}.cpp`, `src/llama-graph.cpp`, `src/llama-quant.cpp`, `conversion/{base,qwen,llama,deci}.py`, `tools/quantize/README.md`
- k-quant fallback history: llama.cpp PR #3747
- fp16 Qwen-family NaN reports: https://github.com/huggingface/transformers/issues/33294 ; https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/discussions/20
- NVIDIA T4 datasheet: https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf
- Vocab trimming: https://huggingface.co/blog/lbourdois/introduction-to-trimming ; https://github.com/asahi417/lm-vocab-trimmer ; https://arxiv.org/pdf/2512.14954 ; https://nvidia.github.io/TensorRT-Edge-LLM/0.11.1/user_guide/features/reduce-vocab.html
- HF community pruned models: https://huggingface.co/api/models?search=qwen2.5+pruned ; https://huggingface.co/paloalma/Qwen-2.5-72B-Instruct-Pruned ; https://huggingface.co/friendshipkim/Qwen2.5-14B-Instruct-pruned-h1664-i6656-a0.0-d0.0 ; https://huggingface.co/StreetMath/Qwen2.5-3B-pruned-9-Layers
