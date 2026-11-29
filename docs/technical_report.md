# Technical report: a smaller, faster Qwen2.5-3B that keeps its reasoning

This report explains what we built, why each decision was made, what it cost and what it gained, and where the limits are. It ends with direct answers to the eight presentation questions. Every number comes from a result file in this repository; the [README](../README.md) lists the files and the commands that produced them.

## 1. Summary

We started from **Qwen2.5-3B-Instruct** (3.09B parameters, 6.17 GB in bf16) and produced two compressed models with a standard Qwen2 architecture, so they run in Hugging Face transformers, vLLM and llama.cpp with no custom code.

| | Original 3B | **ours44-kd** | Official 1.5B | **ours15-kd** (edge) | Official 0.5B |
|---|---|---|---|---|---|
| Parameters | 3.09B | 1.73B | 1.54B | 0.88B | 0.49B |
| How it was made | | 3B with every MLP cut from 11,008 to 4,864 neurons, then LoRA and logit distillation on 187M tokens | | 1.5B with every MLP cut from 8,960 to 3,840 neurons, then logit distillation from the 3B on 115M tokens | |
| Q4_K_M file | 1.93 GB | 1.11 GB | 0.99 GB | **0.59 GB** | 0.40 GB |
| Accuracy, full precision | 71.4% | 59.9% | 55.0% | 51.3% | 36.1% |
| Accuracy, Q4_K_M | 70.3% | **61.1%** | 53.4% | **48.6%** | 33.7% |
| Laptop CPU generation, Q4_K_M | 12.4 tok/s | 18.0 tok/s | 22.3 tok/s | 32.1 tok/s | 50.6 tok/s |
| Peak RAM, Q4_K_M | 4.20 GB | 2.60 GB | 2.37 GB | 1.62 GB | 0.77 GB |

Accuracy is on 700 fixed questions (250 IFEval instruction following, 150 GSM8K math, 200 BIG-Bench Hard logic, 100 BIG-Bench Hard multistep), scored by code. The CPU is an AMD Ryzen 5 5600U laptop running llama.cpp with 6 threads.

The three main results:

1. **ours44-kd beats the official 1.5B** by 7.7 points at Q4_K_M (exact McNemar p = 0.0006) while being only 12% larger. Pruning plus distillation produced a better model than the one Qwen trained at almost the same size.
2. **ours15-kd is a 0.59 GB model inside the 300 to 700 MB target.** It scores 14.9 points above the official 0.5B (p < 0.0001) and above the official 1.5B squeezed to 3 bits (48.6% against 44.9%, 0.82 GB).
3. **On the laptop CPU, the full chain is 12.9 times faster with one fifth of the memory**: from the 3B in plain PyTorch (1.40 tok/s, 12.9 GB) to ours44-kd at Q4_K_M in llama.cpp (18.0 tok/s, 2.6 GB). Section 6 separates what the runtime, pruning and quantization each contributed.

## 2. Hardware and software

| Where | What it was used for |
|---|---|
| Laptop: AMD Ryzen 5 5600U (6 cores, 12 threads), 24 GB RAM, Windows 11, no CUDA GPU | Architecture analysis, the CPU speed and memory benchmark, rebuilding and checking the GGUF files |
| Google Colab and Kaggle (Tesla T4 16 GB) | The first pruning experiments and the strategy comparison |
| GPU server (NVIDIA L40S 48 GB) | Pruning at scale, LoRA, logit distillation, every 700-question evaluation, the GPU speed benchmark |
| Software | torch 2.15.0, transformers 5.23.0, vLLM 0.34.0, llama.cpp (converter commit 8e23278, quantizer and server build b12808), lm-eval 0.4.13 for the official IFEval checks |

## 3. Understanding the model

Qwen2.5-3B-Instruct is a decoder-only transformer: 36 layers, hidden size 2,048, a SwiGLU MLP of width 11,008, grouped-query attention with 16 query heads and 2 key/value heads of size 128, a 151,936-token vocabulary, and an input embedding tied to the output layer.

| Component | Parameters | Share |
|---|---|---|
| MLP (gate, up and down projections) | 2,434,793,472 | 78.9% |
| Attention (q, k, v, o with biases) | 339,830,784 | 11.0% |
| Embedding, shared with the output layer | 311,164,928 | 10.1% |
| RMSNorm weights | 149,504 | about 0% |

This table decided the strategy before any experiment:

| Option | What the numbers say |
|---|---|
| Shrink the MLP | It holds 79% of the weights, so any large cut has to come from here. |
| Remove attention heads | Attention is only 11%, and each key/value head serves 8 query heads, so heads must be removed in symmetric groups. The saving is small. |
| Remove whole layers | The 10% embedding never shrinks, so removing a quarter of the layers removes only 22.5% of the parameters. It also turned out to break reasoning (section 5.1). |
| Trim the vocabulary | Not useful for the 3B, but important for small models: the embedding is 26% of ours15-kd (section 9). |

We also found two Qwen-specific risks with `scripts/massive_activations.py`. Layer 2's MLP writes a "massive activation" on the first token (one channel jumps from about 36 to about 2,560, against 11 to 21 elsewhere), and the model's attention relies on it as a sink. Layer 1 is just as critical: removing it alone raises held-out perplexity by 1,690. Any method that removes those layers or those neurons breaks the model.

## 4. How we measured quality

The brief asks for objective questions with known answers and reproducible scoring, never a judgement of the model's explanation. Every evaluation follows these rules:

1. **Greedy decoding** with the model's own chat template. Each prompt asks the model to end with `Final answer: ...`, and only that line is scored.
2. **Scoring by code:** numeric match for math and arithmetic, exact word or option match for BIG-Bench Hard, the official IFEval checks from lm-eval, the option letter for ARC.
3. **Generous limits:** 4,096 new tokens, rerun at 8,192 if needed. An answer that never finishes is counted wrong and reported as a **runaway**.
4. **Identical settings in every engine** (Hugging Face, vLLM, llama.cpp), including Qwen's own repetition penalty of 1.05. The three engines score the original 3B within 0.2 points of each other, so their results can be compared.
5. **Paired tests:** two models are compared question by question with an exact McNemar test. One standard error on 700 questions is about 1.9 points, so differences under 4 points need a test before they mean anything.
6. **Deterministic scoring:** the IFEval checks had two hidden random parts (the language detector and a random fallback for a few invalid items), so the same answers scored 138, 140 or 139. Both are now seeded, and rescoring every saved answer moved no number by more than 0.2 points.

| Question set | Size | Contents | Used for |
|---|---|---|---|
| `data/eval_set.jsonl` | 50 | 15 math, 15 logic, 10 multistep, 10 knowledge and instruction following | The first pruning tests (the brief's minimum) |
| `data/eval_set_700.jsonl` | 700 | 150 math, 150 logic, 100 multistep, 150 ARC knowledge, 150 IFEval | Stages A, B and C of the 3B |
| `data/eval_set_rif700.jsonl` | 700 | 250 IFEval, 150 math, 200 logic, 100 multistep | The final comparison at every precision |

The 50-question set meets the brief, but one question is worth 2 points, which is too coarse to rank close candidates. That is why the main results use 700 questions. All sets come from public test splits, built with a fixed seed, and none of their questions is in any training data (section 5.3 describes the leakage filter).

A cheaper signal guided the pruning choices: **self perplexity**, the perplexity of a model on 70 held-out correct answers written by the original 3B. It measures how well a pruned model can still produce the original's reasoning, and it ranked candidates the same way the accuracy did, while perplexity on generic text ranked them almost backwards.

## 5. What we did

### 5.1 First attempt: removing whole layers (rejected)

We removed 8 of the 36 layers (20% of the parameters) and tried four ways to pick them:

| How the 8 layers were chosen | Layers removed | Held-out perplexity (original 5.58) | 50 questions (original 88%) |
|---|---|---|---|
| Block Influence (ShortGPT) | 2, 3, 19 to 23, 34 | 18.51 | 10% |
| Block Influence with layers 0 to 3 protected | 17 to 23, 34 | 15.11 | not run |
| Contiguous block with the smallest angular distance | 16 to 23 | 10.12 | 14% |
| The 8 layers whose single removal hurt least | 3 to 7, 10, 17, 19 | 38.76 | not run |

Even the best choice lost 74 points. The model still wrote fluent text, but its arithmetic broke and it often never reached a final answer. Two lessons carried forward: per-layer scores mislead (Block Influence picked layers 2 and 3, which create the attention sink), and layer damage does not add up (the 8 individually cheapest layers were the worst set together). The full write-up is `docs/layer_pruning_report.md`.

### 5.2 Choosing the method: seven strategies at the same budget

A literature review (`reports/LLM structured pruning strategies.md`, with detailed notes in `research_notes/`) found that reasoning is the first ability lost to pruning, and that the calibration data matters more than the pruning formula. We implemented seven strategies in `scripts/pruning.py` and compared them at about 20% removed, before any training:

| Strategy | Generic ppl | Self ppl | 50 questions |
|---|---|---|---|
| Original 3B | 5.58 | 1.214 | 88% |
| Depth: 8-layer block 16 to 23 | 10.12 | 2.206 | 14% |
| Depth: same block plus a fitted linear map (ReplaceMe) | 10.99 | 1.744 | 26% |
| Depth: greedy removal scored on self answers | 14.63 | 2.057 | 22% |
| Hybrid: 4-layer block plus MLP to 9,472 with compensation | 10.63 | 1.727 | 26% |
| Width: MLP to 8,192, generic calibration text | 9.67 | 1.605 | 52% |
| Width: MLP to 8,192, self calibration | 11.34 | 1.414 | 64% |
| **Width: MLP to 8,192, self calibration, least-squares compensation** | 13.74 | **1.383** | **70%** |

Width pruning beat depth pruning by a wide margin. Calibrating on the model's own answers beat generic text by 12 points even though generic perplexity said the opposite. Least-squares compensation added 6 more points. At a 45% cut the gap grew further: depth pruning scored 2% and compensated width pruning 44%.

### 5.3 The final method

**Pruning** (`scripts/pruning.py` through `scripts/run_pruning_experiment.py`). Each MLP neuron owns one row of `gate_proj`, one row of `up_proj` and one column of `down_proj`, and removing a neuron removes all three.

| Step | What it does | Why |
|---|---|---|
| 1. Self calibration | The model answers GSM8K-train and ARC-train prompts and only its correct answers are kept (`scripts/make_self_calibration.py`). Activations are collected on answer tokens only. | The neurons that matter for reasoning are the ones active while the model reasons. |
| 2. Minitron importance | Each neuron is scored by the size of its activation at the input of `down_proj`, act_fn(gate) times up, as the L2 norm over the batch averaged over positions. | A neuron that is rarely active contributes little to the output. |
| 3. Uniform width | Every layer keeps its own most important neurons, but the same number of them, a multiple of 256. | The config stays a single `intermediate_size`, so the model is a standard Qwen2, and llama.cpp's quantization blocks stay efficient. |
| 4. Least-squares compensation | `down_proj` is refitted on the kept neurons so the MLP output matches the original on the calibration data (ridge 1e-3). | It repairs much of the damage for free and adds no parameters. For the 1.5B the solve runs in float64, because a few neurons there have activation energies near 2e9 and float32 fails. |

| Model | Layers | MLP width | Parameters | Removed |
|---|---|---|---|---|
| ours44 (from the 3B) | 36 | 11,008 to 4,864 | 3,085,938,688 to 1,726,984,192 | 44.0% |
| ours15 (from the 1.5B) | 28 | 8,960 to 3,840 | 1,543,714,304 to 883,111,424 | 42.8% |

For ours44 the MLP shrank by 55.8% (2.43B to 1.08B parameters), while attention, the embedding and all 36 layers were kept. We also built 20% and 35% cuts of the 3B and took all three through LoRA, then chose the 44% cut for the long distillation, because it is the deepest cut and the only one close in size to the official 1.5B.

**Recovery** came in three rounds, each fixing what the previous one exposed:

| Round | Script | What it does | Effect on ours44 (700 questions) |
|---|---|---|---|
| 1. LoRA self distillation | `recover_lora.py` | The 3B answered 5,497 prompts and its 4,559 correct answers were kept. The pruned model learned to reproduce them with LoRA rank 16 on every linear layer, one epoch, then the adapter was merged. | 41.1% to 47.4% |
| 2. Logit distillation, 5.6M tokens | `recover_kd.py` | The student matches the teacher's full probability distribution over all 151,936 tokens at each answer position. The teacher runs live; its probabilities are never stored. | 47.4% to 50.0%, but instruction following fell from 40 to 26 of 150 because the data was too narrow |
| 3. Logit distillation, 187M tokens | `build_kd_mix.py`, `recover_kd_big.py` | Same loss on a broad public corpus (below) | 50.0% to 60.6% |

The round 3 corpus mixes 11 groups of public instruction data: general chat 95.0M tokens, math 50.0M, instruction following 15.2M, knowledge text 10.0M, code 8.0M, safety 4.0M and our own teacher answers 5.0M, for 187.2M tokens in 343,739 examples. Every example must be mostly ASCII, valid chat format within 2,048 tokens, not a duplicate, and must not overlap any evaluation question. The leakage filter indexes all 4,352 questions from every evaluation source as 92,011 word 13-grams and dropped 18,760 training examples, mostly constraint prompts that reuse IFEval's wording.

| Setting | Value |
|---|---|
| Loss | 0.9 times KL(teacher to student) plus 0.1 times cross-entropy, temperature 1, answer tokens only, full vocabulary (temperature 2 was tried and was worse) |
| Trained weights | Everything except the tied embedding: 1.42B for ours44, 0.65B for ours15 |
| Optimizer | 8-bit AdamW, learning rate 3e-5 with warm-up and a linear decay over the last 20% of steps |
| Batch | 65,536 tokens per step, examples packed into 4,096-token rows that never see each other |
| ours44 run | 2,877 steps, one epoch, 9.5 hours on one L40S |
| ours15 run | 1,767 steps on a 115M-token subset, 4.3 hours, starting straight from the pruned model with no LoRA round |

Before every long run, a self-test compared the training code with independent references (packed against unpacked loss, our loss against Hugging Face's, teacher KL to itself equal to 0, flex_attention against sdpa, exact resume), and the run started only if every check passed.

**Quantization.** The bf16 models were converted to GGUF f16 and quantized to Q8_0 (8.5 bits per weight) and Q4_K_M (about 5.1 bits on average, since sensitive tensors stay at 6 bits). The conversion is lossless: ours44 scores 60.3% as an f16 GGUF in llama.cpp and 60.6% in vLLM. Rebuilding every GGUF on the laptop gave byte-identical files, so the checksums in `checksums/SHA256SUMS.txt` hold for anyone with the same llama.cpp versions.

## 6. Results

### 6.1 Stages A, B and C

The 3B on `eval_set_700.jsonl`, full precision:

| Stage | Model | Overall | Instruction | Knowledge | Logic | Math | Multistep |
|---|---|---|---|---|---|---|---|
| A | Original 3B | 74.9 | 56.7 | 83.3 | 72.0 | 90.0 | 71.0 |
| B | 20% removed (MLP 8,192) | 59.1 | 40.7 | 67.3 | 60.7 | 77.3 | 45.0 |
| B | 35% removed (MLP 6,144) | 48.7 | 31.3 | 55.3 | 56.7 | 66.7 | 26.0 |
| B | 44% removed (MLP 4,864) | 41.1 | 25.3 | 47.3 | 49.3 | 54.0 | 24.0 |
| C | 20% + LoRA | 61.9 | 38.0 | 70.0 | 69.3 | 83.3 | 42.0 |
| C | 44% + LoRA | 47.4 | 26.7 | 48.7 | 60.0 | 63.3 | 34.0 |
| C | **44% + LoRA + logit distillation on 187M tokens (ours44-kd)** | **60.6** | 55.3 | 63.3 | 62.7 | 71.3 | 45.0 |
| ref | Official 1.5B | 60.1 | 39.3 | 69.3 | 64.7 | 74.7 | 49.0 |

The edge model on `eval_set_rif700.jsonl`, full precision:

| Stage | Model | Overall | Instruction | Logic | Math | Multistep |
|---|---|---|---|---|---|---|
| A | Official 1.5B | 55.0 | 39.6 | 62.5 | 74.7 | 49.0 |
| B | 43% removed (MLP 3,840) | 24.9 | 18.0 | 36.0 | 31.3 | 10.0 |
| C | **after distillation (ours15-kd)** | **51.3** | **44.8** | 56.5 | 61.3 | 42.0 |

### 6.2 Every precision

On `eval_set_rif700.jsonl`:

| Model | Full | Q8_0 | Q4_K_M | Q3_K_M |
|---|---|---|---|---|
| Original 3B | 71.4 | 71.7 | 70.3 | |
| ours44-kd | 59.9 | 59.3 | 61.1 | stopped: 312 of 700 answers never finished |
| Official 1.5B | 55.0 | | 53.4 | 44.9 |
| ours15-kd | 51.3 | 50.3 | 48.6 | |
| Official 0.5B | 36.1 | | 33.7 | |

Q4_K_M costs nothing measurable for the 3B and ours44-kd (p = 0.56 and 0.52 against full precision), and 2.7 points for ours15-kd, which is not significant either (p = 0.20). Three bits is where quality breaks.

### 6.3 Speed and memory

Laptop CPU, llama.cpp, 6 threads, 20 fixed prompts each generating 256 tokens, medians:

| Model | File | Time to first token, short / long prompt | Generation | Total time, short / long | Peak RAM |
|---|---|---|---|---|---|
| 3B f16 | 6.18 GB | 2.77 s / 30.0 s | 3.8 tok/s | 67.5 s / 96.9 s | 7.00 GB |
| 3B Q4_K_M | 1.93 GB | 1.33 s / 15.6 s | 12.4 tok/s | 20.7 s / 37.1 s | 4.20 GB |
| ours44-kd f16 | 3.46 GB | 1.44 s / 16.0 s | 6.7 tok/s | 38.2 s / 54.7 s | 4.25 GB |
| ours44-kd Q4_K_M | 1.11 GB | 0.66 s / 8.3 s | 18.0 tok/s | 13.5 s / 23.3 s | 2.60 GB |
| ours15-kd Q4_K_M | 0.59 GB | 0.30 s / 3.5 s | 32.1 tok/s | 7.4 s / 12.0 s | 1.62 GB |

CPU use was about 590% (six busy threads) for every model. On the L40S GPU, generation ran at 237 tok/s for the 3B at Q4_K_M, 309 tok/s for ours44-kd and 418 tok/s for ours15-kd. The README has every model and precision.

Separating the three sources of speedup on the CPU:

| Step | Change | Generation speed | Peak RAM |
|---|---|---|---|
| Runtime | 3B in PyTorch fp32 to 3B in llama.cpp f16 | 1.40 to 3.82 tok/s (2.7 times) | 12.9 to 7.0 GB |
| Structural pruning | 3B f16 to ours44-kd f16 | 3.82 to 6.67 tok/s (1.75 times) | 7.0 to 4.25 GB |
| Quantization | ours44-kd f16 to Q4_K_M | 6.67 to 18.0 tok/s (2.7 times) | 4.25 to 2.60 GB |
| **All three** | | **12.9 times** | **5 times less** |

Pruning 44% of the parameters gave 1.75 times, close to the 1.79 that memory bandwidth alone predicts. The small shortfall exists because attention and the embedding were not pruned. The gains multiply: the pruned model benefits from 4 bits as much as the original does.

## 7. Pruning an existing model or distilling a smaller one

| Route to under 1 GB | File | Accuracy | Verdict |
|---|---|---|---|
| Our 3B cut at 3 bits | 0.94 GB | unusable (312 of 700 unfinished) | Pushing the 3B further breaks it |
| Official 1.5B at 3 bits | 0.82 GB | 44.9% | No training needed, but still above 700 MB and hurt by 3 bits |
| Official 0.5B at 4 bits | 0.40 GB | 33.7% | Small and fast, too weak for reasoning |
| **Prune the 1.5B, distill from the 3B, 4 bits (ours15-kd)** | **0.59 GB** | **48.6%** | Inside the target and the most accurate option |

| | Pruning an existing model | Distilling into a smaller model |
|---|---|---|
| Starting point | Trained weights, so most ability survives a short recovery (ours15-kd regained 88% of its loss in 115M tokens) | A small model starts weaker; from random weights it would need trillions of tokens |
| What gets lost | Knowledge stored in removed neurons comes back slowly (ours44-kd: 63.3% on ARC against 69.3% for the 1.5B) | Whatever the student's size cannot hold |
| What sets the quality | How much is cut and how well it is repaired | Mostly the teacher: ours15-kd beats its own parent at instruction following because it learned from the 3B |
| Cost | Hours of GPU time for recovery | Much more data and compute for a comparable result |

Our conclusion: the two methods work best together. Start from the largest model that can be pruned to the target size without collapsing, then distill from the strongest teacher available, then quantize to 4 bits.

## 8. Limitations

1. **Knowledge is the weakest area.** ours44-kd scores 63.3% on ARC against 83.3% for the 3B, and ours15-kd 46.7%. Facts live mostly in the MLP weights, which lost more than half their width.
2. **Runaways.** ours44-kd fails to finish 15 to 25 of 700 answers, almost all IFEval prompts, against 5 to 10 for the 3B.
3. **Checkpoint noise.** Neighbouring checkpoints differ on about 185 of 700 answers, so one score carries about 2 points of noise. That is why every comparison uses a paired test.
4. **Leakage.** The 13-gram filter cannot catch reworded copies of evaluation questions. The student never beats the teacher in any category, and held-out KL improved together with the scores, which argues against a meaningful effect.
5. **One CPU.** The CPU numbers come from one laptop. A phone is slower, but the ratios between models should hold.
6. **Weights are not hosted yet.** They can be rebuilt with the pipelines and checked against the published hashes; retraining gives very close but not identical weights.
7. **Peak RAM at Q4_K_M** is close to Q8_0 for the 3B and ours44-kd. We measured it but did not investigate why.

## 9. Answers to the presentation questions

**1. How much smaller did you make the original model?**

| Model | Parameters | File | Compared with the original 3B in bf16 (3.09B, 6.17 GB) |
|---|---|---|---|
| ours44-kd at Q4_K_M | 1.73B (44% fewer) | 1.11 GB | 5.6 times smaller file |
| ours15-kd at Q4_K_M | 0.88B (71% fewer) | 0.59 GB | 10.5 times smaller file |

The structural cut alone (no quantization) is 44%: 3.09B to 1.73B parameters, 6.17 GB to 3.45 GB in bf16.

**2. Which layers, heads, neurons or other components did you remove or reduce?**

MLP neurons only. In each of the 36 layers of the 3B, 6,144 of the 11,008 MLP neurons were removed (221,184 in total), each with its row of `gate_proj`, its row of `up_proj` and its column of `down_proj`. No layers, attention heads or embedding rows were removed. Each layer kept its own most important neurons, so different layers kept different neurons. For the edge model, 5,120 of the 8,960 neurons were removed in each of the 1.5B's 28 layers. We tried removing whole layers first and rejected it (section 5.1).

**3. How did you decide what could be removed?**

In two steps. First, which kind of component: the parameter count showed that only the MLP is big enough to matter, and a measured comparison of seven strategies at the same 20% budget showed that width pruning keeps far more reasoning than removing layers (70% against at most 26% on the 50 questions). Second, which neurons: each neuron was scored by how strongly it activates while the model writes its own correct answers (Minitron importance on self calibration), the lowest-scoring ones were removed, and `down_proj` was refitted by least squares to make up for them. The choices were checked with self perplexity and accuracy, not generic perplexity, which ranked the candidates almost backwards.

**4. How much faster did inference become?**

On the laptop CPU, from the original 3B in PyTorch (1.40 tok/s) to ours44-kd at Q4_K_M in llama.cpp (18.0 tok/s), generation is 12.9 times faster and peak RAM is 5 times lower (12.9 GB to 2.6 GB). Of that, the runtime gives 2.7 times, pruning 1.75 times and 4-bit quantization 2.7 times. In the same runtime and precision (Q4_K_M), ours44-kd is 1.45 times faster than the 3B, halves the time to first token (1.33 s to 0.66 s for a short prompt), and needs 38% less RAM. The edge model, ours15-kd, generates 32.1 tok/s, 2.6 times faster than the 3B at Q4_K_M, with a 0.30 s time to first token.

**5. How much reasoning capability was lost immediately after compression?**

| Cut | Before | Right after pruning | Lost |
|---|---|---|---|
| 3B, 20% removed | 74.9% | 59.1% | 15.8 points |
| 3B, 44% removed | 74.9% | 41.1% | 33.8 points |
| 1.5B, 43% removed | 55.0% | 24.9% | 30.1 points |

Multistep problems suffered most (71.0% to 24.0% for the 44% cut) and math next (90.0% to 54.0%).

**6. How much of that capability did you recover through fine-tuning or distillation?**

For the 44% cut of the 3B, LoRA and logit distillation recovered 19.5 of the 33.8 lost points (58%), from 41.1% to 60.6%. Instruction following came back almost completely (55.3% against the 3B's 56.7%), and knowledge least. For the edge model, distillation recovered 26.4 of 30.1 points (88%), from 24.9% to 51.3%, and it ended 5.2 points above its own parent at instruction following.

**7. What is the best balance between model size, inference speed and reasoning accuracy?**

It depends on the device:

| Device | Best choice | Why |
|---|---|---|
| Laptop or desktop CPU | **ours44-kd at Q4_K_M** (1.11 GB, 61.1%, 18.0 tok/s, 2.6 GB RAM) | It is more accurate than the official 1.5B by 7.7 points for 12% more size, and keeps 87% of the 3B's accuracy at 1.45 times the speed with 38% less RAM. |
| Phone (300 to 700 MB) | **ours15-kd at Q4_K_M** (0.59 GB, 48.6%, 32.1 tok/s, 1.6 GB RAM) | It is the most accurate model we measured inside the target, well ahead of the 0.5B and of the 1.5B at 3 bits. |

Q4_K_M is the right precision for both: it is close to free in accuracy and gives most of the speed and size gain. Three bits is not worth it.

**8. What would be your next steps to achieve a 300 to 700 MB model suitable for smartphones?**

ours15-kd already reaches 0.59 GB. The next steps aim to make it better and to prove it on a phone:

1. **Run it on real phones.** Build llama.cpp for Android and iOS, and measure speed, memory, battery and heat on a mid-range device.
2. **Distill longer and with more knowledge data.** ours15-kd saw only 115M tokens (the 3B cut saw 187M and was still improving), and knowledge is its weakest area. More fact-heavy data should help most.
3. **Trim the vocabulary.** The 151,936-token embedding is 233M of ours15-kd's 883M parameters (26%). Keeping only the tokens needed for the target languages could cut the file by about 100 MB (our estimate), which leaves room for a wider MLP at the same size.
4. **Reach 3 bits safely.** Plain 3-bit quantization breaks these models, but quantization-aware training or importance-matrix quantization could make it work and bring the file near 450 MB (our estimate).
5. **Fix the runaways.** Add training data that rewards stopping cleanly, so the model never gets stuck repeating itself.
6. **Search the pruning shape.** We used one uniform width for every layer. A width search, or removing a few layers on top of the width cut, could find a better model at the same size.

## 10. How to try the models

The models are on Hugging Face at <https://huggingface.co/Arsh1978/qwen2.5-3b-compressed-kd>, and `python scripts/download_our_models.py` downloads them into `models/` and checks their sha256.

The local demo (`demo/app.py`) runs any of the GGUF files on the CPU and compares two models side by side on the same question: for example the original 3B against ours44-kd, both at Q4_K_M. It streams both answers, shows time to first token, generation speed, total time, peak RAM and CPU use for each, and marks answers to the 32 built-in benchmark questions as correct or wrong with the benchmark's own scoring rules.

```bash
python demo/app.py
```

Then open http://127.0.0.1:7860. The README section "Local demo" explains the setup (llama.cpp release b12808 and the GGUF files, which the README explains how to get or rebuild and check against `checksums/SHA256SUMS.txt`).
