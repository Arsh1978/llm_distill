# Compressing Qwen2.5-3B-Instruct for edge devices

This repository holds the code, evaluation data and results of an engineering challenge: take an open-weight LLM, make it structurally smaller and faster, and keep as much of its reasoning ability as possible. The long-term target is a model of 300 to 700 MB that runs locally on a phone.

Starting from **Qwen2.5-3B-Instruct**, we built two models:

1. **ours44-kd (1.73B parameters).** Every MLP block of the 3B is cut from 11,008 to 4,864 neurons, which removes 44% of all parameters. The model is then recovered with LoRA and with full-parameter logit distillation from the original 3B on 187M tokens. At 4-bit (Q4_K_M) it is a 1.11 GB file.
2. **ours15-kd (0.88B parameters), the edge model.** The official Qwen2.5-1.5B-Instruct is pruned with the same method (MLP 8,960 to 3,840 neurons, 43% of parameters removed) and distilled from the 3B on 115M tokens. At Q4_K_M it is a **0.59 GB** file, inside the 300 to 700 MB target.

Nothing here needs custom code at inference time. Both models keep the standard Qwen2 architecture (fewer MLP neurons, everything else unchanged), so they load in Hugging Face transformers, vLLM and llama.cpp as they are.

## Results at a glance

Accuracy is measured on 700 fixed questions of instruction following (IFEval), math (GSM8K), logic and multistep reasoning (BIG-Bench Hard), scored by code against known answers. Speed is measured on a laptop CPU (AMD Ryzen 5 5600U, 6 threads) with llama.cpp, generating 256 tokens per request.

| Model | Parameters | Q4_K_M file | Accuracy, full precision | Accuracy, Q4_K_M | CPU speed, Q4_K_M | Peak RAM, Q4_K_M |
|---|---|---|---|---|---|---|
| Original Qwen2.5-3B-Instruct | 3.09B | 1.93 GB | 71.4% | 70.3% | 12.4 tokens/s | 4.20 GB |
| **ours44-kd** (3B, 44% pruned + distilled) | 1.73B | 1.11 GB | 59.9% | **61.1%** | **18.0 tokens/s** | 2.60 GB |
| Official Qwen2.5-1.5B-Instruct | 1.54B | 0.99 GB | 55.0% | 53.4% | 22.3 tokens/s | 2.37 GB |
| **ours15-kd** (1.5B, 43% pruned + distilled) | 0.88B | **0.59 GB** | 51.3% | **48.6%** | **32.1 tokens/s** | **1.62 GB** |
| Official Qwen2.5-0.5B-Instruct | 0.49B | 0.40 GB | 36.1% | 33.7% | 50.6 tokens/s | 0.77 GB |

What these numbers say:

1. **ours44-kd beats the official 1.5B** by 7.7 points at Q4_K_M (61.1% against 53.4%, exact McNemar p = 0.0006) and by 4.9 points at full precision (p = 0.03). It is 12% larger in parameters and 12% larger as a Q4 file.
2. **Against the original 3B**, ours44-kd keeps 87% of the 3B's Q4 accuracy with 56% of its parameters, runs 1.45 times faster on the CPU, and needs 38% less RAM.
3. **ours15-kd is the best model we measured inside 300 to 700 MB.** It scores 14.9 points above the official 0.5B at Q4 (p < 0.0001). Squeezing the official 1.5B to 3 bits instead (Q3_K_M, 0.82 GB, so still too big) gives 44.9%, below ours15-kd's 48.6% (p = 0.12).
4. **Speed on the laptop CPU**: from the original 3B in plain PyTorch (1.40 tokens/s, 12.9 GB RAM) to ours44-kd at Q4 in llama.cpp (18.0 tokens/s, 2.6 GB) is 12.9 times faster with one fifth of the memory. Section [Where the speedup comes from](#where-the-speedup-comes-from) splits this into runtime, pruning and quantization.

## Contents

1. [Repository layout](#repository-layout)
2. [Models and checksums](#models-and-checksums)
3. [Quick start](#quick-start)
4. [Local demo](#local-demo)
5. [How the work was done](#how-the-work-was-done)
6. [Full results](#full-results)
7. [Pruning a big model or distilling a small one](#pruning-a-big-model-or-distilling-a-small-one)
8. [Limitations](#limitations)
9. [Reproducing everything](#reproducing-everything)
10. [Script reference](#script-reference)
11. [Result files](#result-files)
12. [Licenses](#licenses)

## Repository layout

| Path | What it holds |
|---|---|
| `scripts/` | All Python code: analysis, pruning, data generation, recovery training, evaluation, benchmarks. Every script starts with a docstring that explains what it does and how to call it. |
| `demo/` | The local demo: a web page that runs the original and the compressed models side by side on the CPU (see [Local demo](#local-demo)). |
| `pipelines/` | The shell scripts that ran each stage on the GPU server and on the laptop, in order (`00_` to `08_`, plus two `laptop_` scripts). `env.sh` holds the shared paths and helpers. |
| `data/` | Evaluation sets, speed prompts, and the LoRA training data (`distill.jsonl`). The 1.5 GB distillation corpus is not in git; it is rebuilt by `scripts/build_kd_mix.py`. |
| `results/` | Every evaluation output (per question and summary), training logs, benchmark tables. See [Result files](#result-files). |
| `checksums/` | sha256 and sizes of every model file, plus checksums and statistics of the distillation corpus. |
| `docs/technical_report.md` | The full technical report: method, every result, trade-offs and answers to the presentation questions. |
| `docs/layer_pruning_report.md` | The first write-up: architecture analysis and the failed attempt at removing whole layers. |
| `reports/`, `research_notes/` | The literature review on structured pruning that guided the method choice. |
| `notebooks/` | The Colab and Kaggle notebooks used before we moved to a dedicated GPU server. |
| `requirements.txt`, `requirements-vllm.txt` | Python packages for the training and evaluation environments. |

Model weights are not stored in git. Section [Models and checksums](#models-and-checksums) explains how to get them and how to check them.

## Models and checksums

| Name in this repo | Folder or file | What it is |
|---|---|---|
| `qwen2.5-3b-instruct` | `models/qwen2.5-3b-instruct/` | Original model and teacher. Hugging Face `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. |
| `qwen2.5-1.5b-instruct` | `models/qwen2.5-1.5b-instruct/` | Official 1.5B, used as a reference and as the starting point of ours15-kd. `Qwen/Qwen2.5-1.5B-Instruct`, downloaded on 27 Nov 2026. |
| `qwen2.5-0.5b-instruct` | `models/qwen2.5-0.5b-instruct/` | Official 0.5B reference. `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775`. |
| `kdbig_w4864` / `ours44-kd` | `models/kdbig_w4864/` and `models/gguf/ours44-kd-*.gguf` | Our 1.73B model: 3B with MLP width 4,864, LoRA recovered, then distilled on 187M tokens. |
| `kd15_w3840` / `ours15-kd` | `models/kd15_w3840/` and `models/gguf/ours15-kd-*.gguf` | Our 0.88B edge model: 1.5B with MLP width 3,840, distilled on 115M tokens. |

**Downloading the official models.** `python scripts/download_models.py` downloads all three into `models/` (pinned revisions where we have them). Add `3b`, `1.5b` or `0.5b` to download only some.

**Getting our models.** Our models are on Hugging Face: **<https://huggingface.co/Arsh1978/qwen2.5-3b-compressed-kd>**. The repo holds both compressed models as Q4_K_M and Q8_0 GGUF files and as bf16 safetensors folders, plus the unmodified official 3B, 1.5B and 0.5B at Q4_K_M for side by side comparison. Download them into `models/` with:

```bash
python scripts/download_our_models.py           # Q4_K_M files of our two models and the three originals (5.0 GB)
python scripts/download_our_models.py q8 hf     # everything: adds the Q8_0 GGUFs and the safetensors folders (13 GB)
```

The script puts each file where the rest of the repo expects it (`models/gguf/`, `models/kdbig_w4864/`, `models/kd15_w3840/`) and checks every file against `checksums/SHA256SUMS.txt`. Run it with `-h` for the other options.

The models can also be regenerated with the pipelines (see [Reproducing everything](#reproducing-everything)). Every file we produced is listed with its sha256 in `checksums/SHA256SUMS.txt` and its size in bytes in `checksums/SIZES.txt`. Each hash was computed twice: on the GPU server that made the file, and again on the laptop after download or after an independent local rebuild. All of them matched. To check your files by hand:

```bash
cd models
sha256sum -c ../checksums/SHA256SUMS.txt --ignore-missing
```

GPU training is not bit-for-bit deterministic across hardware and library versions, so a model retrained from scratch will be very close to ours but will not reproduce these exact hashes. The GGUF conversion and quantization steps are deterministic: from our `model.safetensors`, the same llama.cpp versions give byte-identical GGUF files (we verified this on two machines).

The main files:

| File | Size | sha256 |
|---|---|---|
| `kdbig_w4864/model.safetensors` (bf16) | 3,454,017,952 bytes | `8b17a16f8daca3f81b41299ddd79ab21ee68c0c5ddd355f4d2ae9bb63544928b` |
| `kd15_w3840/model.safetensors` (bf16) | 1,766,261,248 bytes | `cb9e21decc85633bf65ff55e73b399a2e6ab70e2d1258053e3de4c1874253710` |
| `gguf/ours44-kd-Q4_K_M.gguf` | 1,107,098,144 bytes | `466ad2038ed33268a570dc405a03f7615de73619ac7506a9c074b1f0c1666e12` |
| `gguf/ours15-kd-Q4_K_M.gguf` | 586,073,760 bytes | `114a78e2e4fca06b38ddc7d401a5866e21cd81b5ba1f9a968870af319f63fbca` |

## Quick start

Run one of the models on a CPU and ask it a question (no GPU needed):

1. Install Python 3.11 or 3.12, then `pip install -r requirements.txt`.
2. Run `python scripts/download_our_models.py` to download the GGUF files into `models/gguf/` from Hugging Face and check them (or build them yourself with `pipelines/laptop_build_gguf.sh`).
3. Download the llama.cpp release b12808 for your system from <https://github.com/ggml-org/llama.cpp/releases/tag/b12808> and start its server:
   ```bash
   llama-server -m models/gguf/ours15-kd-Q4_K_M.gguf -t 6 -c 4096 --port 8090
   ```
4. Open <http://127.0.0.1:8090> in a browser and chat, or send a request to `http://127.0.0.1:8090/v1/chat/completions` (OpenAI format).

To score a model on the 700 questions through that server (this takes a few hours on a laptop CPU, a few minutes on a GPU):

```bash
cd scripts
python run_eval.py ../models/gguf/ours15-kd-Q4_K_M.gguf my_run --eval-set eval_set_rif700.jsonl \
    --server http://127.0.0.1:8090 --workers 1 --tokenizer ../models/kd15_w3840
```

The answers go to `results/eval_my_run.jsonl` and the scores to `results/eval_my_run_summary.json`.

## Local demo

`demo/app.py` is a small local web app for trying the original and the optimized models side by side. Everything runs on your own CPU through llama.cpp; nothing is sent over the internet.

**Setup** (once):

1. `pip install -r requirements.txt` (the demo itself only needs `psutil` and `requests`; `lm-eval` is used to check IFEval answers).
2. Download the llama.cpp release b12808 for your system from <https://github.com/ggml-org/llama.cpp/releases/tag/b12808> and unzip it into `tools/llama-b12808-cpu/` (or point to it with `--llama-bin`).
3. Run `python scripts/download_our_models.py` (add `q8` for the Q8_0 files). It downloads the original 3B, ours44-kd, ours15-kd and the official 1.5B and 0.5B into `models/gguf/` and checks them. The demo shows every known file it finds in that folder, so f16 or Q8_0 files you built yourself appear too.

**Run it:**

```bash
python demo/app.py
```

Then open <http://127.0.0.1:7860>. Options: `--threads` (CPU threads per model, default the number of physical cores), `--max-loaded` (models kept in memory at once, default 2), `--port`, `--ctx`, `--llama-bin`.

**Using it:**

| Part of the page | What it does |
|---|---|
| Two model pickers | Choose a model for the left and the right side, for example the original 3B at Q4_K_M against ours44-kd at Q4_K_M. Under each picker you see its file size, its accuracy on the 700-question benchmark and its measured CPU speed. The right side can be switched off. |
| Example questions | 32 questions from the final benchmark (8 each of math, logic, multistep and IFEval instruction following), or type your own. |
| Ask | Both models answer the same question. Answers stream in as they are generated. |
| One after the other / both at once | Run one after the other for fair speed numbers (each model gets the whole CPU), or at the same time to save waiting. |
| Measurements | Under each answer: time to first token, generation speed, prompt speed, total time, tokens generated, peak RAM and CPU use of that model's llama.cpp process, and the load time on the first question. |
| Answer check | For example questions, the answer is checked with the same rules as the benchmark (`scripts/run_eval.py`) and marked correct or wrong, with the expected answer shown. An edited example is not checked. |
| Stop, Unload all models | Stop cancels the answers in progress. Unload frees the memory of every loaded model. |

Each model runs in its own `llama-server` process on a local port (8101 and up), started the first time you use it. When a third model is needed, the least recently used one is stopped. Decoding is the same as in the benchmark: Qwen's chat template, greedy, repetition penalty 1.05, no prompt cache. On our laptop (Ryzen 5 5600U, 6 threads) the demo measured 11.2 tokens/s for the original 3B at Q4_K_M, 18.5 for ours44-kd at Q4_K_M and 40.1 for ours15-kd at Q4_K_M on short questions. The benchmark tables below give 12.4, 18.0 and 32.1 tokens/s as medians over short and long prompts; for ours15-kd, `llama-bench` alone gives 41.0. Server logs go to `demo/logs/`.

### Demo API

The web page uses a small HTTP API on the same port, which you can also call directly. It needs no API key and listens only on `127.0.0.1`.

| Method and path | What it does |
|---|---|
| `GET /api/models` | The models found in `models/gguf/`, with file size, benchmark accuracy, CPU speed and whether each is loaded |
| `GET /api/examples` | The 32 example questions with their expected answers |
| `POST /api/generate` | Asks one model a question and streams the answer as server-sent events |
| `POST /api/unload` | Stops every loaded model and frees its memory |

`POST /api/generate` takes a JSON body with `model` (a key from `/api/models`, such as `ours44-kd-Q4_K_M`), `prompt`, and optionally `max_tokens` (default 1024) and `example_id` (to have the answer checked). It returns a stream of `data: {...}` lines: `status` messages while the model loads, one `token` event per piece of text, and a final `done` event with the measurements (`ttft_s`, `total_s`, `gen_tok_s`, `prompt_tok_s`, `gen_tokens`, `peak_ram_gb`, `cpu_percent` and more) and, for example questions, the check result. Errors come as an `error` event.

Example requests (start the demo first; in Windows cmd, write the JSON with `\"` instead of the single quotes):

```bash
curl http://127.0.0.1:7860/api/models

curl -N http://127.0.0.1:7860/api/generate -H "Content-Type: application/json" \
     -d '{"model": "ours15-kd-Q4_K_M", "prompt": "A shop sells pens at 3 for $4. How much do 12 pens cost? End with Final answer: <number>", "max_tokens": 256}'

curl -X POST http://127.0.0.1:7860/api/unload
```

The end of the stream from that request on our laptop:

```
data: {"type": "token", "text": "."}

data: {"type": "done", "metrics": {"ttft_s": 0.19, "total_s": 4.14, "prompt_tokens": 57, "prompt_tok_s": 345.7, "gen_tokens": 139, "gen_tok_s": 35.0, "stopped_at_limit": false, "load_s": 1.1, "peak_ram_gb": 1.11, "cpu_percent": 593, "cpu_cores": 12}, "check": null}
```

To use a model from your own code without the demo, start `llama-server` as in [Quick start](#quick-start) and use its OpenAI compatible endpoint:

```bash
curl http://127.0.0.1:8090/v1/chat/completions -H "Content-Type: application/json" \
     -d '{"messages": [{"role": "user", "content": "What is 17 * 23?"}], "temperature": 0, "repeat_penalty": 1.05}'
```

## How the work was done

### 1. The starting model and where its parameters are

Qwen2.5-3B-Instruct is a decoder-only transformer with 36 layers, hidden size 2,048, a SwiGLU MLP of width 11,008, grouped-query attention with 16 query heads and 2 key/value heads (head size 128), a vocabulary of 151,936 tokens, and an input embedding shared ("tied") with the output layer. It has 3,085,938,688 parameters, 6.17 GB in bf16. `scripts/analyze_architecture.py` counts where they sit:

| Component | Parameters | Share |
|---|---|---|
| MLP (gate, up, down) in 36 layers | 2,434,793,472 | 78.9% |
| Attention (q, k, v, o with biases) in 36 layers | 339,830,784 | 11.0% |
| Embedding, tied with the output layer | 311,164,928 | 10.1% |
| RMSNorm weights | 149,504 | about 0% |

Three conclusions shaped everything after this. Any large cut has to come from the MLP, because it holds 79% of the weights. Pruning attention heads saves little: attention is only 11% of the model, and with grouped-query attention each key/value head serves 8 query heads. Removing whole layers has a ceiling, because the 10% embedding never shrinks; removing a quarter of the layers removes only 22.5% of the parameters.

### 2. How models are evaluated

The assignment asks for objective questions with expected answers and reproducible scoring, never a judgement of the model's explanation. Every evaluation follows the same rules:

1. **Greedy decoding** with the model's own chat template. Each prompt asks for a final line `Final answer: ...`, and only that line is scored. The reasoning text before it is never graded.
2. **Scoring by code**: numeric match for GSM8K and multistep arithmetic, exact word or option match for BIG-Bench Hard, the official IFEval checks (from `lm-eval`) for instruction following, the letter for ARC.
3. **Generous token limits** (4,096 tokens, about 9 times the original model's longest answer). An answer that still reaches the limit is rerun with 8,192; if it hits that too it is counted wrong and reported as a **runaway** (a model stuck repeating itself).
4. **The same settings in every engine** (Hugging Face, vLLM, llama.cpp), including the repetition penalty of 1.05 from Qwen's own generation config. With that, the three engines score the original 3B within 0.2 points of each other (74.7%, 74.9% and 74.7% on the 700-question set), so results from different engines can be compared.
5. **Paired significance tests.** Two models are compared question by question with an exact McNemar test. One standard error on 700 questions near 60% accuracy is about 1.9 points.
6. **Deterministic scoring.** The IFEval checks have two random parts: the language detector (`langdetect`) and a few official items with an invalid argument (for example the letter `#` in a letter-count check), for which `lm-eval` picks a random replacement. Scoring the same answers three times gave 138, 140 and 139 correct. `scripts/run_eval.py` now seeds both, so the same answers always get the same score. Rescoring all saved answers with the fixed scorer moved a few reported numbers, none by more than 0.2 points.

There are three question sets, all built with a fixed seed from public test splits that are never used for training:

| File | Questions | Contents | Used for |
|---|---|---|---|
| `data/eval_set.jsonl` | 50 | 15 math (GSM8K), 15 logic (BBH), 10 multistep (BBH), 10 knowledge and instruction following (ARC plus 5 hand-written checks) | The layer pruning tests and the first strategy comparison. It matches the brief's minimum, but one question is 2 points, too coarse to rank close candidates. |
| `data/eval_set_700.jsonl` | 700 | 150 GSM8K, 150 BBH logic, 100 BBH multistep, 150 ARC-Challenge (knowledge), 150 IFEval | Stages A, B and C of the 3B and the training checkpoints. Keeps the 45 benchmark items of the 50-question set. |
| `data/eval_set_rif700.jsonl` | 700 | 250 IFEval, 150 GSM8K, 200 BBH logic, 100 BBH multistep. No knowledge questions. | The final benchmark ("reasoning and instruction following"), all precisions, all models. It is `eval_set_700` minus ARC plus 150 new questions from the same sources (`eval_set_rif_new150.jsonl`). Knowledge (ARC) is reported separately. |

BBH logic covers `logical_deduction_three_objects`, `boolean_expressions` and `web_of_lies`; BBH multistep covers `multistep_arithmetic_two` and `tracking_shuffled_objects_three_objects`.

A second, cheaper signal guided the pruning decisions: **self perplexity**. The original 3B answers a set of GSM8K-train and ARC-train prompts and only its correct answers are kept (282 of 320). A model's perplexity on 70 held-out answers from that set measures how well it can still produce the original model's reasoning. It ranked pruning candidates correctly where perplexity on generic text ranked them almost backwards (see step 4).

### 3. First attempt: removing whole layers did not work

The first attempt removed 8 of the 36 layers (20% of parameters). `scripts/compare_layer_selection.py` tried four ways to choose them and measured each pruned model:

| How the 8 layers were chosen | Layers removed | Perplexity on held-out text (original 5.58) |
|---|---|---|
| Lowest Block Influence, 1 minus cos(h_in, h_out) (ShortGPT) | 2, 3, 19 to 23, 34 | 18.51 |
| Same, but layers 0 to 3 protected | 17 to 23, 34 | 15.11 |
| Contiguous block with the smallest angular distance (Gromov et al. 2024) | 16 to 23 | 10.12 |
| The 8 layers whose single removal hurt least | 3 to 7, 10, 17, 19 | 38.76 |

On the 50 questions the original scored 88%, the Block Influence choice 10%, and the best block 14%. The block-pruned model still wrote fluent text, but its arithmetic chains broke and it often never wrote the final answer. Two lessons came out of this. Per-layer scores mislead: layers 2 and 3 barely change the direction of the hidden state, yet removing them broke the model, because (as `scripts/massive_activations.py` later showed) from layer 2 on the first token carries values near 2,900 against 11 to 21 elsewhere, and those layers create them. And layer damage does not add up: the 8 individually cheapest layers were the worst set together. Details are in `docs/layer_pruning_report.md`.

### 4. Seven strategies at the same 20% budget

A literature review (`reports/LLM structured pruning strategies.md`) pointed to two things: reasoning is the first ability lost to pruning, and the calibration data matters more than the pruning formula, with the model's own answers working best. Seven strategies were implemented in `scripts/pruning.py` and compared at about 20% of parameters removed, before any recovery training:

| Strategy | Generic ppl | Self ppl | 50 questions |
|---|---|---|---|
| Original 3B | 5.58 | 1.214 | 88% |
| Depth: 8-layer block 16 to 23 | 10.12 | 2.206 | 14% |
| Depth: same block plus a linear map folded into layer 15 (ReplaceMe) | 10.99 | 1.744 | 26% |
| Depth: greedy removal measured on self answers | 14.63 | 2.057 | 22% |
| Hybrid: 4-layer block plus MLP to 9,472 with compensation | 10.63 | 1.727 | 26% |
| Width: MLP to 8,192, Minitron importance, generic calibration text | 9.67 | 1.605 | 52% |
| Width: MLP to 8,192, Minitron importance, self calibration | 11.34 | 1.414 | 64% |
| **Width: MLP to 8,192, Minitron importance, least-squares compensation, self calibration** | 13.74 | **1.383** | **70%** |

Width pruning beat depth pruning by a wide margin at the same size. Calibrating on the model's own answers beat generic text by 12 points, even though generic perplexity said the opposite; self perplexity agreed with the accuracy ranking, so it became the selection metric. Least-squares compensation added 6 more points. At deeper cuts the gap grew: at 45% removed, depth pruning scored 2% and width pruning with compensation 44%.

### 5. The pruning method we kept

Every MLP neuron j in a layer has three weights: a row of `gate_proj`, a row of `up_proj`, and a column of `down_proj`. Removing a neuron removes all three. The method (`scripts/pruning.py`, called through `scripts/run_pruning_experiment.py`):

1. **Calibration data.** The model to be pruned answers GSM8K-train and ARC-train prompts, and only its correct answers are kept (`scripts/make_self_calibration.py`). Activations are collected on the answer tokens only.
2. **Importance (Minitron).** For neuron j the score is the size of its activation at the input of `down_proj`, act_fn(gate) times up, taken as the L2 norm over the batch and averaged over sequence positions. Neurons that are rarely active contribute little to the output.
3. **Uniform width.** Every layer keeps the same number of neurons (its own most important ones), so the config stays a single `intermediate_size` and the model stays a standard Qwen2. The widths are multiples of 256, which keeps llama.cpp's quantization blocks and GPU kernels efficient.
4. **Least-squares compensation** (in the style of FASP and SlimGPT). After removing neurons, `down_proj` is refitted on the kept neurons so that the MLP output matches the original MLP output on the calibration data: minimize the squared error between W_new times the kept activations and the original output, with a small ridge term (1e-3). The fitted matrix simply replaces `down_proj`, so no parameters are added. For the 1.5B this solve runs in float64 (`--ls-fp64`): a few "massive" neurons there have activation energies near 2e9, and in float32 the Gram matrix loses positive definiteness and the solver fails.

Two pruning levels became models:

| Model | Layers | MLP width | Parameters | Removed |
|---|---|---|---|---|
| 3B cut (ours44) | 36 | 11,008 to 4,864 | 3,085,938,688 to 1,726,984,192 | 44.04% |
| 1.5B cut (ours15) | 28 | 8,960 to 3,840 | 1,543,714,304 to 883,111,424 | 42.79% |

For ours44, the MLP shrinks by 55.8% (2.43B to 1.08B parameters) while attention, embedding and the layer count are unchanged. We also built 20% and 35% versions of the 3B (widths 8,192 and 6,144) and carried all three through LoRA recovery before choosing the 44% cut for the big distillation run, because it is the deepest cut and the only one that competes with the official 1.5B in size.

### 6. Recovery training

Pruning the 3B to 44% dropped it from 74.9% to 41.1% on the 700 questions. Recovery happened in three rounds, each one fixing what the previous one exposed.

**Round 1: LoRA self distillation** (`scripts/recover_lora.py`, data from `scripts/make_distill_data.py`). The original 3B answered 5,497 prompts (GSM8K train, ARC train, generated logic puzzles, Alpaca instructions, short exact-output tasks), and 4,559 correct and finished answers were kept (`data/distill.jsonl`). Each pruned model was trained to reproduce those answers with LoRA of rank 16 on every linear layer, learning rate 2e-4, effective batch 16, one epoch, then the adapter was merged so the model keeps its size. This raised the 44% model from 41.1% to 47.4%.

**Round 2: logit distillation on 5.6M tokens** (`scripts/recover_kd.py`). Instead of copying the teacher's text, the student now matches the teacher's full probability distribution over all 151,936 tokens at every answer position. The teacher runs live on the same GPU; its probabilities are never stored (for 187M tokens they would take about 57 PB). This raised logic and math, but instruction following fell from 40 to 26 of 150: the 5.6M tokens came from five narrow sources with almost no constraint-following data.

**Round 3: logit distillation on 187M tokens** (`scripts/build_kd_mix.py` and `scripts/recover_kd_big.py`). The fix was data. The corpus mixes 11 groups of public instruction data, chosen to cover everything the student must keep:

| Group | Source | Tokens |
|---|---|---|
| General chat | Tulu-3 SFT (WildChat, FLAN v2, No Robots, OASST1, SciRIFF, TableGPT) and SmolTalk (magpie-ultra, OpenHermes, rewrite, summarize, explore, systemchats, everyday) | 95.0M |
| Math | Tulu-3 math, SmolTalk NuminaMath-CoT, MetaMathQA | 50.0M |
| Instruction following | Tulu-3 persona instruction following, SmolTalk smol-constraints | 15.2M |
| Knowledge text | FineWeb-Edu sample-10BT, in pieces of up to 2,048 tokens | 10.0M |
| Code | Tulu-3 code | 8.0M |
| Safety | Tulu-3 safety | 4.0M |
| Our own teacher answers | The 18,496 answers generated for round 2 | 5.0M |
| **Total** | 343,739 examples | **187.2M** (131.1M on answer tokens) |

Every example passes four filters: at least 90% ASCII, valid chat format within 2,048 tokens, not a duplicate, and no overlap with any evaluation question. The leakage check indexes all 4,352 questions from every evaluation source (GSM8K test, ARC-Challenge test, the 5 BBH subsets, all 541 IFEval prompts, the held-out calibration prompts) as 92,011 word 13-grams, and matches short questions as whole strings. It dropped 18,760 training examples, most of them (16,349) from smol-constraints, which reuses IFEval's constraint sentences. Exact per-group counts are in `checksums/kd_mix.stats.json`.

The training setup:

| Setting | Value |
|---|---|
| Loss | 0.9 times KL(teacher ‖ student) plus 0.1 times cross-entropy, temperature 1, on answer tokens only, full vocabulary. Every token of a step has the same weight. Temperature 2 was tried and was worse. |
| Trainable | All weights except the tied embedding (1.42B for ours44, 0.65B for ours15) |
| Precision | fp32 master weights, bf16 autocast, fp32 output layer and loss |
| Optimizer | 8-bit AdamW, betas (0.9, 0.95), gradient clipping at 1.0 |
| Learning rate | 3e-5: 50 warm-up steps, constant, then linear decay to 0 over the last 20% of steps |
| Batch | 16 rows of 4,096 tokens (65,536 tokens per step). Examples are packed into rows with a block-diagonal attention mask and restarting positions, so examples never see each other. |
| Attention | flex_attention with fixed shapes (about 1.8 times faster than sdpa here) |
| ours44 run | 2,877 steps, one epoch of the 187M tokens, about 5,500 tokens/s, 40.3 GiB peak, 9.5 hours on one L40S |
| ours15 run | 1,767 steps on a random 115M-token subset (211,339 whole examples, seed 1), about 7,450 tokens/s, 26.2 GiB peak, 4.3 hours |

Before any long run, `--selftest` checks the training code against independent references, and the run only starts if every check passes: packed rows give the same loss as separate examples; our cross-entropy equals Hugging Face's; the teacher's KL to itself is 0; chunked and unchunked loss and gradients agree in fp32; flex_attention equals sdpa; multi-turn chats put the loss on exactly the assistant tokens; and stopping then resuming restores model, optimizer, scheduler and data order exactly. Training runs in four segments with a resumable state and an evaluation after each.

How the held-out numbers moved (KL to the teacher on 32 held-out rows of the corpus, and self perplexity):

| Checkpoint | ours44: KL | ours44: self ppl | ours15: KL | ours15: self ppl |
|---|---|---|---|---|
| Start | 0.225 | 1.468 | 0.356 | 1.973 |
| 25% | 0.108 | 1.422 | 0.177 | 1.571 |
| 50% | 0.096 | 1.393 | 0.160 | 1.522 |
| 75% | 0.089 | 1.378 | 0.151 | 1.509 |
| Final | 0.076 | 1.355 | 0.139 | 1.483 |

ours15 skipped the LoRA round and went straight from pruning to logit distillation.

### 7. Quantization

The bf16 checkpoints are converted to GGUF f16 with llama.cpp's `convert_hf_to_gguf.py` (commit 8e23278) and quantized with `llama-quantize` (build b12808) to Q8_0 (8.5 bits per weight) and Q4_K_M (about 5.1 bits per weight on average, because it keeps sensitive tensors such as the embedding at 6 bits). Conversion is lossless: ours44 scores 60.3% as f16 GGUF in llama.cpp and 60.6% in vLLM on the same 700 questions. The GGUF evaluations ran in llama.cpp's official CUDA server image, pinned by digest.

## Full results

### Stages A, B and C (the brief's three mandatory stages)

On `eval_set_700.jsonl` (with knowledge questions), full precision in vLLM:

| Stage | Model | Overall | Instruction | Knowledge | Logic | Math | Multistep | Runaways |
|---|---|---|---|---|---|---|---|---|
| A | Original 3B | 74.9 | 56.7 | 83.3 | 72.0 | 90.0 | 71.0 | 5 |
| B | 3B, MLP 8,192 (20% removed) | 59.1 | 40.7 | 67.3 | 60.7 | 77.3 | 45.0 | 23 |
| B | 3B, MLP 6,144 (35% removed) | 48.7 | 31.3 | 55.3 | 56.7 | 66.7 | 26.0 | 38 |
| B | 3B, MLP 4,864 (44% removed) | 41.1 | 25.3 | 47.3 | 49.3 | 54.0 | 24.0 | 31 |
| C | 20% + LoRA | 61.9 | 38.0 | 70.0 | 69.3 | 83.3 | 42.0 | 14 |
| C | 35% + LoRA | 51.4 | 35.3 | 55.3 | 60.7 | 66.7 | 33.0 | 8 |
| C | 44% + LoRA | 47.4 | 26.7 | 48.7 | 60.0 | 63.3 | 34.0 | 28 |
| C | 44% + LoRA + logit distillation, 5.6M tokens | 50.0 | 17.3 | 52.7 | 67.3 | 70.7 | 38.0 | 13 |
| C | **44% + LoRA + logit distillation, 187M tokens (ours44-kd)** | **60.6** | 55.3 | 63.3 | 62.7 | 71.3 | 45.0 | 15 |
| ref | Official 1.5B | 60.1 | 39.3 | 69.3 | 64.7 | 74.7 | 49.0 | 5 |

Pruning 44% of the 3B cost 33.8 points (74.9 to 41.1). Recovery won back 19.5 of them, 58% of the loss. Instruction following came back almost completely (55.3 against the 3B's 56.7). Knowledge recovered slowest: facts are stored mostly in MLP weights, and the MLP lost 56% of its width.

For the edge model, on `eval_set_rif700.jsonl`:

| Stage | Model | Overall | Instruction | Logic | Math | Multistep | Runaways |
|---|---|---|---|---|---|---|---|
| A | Official 1.5B | 55.0 | 39.6 | 62.5 | 74.7 | 49.0 | 7 |
| B | 1.5B, MLP 3,840 (43% removed) | 24.9 | 18.0 | 36.0 | 31.3 | 10.0 | 61 |
| C | after 25% of distillation | 42.7 | 40.8 | 52.0 | 46.7 | 23.0 | 35 |
| C | after 50% | 46.6 | 40.8 | 53.5 | 54.0 | 36.0 | 27 |
| C | after 75% | 47.1 | 44.0 | 55.5 | 54.7 | 27.0 | 46 |
| C | **final (ours15-kd)** | **51.3** | **44.8** | 56.5 | 61.3 | 42.0 | 26 |

Pruning cost 30.1 points and distillation recovered 26.4 of them (88%). ours15-kd ends 3.7 points under its own parent model while being 43% smaller, and it is 5.2 points better than the parent at instruction following, because the teacher is the stronger 3B.

### Accuracy at every precision

On `eval_set_rif700.jsonl`. Full precision in vLLM, Q8_0 and Q4_K_M in llama.cpp. All saved answers rescored with the deterministic scorer (`scripts/analyze_bench.py`, output in `results/bench_accuracy_all.json`).

| Model | Precision | Overall | Instruction | Logic | Math | Multistep | Runaways |
|---|---|---|---|---|---|---|---|
| Original 3B | full | 71.4 | 60.0 | 71.5 | 90.7 | 71.0 | 10 |
| Original 3B | Q8_0 | 71.7 | 58.8 | 74.5 | 88.7 | 73.0 | 5 |
| Original 3B | Q4_K_M | 70.3 | 57.6 | 76.5 | 85.3 | 67.0 | 5 |
| ours44-kd | full | 59.9 | 56.0 | 63.0 | 72.0 | 45.0 | 25 |
| ours44-kd | Q8_0 | 59.3 | 52.4 | 66.0 | 73.3 | 42.0 | 18 |
| ours44-kd | Q4_K_M | 61.1 | 50.8 | 69.0 | 75.3 | 50.0 | 24 |
| Official 1.5B | full | 55.0 | 39.6 | 62.5 | 74.7 | 49.0 | 7 |
| Official 1.5B | Q4_K_M | 53.4 | 38.4 | 63.5 | 72.0 | 43.0 | 8 |
| Official 1.5B | Q3_K_M | 44.9 | 35.2 | 52.5 | 60.7 | 30.0 | 11 |
| ours15-kd | full | 51.3 | 44.8 | 56.5 | 61.3 | 42.0 | 26 |
| ours15-kd | Q8_0 | 50.3 | 45.6 | 53.0 | 61.3 | 40.0 | 16 |
| ours15-kd | Q4_K_M | 48.6 | 42.8 | 55.5 | 56.7 | 37.0 | 19 |
| Official 0.5B | full | 36.1 | 29.6 | 47.0 | 43.3 | 20.0 | 30 |
| Official 0.5B | Q4_K_M | 33.7 | 27.6 | 43.5 | 42.0 | 17.0 | 32 |

Knowledge (150 ARC-Challenge questions, from the 700-question set): original 3B 83.3% (Q4: 79.3%), ours44-kd 63.3% (Q4: 62.7%), official 1.5B 69.3% (Q4: 72.0%), ours15-kd 46.7%.

How to read the 4-bit results. For the 3B and ours44-kd, Q4_K_M costs nothing measurable (McNemar p = 0.56 and p = 0.52 against full precision). For ours15-kd, Q4_K_M costs 2.7 points, which is not significant either (p = 0.20). The 3B and the 1.5B at Q4_K_M reuse the answers of 550 shared questions from the 700-question set run (same file, server image and settings) and ran only the 150 new ones. ours44-kd at Q4 was rerun on all 700 to test that reuse: 66 of the 550 shared answers changed, and the score moved from 61.82% to 61.45% (p = 0.90), so the reuse is sound.

At 3 bits the picture changes. Our 3B cut at Q3_K_M (0.94 GB) failed to finish 312 of 700 answers, so we stopped that run: 3 bits is too aggressive for it.

### Speed and memory on the laptop CPU

AMD Ryzen 5 5600U (6 cores, 12 threads), 24 GB RAM, Windows 11, llama.cpp b12808 CPU build, 6 threads, context 4,096. Twenty fixed prompts (`data/speed_prompts.json`): ten short (64 to 154 tokens) and ten long (about 1,000 to 1,078 tokens), sent one at a time, each generating exactly 256 tokens, prompt cache off, two warm-up requests not counted. Values are medians. `pp512` and `tg128` come from `llama-bench` (prompt processing of 512 tokens and generation of 128 tokens, 3 repetitions).

| Model | File | Time to first token, short / long prompt | Prompt speed (long) | Generation speed | Total time, short / long | Peak RAM | pp512 / tg128 |
|---|---|---|---|---|---|---|---|
| 3B f16 | 6.18 GB | 2.77 s / 30.0 s | 35 tok/s | 3.8 tok/s | 67.5 s / 96.9 s | 7.00 GB | 36.5 / 4.0 |
| 3B Q8_0 | 3.29 GB | 4.31 s / 25.4 s | 42 tok/s | 7.0 tok/s | 39.3 s / 63.4 s | 4.12 GB | 36.0 / 7.0 |
| 3B Q4_K_M | 1.93 GB | 1.33 s / 15.6 s | 68 tok/s | 12.4 tok/s | 20.7 s / 37.1 s | 4.20 GB | 64.6 / 13.4 |
| ours44-kd f16 | 3.46 GB | 1.44 s / 16.0 s | 67 tok/s | 6.7 tok/s | 38.2 s / 54.7 s | 4.25 GB | 70.1 / 6.9 |
| ours44-kd Q8_0 | 1.84 GB | 1.43 s / 16.8 s | 64 tok/s | 11.4 tok/s | 22.9 s / 40.1 s | 2.63 GB | 66.7 / 12.3 |
| ours44-kd Q4_K_M | 1.11 GB | 0.66 s / 8.3 s | 129 tok/s | 18.0 tok/s | 13.5 s / 23.3 s | 2.60 GB | 141.3 / 23.2 |
| 1.5B Q4_K_M | 0.99 GB | 0.73 s / 7.7 s | 139 tok/s | 22.3 tok/s | 11.4 s / 19.3 s | 2.37 GB | 152.6 / 26.7 |
| ours15-kd Q4_K_M | 0.59 GB | 0.30 s / 3.5 s | 305 tok/s | 32.1 tok/s | 7.4 s / 12.0 s | 1.62 GB | 306.2 / 41.0 |
| 0.5B Q4_K_M | 0.40 GB | 0.35 s / 3.8 s | 278 tok/s | 50.6 tok/s | 4.9 s / 9.1 s | 0.77 GB | 289.0 / 62.8 |

CPU use was about 590% (six busy threads) for every model. Generation speed from our benchmark is lower than `tg128` because it includes generating after a long prompt and the server's own overhead. At Q4_K_M the peak RAM is close to Q8_0 for the 3B and ours44-kd; we measured this but did not investigate the cause.

### Speed on the GPU

NVIDIA L40S 48 GB, the same llama.cpp server (CUDA image b12808), same prompts and settings. Time to first token was between 0.012 and 0.09 s for every model.

| Model | Generation speed | Peak GPU memory (nvidia-smi) |
|---|---|---|
| 3B f16 / Q8_0 / Q4_K_M | 110 / 172 / 237 tok/s | 7.0 / 4.1 / 2.7 GB |
| ours44-kd f16 / Q8_0 / Q4_K_M | 171 / 244 / 309 tok/s | 4.2 / 2.6 / 1.8 GB |
| ours44-kd Q3_K_M | 312 tok/s | 1.7 GB |
| 1.5B Q4_K_M / Q3_K_M | 345 / 349 tok/s | 1.7 / 1.5 GB |
| ours15-kd f16 / Q8_0 / Q4_K_M | 265 / 362 / 418 tok/s | 2.5 / 1.6 / 1.3 GB |
| 0.5B Q4_K_M | 493 tok/s | 1.0 GB |

Full tables, including prompt speed and GPU utilization, are in `results/bench_speed_all.json` (`scripts/summarize_speed.py`).

### Where the speedup comes from

The brief asks to separate the gains from the runtime, from pruning and from quantization. On the laptop CPU, generation speed and peak RAM:

| Step | From | To | Speed | Peak RAM |
|---|---|---|---|---|
| Runtime | 3B in Hugging Face PyTorch, fp32 | 3B in llama.cpp, f16 | 1.40 to 3.82 tok/s (2.7 times) | 12.9 to 7.0 GB |
| Structural pruning | 3B in llama.cpp, f16 | ours44-kd in llama.cpp, f16 | 3.82 to 6.67 tok/s (1.75 times) | 7.0 to 4.25 GB |
| Quantization | ours44-kd f16 | ours44-kd Q4_K_M | 6.67 to 18.0 tok/s (2.7 times) | 4.25 to 2.60 GB |
| **All three** | 3B, PyTorch fp32 | ours44-kd, llama.cpp Q4_K_M | **12.9 times** | **5 times less** |

The runtime row also includes the change from fp32 to f16, since llama.cpp has no fp32 path we used; the Hugging Face baseline was measured earlier with different prompts, so its time to first token (5.4 s) is not directly comparable. Pruning gives 1.75 times for a 44% parameter cut, a little less than the 1.79 that pure memory bandwidth would predict, because attention and the embedding were not pruned. Quantization and pruning multiply: the pruned model gains from 4-bit just as much as the original does.

## Pruning a big model or distilling a small one

The brief asks whether, to reach 300 to 700 MB, it is better to keep compressing the 3B or to distill into a smaller student. We tried both directions and measured them on the same questions:

| Route to under 1 GB | File | Accuracy | Notes |
|---|---|---|---|
| Our 3B cut, Q3_K_M | 0.94 GB | stopped, 312 of 700 unfinished | 3 bits breaks it. More pruning of the 3B would mean losing more MLP width or layers, where it already lost the most knowledge. |
| Official 1.5B, Q3_K_M | 0.82 GB | 44.9% | Simple, no training, but still above 700 MB and clearly hurt by 3 bits. |
| Official 0.5B, Q4_K_M | 0.40 GB | 33.7% | Smallest and fastest, but too weak to be useful for reasoning. |
| **ours15-kd: prune the 1.5B, distill from the 3B, Q4_K_M** | **0.59 GB** | **48.6%** | Inside the target. 14.9 points above the 0.5B, 3.7 points above the 1.5B at Q3. |

What we learned about the trade-off:

1. **Pruning keeps what the model already knows.** A pruned model starts from trained weights, so a short recovery run brings back most of the ability (88% for ours15-kd after 115M tokens). Training a 0.88B student from random weights would need trillions of tokens.
2. **Pruning has a cost that training only partly repairs.** Knowledge stored in removed neurons comes back slowly (ours44-kd: 63.3% on ARC against the 1.5B's 69.3%).
3. **Distillation decides how good the result is.** The teacher matters more than the starting point: ours15-kd beats its own parent (the 1.5B) on instruction following because it learned from the stronger 3B.
4. **The best path to the edge target combines both**: start from the largest model that can be pruned to the target size without collapsing (here the 1.5B, cut by 43%), then distill from the strongest available teacher. Quantization to 4 bits is close to free once the model has been distilled; 3 bits is not.

## Limitations

1. **Knowledge is the weakest area.** Both pruned models lose more on factual questions than on reasoning (ours44-kd 63.3% against the 3B's 83.3% on ARC; ours15-kd 46.7%). More knowledge-heavy distillation data is the main lever.
2. **Runaways.** ours44-kd fails to finish 15 to 25 of 700 answers, almost all of them IFEval prompts, against 5 to 10 for the 3B.
3. **Checkpoint noise.** Neighbouring checkpoints of ours44-kd differ on about 185 of 700 answers, so a single score carries roughly 2 points of noise. We compare models with paired tests for this reason.
4. **Leakage check.** The 13-gram check cannot catch reworded copies of evaluation questions. Four observations argue against a meaningful effect: the student never beats the teacher in any category, held-out KL and self perplexity improved together with the scores, gains were broad (including knowledge, which had no targeted data), and instruction following stayed flat for a quarter of training while the model kept seeing constraint data.
5. **One CPU.** CPU numbers come from a single laptop. Phone CPUs are slower but the ratios between models should hold.
6. **Weights are not hosted yet**, so others must rebuild them; the checksums confirm a correct GGUF conversion, but retraining will give slightly different weights.

## Reproducing everything

### What you need

| Task | Hardware | Time |
|---|---|---|
| Evaluate a GGUF model, CPU speed tests | Any laptop, 8 GB RAM is enough for the Q4 files | Minutes for speed, hours for 700 questions |
| Pruning and evaluations | One NVIDIA GPU with 24 GB or more | About 1.5 hours for `01` |
| Distillation of ours44-kd | One 48 GB GPU (we used an L40S); peak 40.3 GiB | About 10 hours for `04` |
| Distillation of ours15-kd | One GPU with 32 GB or more; peak 26.2 GiB | About 5 hours for `07` |

The GPU work for this project cost about $1.18 per hour on a rented L40S (Brev).

### Steps

1. **Set up a Linux GPU machine** with Docker and the NVIDIA container runtime, clone this repository, and run `bash pipelines/00_setup_gpu_server.sh`. It creates the two Python environments (`~/venv` for training, `~/venv-vllm` for vLLM), builds llama.cpp's converter and quantizer at commit 8e23278, pulls the pinned llama.cpp CUDA server image, and downloads the official models.
2. **Run the pipelines in order.** Each one checks the files it needs, skips any step whose output already exists (so it can be rerun after an interruption), and logs its progress to a `*_status.log` file in `results/`.

| Script | What it does | Produces |
|---|---|---|
| `01_prune_and_lora.sh` | Stage A eval, self calibration data, pruning at 20/35/44% (Stage B), teacher answers, LoRA recovery (Stage C) | `models/exp_width_minitron*_ls_self`, `models/rec_w*` |
| `02_reference_models.sh` | Official 1.5B evals, 3B to GGUF f16 and Q4_K_M, llama.cpp evals | `models/gguf/qwen3b-*.gguf` |
| `03_kd_small.sh` | Logit distillation round 2 (5.6M tokens). Optional, kept for completeness | `models/kd_w4864` |
| `04_kd_big.sh` | Builds the 187M-token corpus, self-tests, distills the 44% model | `models/kdbig_w4864` (ours44-kd) |
| `05_gguf_and_llamacpp_evals.sh` | GGUF f16/Q8_0/Q4_K_M for ours44-kd and the 1.5B, llama.cpp evals | `models/gguf/ours44-kd-*.gguf` |
| `06_final_benchmark.sh` | rif700 at every precision, GPU speed, llama-bench | `results/eval_V_rif_*`, `eval_L_rif_*`, `speed_gpu_*` |
| `07_edge_1p5b_cut.sh` | Prunes the 1.5B, distills it on 115M tokens, GGUF, evals, speed | `models/kd15_w3840` (ours15-kd) |
| `08_edge_comparisons.sh` | 0.5B at full and Q4, 3-bit versions of the 1.5B and of ours44-kd | comparison evals and speed |

3. **Build the tables** with `python scripts/analyze_bench.py` (accuracy) and `python scripts/summarize_speed.py` (speed).
4. **On a laptop**, `pipelines/laptop_build_gguf.sh` builds the GGUF files from the Hugging Face folders and checks them, and `pipelines/laptop_cpu_benchmark.sh` runs the CPU speed tests. Both explain their one-time setup in their first lines. In Git Bash on Windows, give the Python path explicitly, for example `PY=/c/path/to/venv/Scripts/python.exe bash pipelines/laptop_cpu_benchmark.sh`.

Paths in the pipelines are set in `pipelines/env.sh` and can be overridden with environment variables (`HF_PY`, `VLLM_PY`, `LLAMA_CPP`, `LLAMA_IMG`). Avoid host port 8086 for llama-server on machines that run InfluxDB; we hit exactly that.

Our own GPU run wrote its outputs to `results/` on the server; they were copied unchanged into `results/run2/results/` in this repository. The pipelines write to `results/` directly, so a new run never mixes with ours.

### Running a single step by hand

All scripts run from the `scripts/` folder and take `--help`. A few examples:

```bash
cd scripts
python run_eval.py ../models/qwen2.5-3b-instruct A700 --eval-set eval_set_700.jsonl --vllm   # GPU, vLLM
python run_eval.py ../models/qwen2.5-3b-instruct A50 --batch-size 8                         # plain transformers
python make_self_calibration.py --model ../models/qwen2.5-1.5b-instruct --out ../data/self_calib_1p5b.jsonl
python run_pruning_experiment.py --list                                                       # all pruning recipes
python run_pruning_experiment.py width_minitron3840_ls_self --src ../models/qwen2.5-1.5b-instruct \
    --self-calib ../data/self_calib_1p5b.jsonl --out-suffix _1p5b --ls-fp64
python recover_kd_big.py ../models/exp_width_minitron3840_ls_self_1p5b ../models/kd15_w3840 \
    --tag w3840_1p5b --data ../data/kd_mix_test --selftest                                    # must print SELFTEST PASSED
python rescore.py A50                                                                         # rescore saved answers, no model needed
```

`run_pruning_experiment.py`, `make_self_calibration.py` and a fresh `recover_kd_big.py` run refuse to start if their output already exists, and the pipelines skip every step whose output is already there, so finished work is never overwritten.

## Script reference

| Script | Purpose |
|---|---|
| `common.py` | Shared paths (`models/`, `data/`, `results/`) and model loading |
| `download_models.py` | Downloads the official 3B, 1.5B and 0.5B |
| `download_our_models.py` | Downloads our compressed models and the reference GGUF files from Hugging Face and checks their sha256 |
| `inspect_model.py` | Prints a model's config, module tree and parameter count |
| `analyze_architecture.py` | Parameter breakdown by component |
| `build_eval_set.py`, `build_eval_set_700.py`, `build_eval_set_rif700.py` | Build the three question sets from public test splits with fixed seeds |
| `run_eval.py` | Runs a question set on a model (transformers, vLLM, or a llama.cpp server) and scores it |
| `rescore.py` | Rescores saved answers after a scorer or label fix |
| `layer_importance.py`, `compare_layer_selection.py`, `prune_layers.py`, `massive_activations.py` | Depth (layer) pruning and its diagnostics |
| `pruning.py` | All pruning strategies: layer removal, angular blocks, greedy removal, ReplaceMe, Minitron width pruning, least-squares compensation |
| `run_pruning_experiment.py` | Runs one named pruning recipe and saves a standard Qwen2 model |
| `make_self_calibration.py` | The model's own correct answers, used as pruning calibration data |
| `make_distill_data.py` | Teacher answers for LoRA recovery and for distillation round 2 |
| `recover_lora.py` | LoRA self distillation, merged back into the model |
| `recover_kd.py` | Logit distillation round 2, with the self-test suite |
| `build_kd_mix.py` | Builds the 187M-token distillation corpus with the leakage, duplicate and format filters |
| `recover_kd_big.py` | Large-scale logit distillation: packing, flex_attention, segments, resume, token budget, self-tests |
| `build_speed_prompts.py`, `bench_speed.py` | The fixed speed prompts and the speed and memory benchmark against a llama-server |
| `analyze_bench.py`, `summarize_speed.py` | The final accuracy and speed tables |
| `make_colab_notebook.py` | Builds the self-contained Colab notebook used for the layer pruning tests |

## Result files

Every evaluation writes `eval_<tag>.jsonl` (one line per question: prompt id, full model output, extracted answer, correct or not, runaway or not) and `eval_<tag>_summary.json` (overall and per-category accuracy). Tags start with a letter for the stage:

| Prefix | Meaning |
|---|---|
| `A` | Original 3B (Stage A) |
| `B` | Pruned, before recovery (Stage B); `_w8192`, `_w6144`, `_w4864` give the MLP width |
| `C` | After LoRA recovery (Stage C) |
| `K` | After distillation round 2 |
| `KB` | After the 187M-token distillation; `_s<step>` is the checkpoint |
| `R` | Reference models (official 1.5B, 3B GGUF) |
| `G` | GGUF files in llama.cpp |
| `V_rif` / `L_rif` / `L_new` | The final benchmark in vLLM / in llama.cpp / only its 150 new questions |
| `kd15` | The edge model (ours15-kd) |

The number in the tag is the question set (`50` or `700`). Other files: `exp_<recipe>.json` (pruning statistics and perplexities), `recover_<tag>.json` and `kdbig_<tag>.json` (training curves and held-out numbers), `speed_<device>_<model>_summary.json` and `llamabench_<device>_<model>.json` (speed), `bench_accuracy_all.json` and `bench_speed_all.json` (final tables). `results/` itself holds the layer pruning tests, the Colab and Kaggle runs and the laptop CPU benchmarks; `results/run2/results/` holds everything from the GPU server.

## Licenses

Qwen2.5-3B-Instruct is released under the **Qwen Research License**, which does not allow commercial use. ours44-kd is derived from it, and ours15-kd was trained on its outputs, so both should be treated as covered by the same research-only terms. Qwen2.5-1.5B-Instruct and Qwen2.5-0.5B-Instruct are released under Apache 2.0. The training corpus is built from public datasets (Tulu-3, SmolTalk, MetaMathQA, FineWeb-Edu), each under its own license.
