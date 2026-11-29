"""Run an eval set on a model with HF transformers (greedy).

Usage: python scripts/run_eval.py <model_dir> <tag> [--limit N] [--eval-set eval_set_700.jsonl]
Default eval set is data/eval_set.jsonl (the original 50 questions).

Writes results/eval_<tag>.jsonl (per item, resumable) and results/eval_<tag>_summary.json.
Same prompts, chat template, greedy decoding and token limits for every model stage.
"""
import argparse
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import psutil
import torch

from common import DATA, RESULTS, load

RETRY_FACTOR = 2  # answers that reach max_new_tokens are rerun once with this many times the limit

# ---------------- scoring ----------------
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def final_answer(text):
    m = re.findall(r"final answer\s*[:\-]?\s*(.+)", text, flags=re.I)
    if m:
        return m[-1].strip()
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def score_ifeval(item, text):
    """IFEval prompt-level strict accuracy, using the official checks (via lm-eval).

    Two sources of randomness are fixed here so the same answers always get the same score
    (before this, scoring identical answers three times gave 138, 140 and 139 of 250):
      1. the language checks use langdetect, which is random unless seeded;
      2. a few official IFEval items carry an invalid argument (e.g. letter "#" for a letter
         count), and lm-eval then picks a random replacement with Python's `random`.
    The global random state is restored afterwards, so nothing outside scoring is affected.
    """
    import random

    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    from lm_eval.tasks.ifeval.utils import InputExample, test_instruction_following_strict
    a = item["answer"]
    inp = InputExample(key=a["key"], instruction_id_list=a["instruction_id_list"],
                       prompt=item["prompt"], kwargs=a["kwargs"])
    state = random.getstate()
    random.seed(0)
    try:
        return test_instruction_following_strict(inp, text).follow_all_instructions
    finally:
        random.setstate(state)


def score(item, text):
    s = item["scorer"]
    if s == "ifeval":
        return score_ifeval(item, text)
    if s == "exact_strip":
        norm = lambda x: re.sub(r"\s*,\s*", ", ", x.strip().strip(".").strip())
        return norm(text) == norm(item["answer"])
    if s == "json_keys":
        try:
            obj = json.loads(text.strip().strip("`").removeprefix("json").strip())
            return all(str(obj.get(k, "")).strip().lower() == v for k, v in item["answer"].items())
        except Exception:
            return False
    fa = final_answer(text)
    if s == "numeric":
        nums = NUM.findall(fa.replace("$", ""))
        if not nums:
            return False
        try:
            return abs(float(nums[-1].replace(",", "").rstrip(".")) - float(item["answer"])) < 1e-6
        except ValueError:
            return False
    if s == "choice":
        m = re.search(r"\(?\b([A-E])\b\)?", fa)
        return bool(m) and m.group(1) == item["answer"]
    if s == "word":
        # first yes/no/true/false word in the final answer line
        words = re.findall(r"\b(yes|no|true|false)\b", fa, flags=re.I)
        return bool(words) and words[0].lower() == item["answer"].lower()
    raise ValueError(s)


# ---------------- generation ----------------
@torch.inference_mode()
def generate(model, tok, prompt, max_new_tokens):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    n_in = inputs.input_ids.shape[1]

    t0 = time.perf_counter()
    model(**inputs)                      # prefill only -> time to first token
    ttft = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    total = time.perf_counter() - t0
    new = out[0, n_in:]
    n_out = int(new.shape[0])
    decode_time = max(total - ttft, 1e-6)
    return dict(output=tok.decode(new, skip_special_tokens=True), n_in=n_in, n_out=n_out,
                ttft_s=round(ttft, 3), total_s=round(total, 2),
                tok_per_s=round((n_out - 1) / decode_time, 2) if n_out > 1 else None)


@torch.inference_mode()
def generate_batch(model, tok, prompts, max_new_tokens):
    """Greedy-decode several prompts at once (left padding).

    Decoding on CPU is memory-bandwidth bound: each step streams all weights once, so a
    batch of B prompts costs roughly the same per step as one. Accuracy-only mode: the
    per-item timing is batch time / B, not a latency measurement.
    """
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in prompts]
    tok.padding_side = "left"
    inputs = tok(texts, return_tensors="pt", padding=True).to(model.device)
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    total = time.perf_counter() - t0
    n_in = inputs.input_ids.shape[1]
    res = []
    for row, mask in zip(out[:, n_in:], inputs.attention_mask):
        text = tok.decode(row, skip_special_tokens=True)
        n_out = int((row != tok.pad_token_id).sum())
        res.append(dict(output=text, n_in=int(mask.sum()), n_out=n_out, ttft_s=None,
                        total_s=round(total / len(prompts), 2), tok_per_s=None,
                        batch_size=len(prompts)))
    return res


# ---------------- vLLM (fast GPU path) ----------------
def vllm_engine(model_dir, gpu_mem=0.85, max_len=12288, tokenizer=None):
    """vLLM engine: paged KV cache + continuous batching, so long or looping answers only
    hold their own slot instead of stalling a whole HF batch. Same fp16 as the HF GPU path.
    model_dir may also be a .gguf file (quantized); then tokenizer = the HF model folder."""
    from vllm import LLM
    kw = {"tokenizer": str(tokenizer)} if tokenizer else {}
    return LLM(model=str(model_dir), dtype="float16", gpu_memory_utilization=gpu_mem,
               max_model_len=max_len, enable_prefix_caching=True, seed=0, **kw)


def generate_vllm(llm, prompts, limits):
    """Greedy-decode all prompts in one vLLM call; limits = max_new_tokens per prompt.
    Same chat template and greedy decoding as generate_batch; returns the same row fields."""
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in prompts]
    # repetition_penalty 1.05 = Qwen's generation_config.json; HF generate applies it automatically
    # (even with do_sample=False), vLLM only uses what is passed here. Without it the two engines
    # diverge early in most answers (checked on the 700-question set).
    params = [SamplingParams(temperature=0.0, repetition_penalty=1.05, max_tokens=int(l)) for l in limits]
    t0 = time.perf_counter()
    outs = llm.generate(texts, params, use_tqdm=False)
    total = time.perf_counter() - t0
    res = []
    for o in outs:
        c = o.outputs[0]
        n_out = len(c.token_ids) - (1 if c.finish_reason == "stop" and c.token_ids and
                                    c.token_ids[-1] == tok.eos_token_id else 0)
        res.append(dict(output=c.text, n_in=len(o.prompt_token_ids), n_out=n_out, ttft_s=None,
                        total_s=round(total / len(prompts), 3), tok_per_s=None,
                        batch_size=len(prompts), finish_reason=c.finish_reason))
    return res


# ---------------- llama.cpp server (GGUF, the CPU deployment engine) ----------------
def generate_server(url, tok, prompts, limits, workers=32):
    """Greedy-decode through a running llama-server (/completion). Same chat template (applied
    here with the HF tokenizer) and the same repetition penalty as the HF/vLLM paths:
    repeat_last_n=16384 (> any slot's context) = penalise over the whole context, like HF."""
    import requests
    from concurrent.futures import ThreadPoolExecutor

    def one(args):
        p, lim = args
        text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True)
        t0 = time.perf_counter()
        r = requests.post(f"{url}/completion", timeout=3600, json=dict(
            prompt=text, n_predict=int(lim), temperature=0.0, top_k=1, repeat_penalty=1.05,
            repeat_last_n=16384, cache_prompt=True, seed=0)).json()
        if "content" not in r:
            raise RuntimeError(f"llama-server error: {r}")
        return dict(output=r["content"], n_in=r.get("tokens_evaluated"), n_out=r["tokens_predicted"],
                    ttft_s=None, total_s=round(time.perf_counter() - t0, 3), tok_per_s=None,
                    batch_size=workers, finish_reason="length" if r.get("stop_type") == "limit" else "stop")

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, zip(prompts, limits)))


def count_params_on_disk(model_dir):
    if str(model_dir).endswith(".gguf"):
        from gguf import GGUFReader
        return int(sum(int(t.n_elements) for t in GGUFReader(str(model_dir)).tensors))
    from safetensors import safe_open
    n = 0
    for f in Path(model_dir).glob("*.safetensors"):
        with safe_open(str(f), "pt") as sf:
            for k in sf.keys():
                shape = sf.get_slice(k).get_shape()
                n += math.prod(shape)
    return n


def summarize(rows, tag, model_dir, extra):
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r["correct"])
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    return {
        "tag": tag, "model_dir": str(model_dir), "n": len(rows),
        "accuracy": mean([r["correct"] for r in rows]),
        "accuracy_by_category": {k: mean(v) for k, v in sorted(by.items())},
        "avg_ttft_s": mean([r["ttft_s"] for r in rows if r["ttft_s"] is not None]),
        "avg_tok_per_s": mean([r["tok_per_s"] for r in rows if r["tok_per_s"]]),
        "avg_total_s": mean([r["total_s"] for r in rows]),
        "total_eval_s": round(sum(r["total_s"] for r in rows), 1),
        # retried = reached the limit once; runaway = still unfinished after the retry
        "retried": sum(bool(r.get("retried")) for r in rows),
        "runaway": sum(bool(r.get("runaway")) for r in rows),
        **extra,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("tag")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--eval-set", default="eval_set.jsonl", help="file name inside data/")
    ap.add_argument("--vllm", action="store_true", help="generate with vLLM (fast GPU path)")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    ap.add_argument("--tokenizer", help="HF model folder for the tokenizer (needed when model_dir is a .gguf)")
    ap.add_argument("--server", help="llama-server URL, e.g. http://localhost:8080; model_dir = the .gguf it serves")
    ap.add_argument("--workers", type=int, default=32, help="parallel requests to --server (= its -np slots)")
    ap.add_argument("--batch-size", type=int, default=1,
                    help=">1 = accuracy-only batched mode (much faster on CPU, no latency metrics)")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(DATA / args.eval_set, encoding="utf-8")]
    if args.limit:
        items = items[: args.limit]
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"eval_{args.tag}.jsonl"
    done = {}
    if out_path.exists():
        done = {r["id"]: r for r in map(json.loads, open(out_path, encoding="utf-8"))}

    torch.manual_seed(0)
    proc = psutil.Process()
    todo = [it for it in items if it["id"] not in done]
    if args.vllm or args.server:
        if args.server:
            from transformers import AutoTokenizer
            stok = AutoTokenizer.from_pretrained(args.tokenizer)
            gen = lambda ps, ls: generate_server(args.server, stok, ps, ls, args.workers)
        else:
            llm = vllm_engine(args.model_dir, gpu_mem=args.gpu_mem, tokenizer=args.tokenizer)
            gen = lambda ps, ls: generate_vllm(llm, ps, ls)
        n_params = count_params_on_disk(args.model_dir)
        gens = gen([it["prompt"] for it in todo], [it["max_new_tokens"] for it in todo]) if todo else []
        limits = [it["max_new_tokens"] for it in todo]
        cut = [i for i, g in enumerate(gens) if g["n_out"] >= limits[i]]
        if cut:  # rerun every cut-off answer together, once, with a doubled limit
            print(f"{len(cut)} answers hit the limit, retrying with {RETRY_FACTOR}x", flush=True)
            for i, g in zip(cut, gen([todo[i]["prompt"] for i in cut],
                                     [limits[i] * RETRY_FACTOR for i in cut])):
                gens[i], limits[i] = g, limits[i] * RETRY_FACTOR
        with open(out_path, "a", encoding="utf-8") as f:
            for it, g, limit in zip(todo, gens, limits):
                row = {"id": it["id"], "category": it["category"], "source": it["source"],
                       "answer": it["answer"], "correct": score(it, g["output"]),
                       "retried": limit != it["max_new_tokens"], "runaway": g["n_out"] >= limit, **g}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done[it["id"]] = row
                print(f"[{it['id']:03d}] {it['category']:<12} {'OK ' if row['correct'] else 'BAD'} "
                      f"{g['n_out']:>4} tok", flush=True)
        todo = []
        dtype_label = (f"GGUF {Path(args.model_dir).stem} (llama.cpp)" if args.server
                       else "GGUF (vLLM)" if str(args.model_dir).endswith(".gguf") else "float16 (vLLM)")
    else:
        model, tok = load(args.model_dir)
        n_params = sum(p.numel() for p in model.parameters())
        dtype_label = str(model.dtype).replace("torch.", "") + " (HF)"

    if args.batch_size > 1:
        # batch only items with the same token limit, so every item keeps its exact limit
        by_limit = defaultdict(list)
        for it in todo:
            by_limit[it["max_new_tokens"]].append(it)
        batches = [grp[i:i + args.batch_size] for grp in by_limit.values()
                   for i in range(0, len(grp), args.batch_size)]
    else:
        batches = [[it] for it in todo]

    with open(out_path, "a", encoding="utf-8") as f:
        for b, batch in enumerate(batches, 1):
            if len(batch) == 1 and args.batch_size == 1:
                gens = [generate(model, tok, batch[0]["prompt"], batch[0]["max_new_tokens"])]
            else:
                gens = generate_batch(model, tok, [it["prompt"] for it in batch],
                                      batch[0]["max_new_tokens"])
            for it, g in zip(batch, gens):
                limit = it["max_new_tokens"]
                if g["n_out"] >= limit:
                    # cut off: rerun alone with a doubled limit so no answer fails just for length
                    limit *= RETRY_FACTOR
                    print(f"[{it['id']:03d}] hit {it['max_new_tokens']} tokens, retrying with {limit}", flush=True)
                    g = generate_batch(model, tok, [it["prompt"]], limit)[0]
                row = {"id": it["id"], "category": it["category"], "source": it["source"],
                       "answer": it["answer"], "correct": score(it, g["output"]),
                       "retried": limit != it["max_new_tokens"],
                       "runaway": g["n_out"] >= limit, **g}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done[it["id"]] = row
                print(f"[{it['id']:03d}] {it['category']:<12} {'OK ' if row['correct'] else 'BAD'} "
                      f"{g['n_out']:>3} tok {g['total_s']:>6.1f}s", flush=True)
            f.flush()
            print(f"--- batch {b}/{len(batches)} done ({len(done)}/{len(items)} items)", flush=True)

    rows = [done[it["id"]] for it in items if it["id"] in done]
    mi = proc.memory_info()
    extra = {"params": n_params,
             "peak_ram_gb": round(getattr(mi, "peak_wset", mi.rss) / 1e9, 2),
             "dtype": dtype_label, "threads": torch.get_num_threads()}
    summary = summarize(rows, args.tag, args.model_dir, extra)
    (RESULTS / f"eval_{args.tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
