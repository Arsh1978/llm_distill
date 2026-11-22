"""Run the 50-question eval on a model with HF transformers (CPU, greedy).

Usage: python scripts/run_eval.py <model_dir> <tag> [--limit N]

Writes results/eval_<tag>.jsonl (per item, resumable) and results/eval_<tag>_summary.json.
Same prompts, chat template, greedy decoding and token limits for every model stage.
"""
import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import psutil
import torch

from common import DATA, RESULTS, load

# ---------------- scoring ----------------
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def final_answer(text):
    m = re.findall(r"final answer\s*[:\-]?\s*(.+)", text, flags=re.I)
    if m:
        return m[-1].strip()
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def score(item, text):
    s = item["scorer"]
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
        **extra,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("tag")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=1,
                    help=">1 = accuracy-only batched mode (much faster on CPU, no latency metrics)")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(DATA / "eval_set.jsonl", encoding="utf-8")]
    if args.limit:
        items = items[: args.limit]
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"eval_{args.tag}.jsonl"
    done = {}
    if out_path.exists():
        done = {r["id"]: r for r in map(json.loads, open(out_path, encoding="utf-8"))}

    torch.manual_seed(0)
    model, tok = load(args.model_dir)
    n_params = sum(p.numel() for p in model.parameters())
    proc = psutil.Process()

    todo = [it for it in items if it["id"] not in done]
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
                row = {"id": it["id"], "category": it["category"], "source": it["source"],
                       "answer": it["answer"], "correct": score(it, g["output"]), **g}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done[it["id"]] = row
                print(f"[{it['id']:02d}] {it['category']:<12} {'OK ' if row['correct'] else 'BAD'} "
                      f"{g['n_out']:>3} tok {g['total_s']:>6.1f}s", flush=True)
            f.flush()
            print(f"--- batch {b}/{len(batches)} done ({len(done)}/{len(items)} items)", flush=True)

    rows = [done[it["id"]] for it in items if it["id"] in done]
    mi = proc.memory_info()
    extra = {"params": n_params,
             "peak_ram_gb": round(getattr(mi, "peak_wset", mi.rss) / 1e9, 2),
             "dtype": "float32", "threads": torch.get_num_threads()}
    summary = summarize(rows, args.tag, args.model_dir, extra)
    (RESULTS / f"eval_{args.tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
