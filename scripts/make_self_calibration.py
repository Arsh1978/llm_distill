"""Generate self-calibration data: the ORIGINAL model's own answers -> data/self_calib.jsonl

Why: pruning importance measured on generic text (wikitext/C4) misses what reasoning needs.
Calibrating on the dense model's own reasoning outputs, scoring only response tokens, keeps
far more math ability (RESP / self-data-distillation results; see the research report).

Sources (all disjoint from the 50-question eval set):
  GSM8K *train* questions          -> keep only answers whose final number is correct
  ARC-Challenge *train* questions  -> keep only correct letter answers
  Prompts use the same 'Final answer:' instruction style as the eval, so the data also
  teaches the response format.
Each row: {"source", "prompt", "response", "split"}; split = calib | heldout (fixed by seed).

Usage: python scripts/make_self_calibration.py [--gsm8k 256] [--arc 64] [--batch-size 32]
"""
import argparse
import json
import random

import torch
from datasets import load_dataset

from build_eval_set import FINAL, final_hint
from common import DATA, TEACHER, load
from run_eval import generate_batch, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(TEACHER))
    ap.add_argument("--gsm8k", type=int, default=256)
    ap.add_argument("--arc", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--heldout-frac", type=float, default=0.25)
    ap.add_argument("--out", default=str(DATA / "self_calib.jsonl"),
                    help="output file; use a new name for another model so data/self_calib.jsonl is kept")
    args = ap.parse_args()
    rng = random.Random(7)

    items = []
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    for i in rng.sample(range(len(gsm)), args.gsm8k):
        ex = gsm[i]
        items.append(dict(source="gsm8k_train", prompt=ex["question"] + FINAL, scorer="numeric",
                          answer=ex["answer"].split("####")[-1].strip().replace(",", ""), max_new_tokens=384))
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    for i in rng.sample(range(len(arc)), args.arc):
        ex = arc[i]
        opts = "\n".join(f"({l}) {t}" for l, t in zip(ex["choices"]["label"], ex["choices"]["text"]))
        items.append(dict(source="arc_train", prompt=f"{ex['question']}\nOptions:\n{opts}" + final_hint("(A), (B), (C) or (D)"),
                          scorer="choice", answer=ex["answerKey"], max_new_tokens=512))

    model, tok = load(args.model)
    rows = []
    for lim in sorted({it["max_new_tokens"] for it in items}):
        grp = [it for it in items if it["max_new_tokens"] == lim]
        for b in range(0, len(grp), args.batch_size):
            batch = grp[b:b + args.batch_size]
            gens = generate_batch(model, tok, [it["prompt"] for it in batch], lim)
            for it, g in zip(batch, gens):
                ok = score(it, g["output"])
                if ok:
                    rows.append({"source": it["source"], "prompt": it["prompt"], "response": g["output"].strip()})
            print(f"limit {lim}: {min(b + args.batch_size, len(grp))}/{len(grp)} generated, {len(rows)} kept", flush=True)

    rng.shuffle(rows)
    n_held = int(len(rows) * args.heldout_frac)
    for i, r in enumerate(rows):
        r["split"] = "heldout" if i < n_held else "calib"
    DATA.mkdir(exist_ok=True)
    from pathlib import Path
    assert not Path(args.out).exists(), f"{args.out} exists; refusing to overwrite"
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"saved {len(rows)} examples ({len(rows) - n_held} calib, {n_held} heldout) of {len(items)} prompts")


def load_self_calib(split, path=None):
    """List of {"prompt", "response"} dicts for pruning.py (response-only loss).
    path=None -> data/self_calib.jsonl (the 3B's own answers)."""
    rows = [json.loads(l) for l in open(path or DATA / "self_calib.jsonl", encoding="utf-8")]
    return [{"prompt": r["prompt"], "response": r["response"]} for r in rows if r["split"] == split]


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
