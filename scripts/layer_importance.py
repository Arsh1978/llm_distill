"""Measure per-layer importance on calibration text -> results/layer_importance_<name>.json

Metric: Block Influence (BI), from ShortGPT (Men et al., 2024).
    BI_i = 1 - mean_over_tokens cos(h_in_i, h_out_i)
where h_in / h_out are the residual-stream hidden states entering / leaving layer i.
A layer whose output is nearly parallel to its input barely changes the representation,
so removing it should hurt least (residual connections let the stream pass through).

Calibration data (disjoint from the eval set): wikitext-2 train + GSM8K *train* solutions,
so both general text and step-by-step math are represented.

Usage: python scripts/layer_importance.py [model_dir] [--samples 32] [--seq-len 256]
"""
import argparse
import json
import random
from pathlib import Path

import torch
from datasets import load_dataset

from common import RESULTS, TEACHER, load


def calibration_texts(n, seed=0):
    rng = random.Random(seed)
    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"] if len(t) > 800]
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    half = n // 2
    texts = rng.sample(wiki, half)
    texts += [f"Question: {e['question']}\nAnswer: {e['answer']}" for e in rng.sample(list(gsm), n - half)]
    return texts


@torch.inference_mode()
def block_influence(model, tok, texts, seq_len):
    n_layers = model.config.num_hidden_layers
    sums, count = torch.zeros(n_layers, dtype=torch.float64), 0
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=seq_len).to(model.device)
        hs = model(**ids, output_hidden_states=True).hidden_states  # n_layers+1 tensors [1, T, H]
        # hs[i] = input to layer i, hs[i+1] = its output. (HF applies the final norm to the last
        # entry, so compare the last layer's output pre-norm is not available; see note below.)
        for i in range(n_layers):
            cos = torch.nn.functional.cosine_similarity(hs[i][0].float(), hs[i + 1][0].float(), dim=-1)
            sums[i] += cos.sum().item()
        count += hs[0].shape[1]
    return (1 - sums / count).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", nargs="?", default=str(TEACHER))
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    args = ap.parse_args()

    model, tok = load(args.model_dir)
    texts = calibration_texts(args.samples)
    bi = block_influence(model, tok, texts, args.seq_len)
    order = sorted(range(len(bi)), key=lambda i: bi[i])
    out = {
        "model_dir": Path(args.model_dir).name,
        "metric": "block_influence = 1 - cos(h_in, h_out)",
        "samples": args.samples, "seq_len": args.seq_len,
        "note": "Last layer's hidden_states entry includes the final RMSNorm, so its BI is not "
                "comparable; it is never selected for removal.",
        "block_influence": {i: round(v, 5) for i, v in enumerate(bi)},
        "least_important_first": order,
    }
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"layer_importance_{Path(args.model_dir).name}.json"
    path.write_text(json.dumps(out, indent=2))
    for i in range(len(bi)):
        print(f"layer {i:2d}  BI={bi[i]:.4f}  {'#' * int(bi[i] * 200)}")
    print("least important first:", order)


if __name__ == "__main__":
    main()
