"""Compare layer-selection strategies for removing N decoder layers -> results/layer_selection.json

Strategies (all exclude the first and last layer):
  bi          lowest Block Influence, 1 - cos(h_in, h_out) per layer (ShortGPT). Our first
              attempt: it picked early layers 2-3 and the pruned model collapsed (88% -> 10%).
  bi_protect  same ranking, but layers 0..3 are never removed.
  block       N *consecutive* layers [l, l+N) with the smallest angular distance between the
              hidden state entering the block and leaving it (Gromov et al., 2024,
              "The Unreasonable Ineffectiveness of the Deeper Layers").
  ablation    remove each layer alone, measure the held-out perplexity increase, drop the N
              layers that hurt least ("importance = measured damage when removed").

Each candidate set is then actually removed and scored by held-out perplexity; the lowest
wins and is written as "best_remove" for prune_layers.py --selection.
Calibration texts (for hidden states) and held-out texts (for perplexity) do not overlap,
and neither overlaps the 50-question eval set.

Usage: python scripts/compare_layer_selection.py [model_dir] [--n 8]
"""
import argparse
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path

import torch
from datasets import load_dataset

from common import RESULTS, TEACHER, load
from layer_importance import calibration_texts


def heldout_texts(n, seed=1):
    """wikitext-2 *test* + GSM8K *train* (different seed from calibration)."""
    rng = random.Random(seed)
    wiki = [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"] if len(t) > 800]
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    half = n // 2
    texts = rng.sample(wiki, half)
    texts += [f"Question: {e['question']}\nAnswer: {e['answer']}" for e in rng.sample(list(gsm), n - half)]
    return texts


@contextmanager
def without_layers(model, remove):
    """Temporarily drop layers (no copy), restoring the full model afterwards."""
    layers, cfg = model.model.layers, model.config
    n0, types0 = cfg.num_hidden_layers, getattr(cfg, "layer_types", None)
    kept = [l for i, l in enumerate(layers) if i not in set(remove)]
    model.model.layers = torch.nn.ModuleList(kept)
    cfg.num_hidden_layers = len(kept)
    if types0:
        cfg.layer_types = [t for i, t in enumerate(types0) if i not in set(remove)]
    try:
        yield model
    finally:
        model.model.layers = layers
        cfg.num_hidden_layers = n0
        if types0:
            cfg.layer_types = types0


@torch.inference_mode()
def perplexity(model, tok, texts, seq_len):
    nll, count = 0.0, 0
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=seq_len).input_ids.to(model.device)
        out = model(input_ids=ids, labels=ids, use_cache=False)
        n = ids.shape[1] - 1
        nll += out.loss.float().item() * n
        count += n
    return math.exp(nll / count)


@torch.inference_mode()
def hidden_states(model, tok, texts, seq_len):
    """Per text: list of n_layers+1 tensors [T, H] (float32, on CPU to save GPU memory)."""
    all_hs = []
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=seq_len).to(model.device)
        hs = model(**ids, output_hidden_states=True, use_cache=False).hidden_states
        all_hs.append([h[0].float().cpu() for h in hs])
    return all_hs


def mean_cos(all_hs, a, b):
    s, c = 0.0, 0
    for hs in all_hs:
        cos = torch.nn.functional.cosine_similarity(hs[a], hs[b], dim=-1).clamp(-1, 1)
        s += cos.sum().item()
        c += cos.numel()
    return s / c


def mean_angular(all_hs, a, b):
    s, c = 0.0, 0
    for hs in all_hs:
        cos = torch.nn.functional.cosine_similarity(hs[a], hs[b], dim=-1).clamp(-1, 1)
        s += (torch.arccos(cos) / math.pi).sum().item()
        c += cos.numel()
    return s / c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", nargs="?", default=str(TEACHER))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--calib", type=int, default=32)
    ap.add_argument("--heldout", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=512)
    args = ap.parse_args()

    model, tok = load(args.model_dir)
    L, N = model.config.num_hidden_layers, args.n
    calib = calibration_texts(args.calib)
    held = heldout_texts(args.heldout)

    base_ppl = perplexity(model, tok, held, args.seq_len)
    print(f"baseline held-out perplexity: {base_ppl:.3f}")

    # hidden_states[L] has the final RMSNorm applied, so only compare indices 0..L-1
    all_hs = hidden_states(model, tok, calib, args.seq_len)
    bi = {i: 1 - mean_cos(all_hs, i, i + 1) for i in range(L - 1)}
    block_dist = {l: mean_angular(all_hs, l, l + N) for l in range(1, L - N)}  # keeps layer 0 and L-1
    del all_hs

    ablation = {}
    for i in range(1, L - 1):
        with without_layers(model, [i]):
            ablation[i] = perplexity(model, tok, held, args.seq_len) - base_ppl
        print(f"remove layer {i:2d} alone: +{ablation[i]:.3f} ppl", flush=True)

    inner = lambda ranking: [i for i in ranking if 0 < i < L - 1]
    best_l = min(block_dist, key=block_dist.get)
    cands = {
        "bi": sorted(inner(sorted(bi, key=bi.get))[:N]),
        "bi_protect": sorted([i for i in inner(sorted(bi, key=bi.get)) if i > 3][:N]),
        "block": list(range(best_l, best_l + N)),
        "ablation": sorted(sorted(ablation, key=ablation.get)[:N]),
    }
    scores = {}
    for name, rem in cands.items():
        with without_layers(model, rem):
            scores[name] = perplexity(model, tok, held, args.seq_len)
        print(f"{name:<11} remove {rem}  ->  ppl {scores[name]:.3f}", flush=True)
    best = min(scores, key=scores.get)

    out = {
        "model_dir": Path(args.model_dir).name, "n_remove": N, "seq_len": args.seq_len,
        "calib_texts": args.calib, "heldout_texts": args.heldout,
        "baseline_ppl": round(base_ppl, 4),
        "block_influence": {i: round(v, 5) for i, v in bi.items()},
        "block_angular_distance": {l: round(v, 5) for l, v in block_dist.items()},
        "single_layer_ablation_delta_ppl": {i: round(v, 4) for i, v in ablation.items()},
        "candidates": {k: {"remove": v, "ppl": round(scores[k], 4)} for k, v in cands.items()},
        "best_strategy": best, "best_remove": cands[best],
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "layer_selection.json").write_text(json.dumps(out, indent=2))
    print(f"\nbest: {best} -> remove {cands[best]}")


if __name__ == "__main__":
    main()
