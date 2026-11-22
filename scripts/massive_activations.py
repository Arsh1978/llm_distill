"""Diagnose 'massive activations' per layer -> results/massive_activations.json

Hypothesis from the research: in Qwen2.5 a few early layers write huge values into the residual
stream on a handful of tokens (attention sinks, usually the first token). Block Influence averages
cos(h_in, h_out) over ALL tokens, so a layer that changes only those few tokens looks redundant,
yet removing it is catastrophic (our BI pick of layers 2-3 collapsed the model).
For every layer we log: max |h| on token 0, max |h| over other tokens, and how much the layer
changes token 0 vs the average token (1 - cos).

Usage: python scripts/massive_activations.py [model_dir]
"""
import json
import sys

import torch

from common import RESULTS, TEACHER, load
from layer_importance import calibration_texts


@torch.inference_mode()
def main():
    model, tok = load(sys.argv[1] if len(sys.argv) > 1 else TEACHER)
    texts = calibration_texts(8)
    L = model.config.num_hidden_layers
    stats = {i: {"max_tok0": 0.0, "max_rest": 0.0, "change_tok0": 0.0, "change_mean": 0.0} for i in range(L)}
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=256).to(model.device)
        hs = model(**ids, output_hidden_states=True, use_cache=False).hidden_states
        for i in range(L):
            h_in, h_out = hs[i][0].float(), hs[i + 1][0].float()
            cos = torch.nn.functional.cosine_similarity(h_in, h_out, dim=-1)
            s = stats[i]
            s["max_tok0"] = max(s["max_tok0"], h_out[0].abs().max().item())
            s["max_rest"] = max(s["max_rest"], h_out[1:].abs().max().item())
            s["change_tok0"] += (1 - cos[0].item()) / len(texts)
            s["change_mean"] += (1 - cos[1:].mean().item()) / len(texts)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "massive_activations.json").write_text(json.dumps(stats, indent=2))
    print(f"{'layer':>5} {'max|h| tok0':>12} {'max|h| rest':>12} {'1-cos tok0':>11} {'1-cos mean':>11}")
    for i, s in stats.items():
        print(f"{i:>5} {s['max_tok0']:>12.1f} {s['max_rest']:>12.1f} {s['change_tok0']:>11.4f} {s['change_mean']:>11.4f}")


if __name__ == "__main__":
    main()
