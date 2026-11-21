"""Parameter breakdown of a Qwen2-style model -> results/architecture_<name>.json

Usage: python scripts/analyze_architecture.py [model_dir]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

from common import RESULTS, TEACHER, load

GROUPS = [
    ("embedding (tied with lm_head)", ("embed_tokens",)),
    ("attention q/k/v/o", ("q_proj", "k_proj", "v_proj", "o_proj")),
    ("mlp gate/up/down", ("gate_proj", "up_proj", "down_proj")),
    ("norms", ("norm",)),
]


def group_of(name):
    for g, keys in GROUPS:
        if any(k in name for k in keys):
            return g
    return "other"


def main():
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else TEACHER
    model, _ = load(model_dir, dtype=torch.bfloat16)
    cfg = model.config

    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()

    # named_parameters() de-duplicates shared tensors; count unique storage explicitly anyway
    seen, counts = set(), defaultdict(int)
    for name, p in model.named_parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        counts[group_of(name)] += p.numel()
    if not tied:
        counts["lm_head (untied)"] += model.lm_head.weight.numel()
    total = sum(counts.values())

    layer0 = sum(p.numel() for p in model.model.layers[0].parameters())
    n_layers = cfg.num_hidden_layers

    out = {
        "model_dir": model_dir.name,
        "num_layers": n_layers,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_attention_heads": cfg.num_attention_heads,
        "num_kv_heads": cfg.num_key_value_heads,
        "head_dim": cfg.hidden_size // cfg.num_attention_heads,
        "vocab_size": cfg.vocab_size,
        "tied_embeddings": tied,
        "total_params": total,
        "params_per_layer": layer0,
        "breakdown": {k: {"params": v, "pct": round(100 * v / total, 2)} for k, v in counts.items()},
        "bf16_size_gb": round(total * 2 / 1e9, 2),
        "pct_removed_per_layer": round(100 * layer0 / total, 2),
        "pct_removed_if_25pct_layers": round(100 * layer0 * round(n_layers * 0.25) / total, 2),
    }
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"architecture_{model_dir.name}.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
