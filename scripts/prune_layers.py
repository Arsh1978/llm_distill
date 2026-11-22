"""Remove whole decoder layers and save a valid, smaller Qwen2 model.

Usage:
  python scripts/prune_layers.py <src_model_dir> <out_dir> --remove 25 26 27 ...
  python scripts/prune_layers.py <src_model_dir> <out_dir> --auto 8   # use layer_importance json

--auto N removes the N layers with the lowest Block Influence, never the first or last layer
(layer 0 builds the representation from embeddings; the last feeds lm_head directly).
"""
import argparse
import json
from pathlib import Path

import torch

from common import RESULTS, load


def prune(model, remove):
    remove = set(remove)
    kept = [l for i, l in enumerate(model.model.layers) if i not in remove]
    for new_idx, layer in enumerate(kept):
        layer.self_attn.layer_idx = new_idx   # KV-cache slot must match new position
    model.model.layers = torch.nn.ModuleList(kept)
    cfg = model.config
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = [t for i, t in enumerate(cfg.layer_types) if i not in remove]
    cfg.num_hidden_layers = len(kept)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--remove", type=int, nargs="*")
    ap.add_argument("--auto", type=int)
    ap.add_argument("--selection", help="json with 'best_remove' (from compare_layer_selection.py)")
    args = ap.parse_args()

    model, tok = load(args.src, dtype=torch.bfloat16)   # keep original precision on disk
    n = model.config.num_hidden_layers
    if args.selection:
        remove = sorted(json.loads(Path(args.selection).read_text())["best_remove"])
    elif args.auto:
        imp = json.loads((RESULTS / f"layer_importance_{Path(args.src).name}.json").read_text())
        cand = [i for i in imp["least_important_first"] if i not in (0, n - 1)]
        remove = sorted(cand[: args.auto])
    else:
        remove = sorted(args.remove)

    before = sum(p.numel() for p in model.parameters())
    prune(model, remove)
    after = sum(p.numel() for p in model.parameters())
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(), "tying lost"

    out = Path(args.out)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    info = {"source": Path(args.src).name, "removed_layers": remove, "layers_before": n,
            "layers_after": n - len(remove), "params_before": before, "params_after": after,
            "params_removed_pct": round(100 * (before - after) / before, 2)}
    (out / "pruning_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
