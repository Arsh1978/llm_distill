"""Run one pruning experiment at a fixed parameter budget and save the pruned model.

Usage:
  python scripts/run_pruning_experiment.py <experiment> [--src models/qwen2.5-3b-instruct]
  python scripts/run_pruning_experiment.py --list

Writes models/exp_<experiment>/ (HF format, bf16) and results/exp_<experiment>.json with the
removed components, parameter counts and held-out perplexity. Then evaluate with:
  python scripts/run_eval.py models/exp_<experiment> exp_<experiment> --batch-size 16

All experiments remove ~20% of parameters (8 of 36 layers = 616.6M params, or the equivalent
MLP width 11008 -> 8192 = 622.9M) so they are compared at an equal budget.
"""
import argparse
import json
import time
from pathlib import Path

import torch

import pruning as P
from common import MODELS, RESULTS, TEACHER, load
from compare_layer_selection import heldout_texts
from layer_importance import calibration_texts

EXPERIMENTS = {
    "depth_block8": "8 consecutive layers with smallest angular distance (Gromov et al.)",
    "depth_block8_replaceme": "depth_block8 + ReplaceMe linear map folded into preceding down_proj",
    "depth_greedy8": "iterative greedy removal: each step drop the layer that raises calib ppl least (SLEB-style)",
    "depth_last8": "remove the 8 layers before the final layer (27-34), reverse-order pruning (Lu et al.)",
    "width_act8192": "MLP neurons 11008 -> 8192 in every layer, importance = activation L2 (Minitron-style)",
    "width_wanda8192": "MLP neurons 11008 -> 8192, importance = activation L2 x ||W_down column|| (Wanda-sp)",
    "hybrid_block4_wanda9472": "4-layer angular block + MLP 11008 -> 9472 (Wanda-sp) in the remaining layers",
}


def run(name, model, tok, calib, log):
    info = {}
    if name.startswith("depth_block8"):
        start, dist = P.block_by_angular_distance(model, tok, calib, 8)
        remove = list(range(start, start + 8))
        info["block_angular_distance"] = {k: round(v, 5) for k, v in dist.items()}
        if name.endswith("replaceme"):
            P.replaceme_fold(model, tok, calib, start, 8)
            info["replaceme_folded_into_layer"] = start - 1
        P.remove_layers(model, remove)
        info["removed_layers"] = remove
    elif name == "depth_greedy8":
        remove, trace = P.greedy_ppl_removal(model, tok, calib[:16], 8, log=log)
        P.remove_layers(model, remove)
        info.update(removed_layers=remove, greedy_trace=trace)
    elif name == "depth_last8":
        L = model.config.num_hidden_layers
        remove = list(range(L - 9, L - 1))
        P.remove_layers(model, remove)
        info["removed_layers"] = remove
    elif name.startswith("width_"):
        key = "act_l2" if "act" in name else "wanda"
        scores = P.mlp_neuron_scores(model, tok, calib)
        P.prune_mlp_neurons(model, P.topk_keep([s[key] for s in scores], 8192))
        info.update(importance=key, intermediate_size=8192)
    elif name == "hybrid_block4_wanda9472":
        start, _ = P.block_by_angular_distance(model, tok, calib, 4)
        remove = list(range(start, start + 4))
        P.remove_layers(model, remove)
        scores = P.mlp_neuron_scores(model, tok, calib)
        P.prune_mlp_neurons(model, P.topk_keep([s["wanda"] for s in scores], 9472))
        info.update(removed_layers=remove, importance="wanda", intermediate_size=9472)
    else:
        raise SystemExit(f"unknown experiment {name}; use --list")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", nargs="?")
    ap.add_argument("--src", default=str(TEACHER))
    ap.add_argument("--calib", type=int, default=64)
    ap.add_argument("--heldout", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list or not args.experiment:
        for k, v in EXPERIMENTS.items():
            print(f"{k:<26} {v}")
        return

    t0 = time.time()
    model, tok = load(args.src)
    calib = calibration_texts(args.calib)
    held = heldout_texts(args.heldout)
    before = P.count_params(model)
    base_ppl = P.perplexity(model, tok, held, args.seq_len)
    print(f"baseline: {before:,} params, held-out ppl {base_ppl:.3f}", flush=True)

    info = run(args.experiment, model, tok, calib, lambda s: print(s, flush=True))
    after = P.count_params(model)
    ppl = P.perplexity(model, tok, held, args.seq_len)

    out_dir = MODELS / f"exp_{args.experiment}"
    model.to(torch.bfloat16).save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    res = {
        "experiment": args.experiment, "description": EXPERIMENTS[args.experiment],
        "source": Path(args.src).name, "params_before": before, "params_after": after,
        "params_removed_pct": round(100 * (before - after) / before, 2),
        "num_layers": model.config.num_hidden_layers, "intermediate_size": model.config.intermediate_size,
        "baseline_ppl": round(base_ppl, 4), "heldout_ppl": round(ppl, 4),
        "calib_texts": args.calib, "heldout_texts": args.heldout, "seq_len": args.seq_len,
        "minutes": round((time.time() - t0) / 60, 1), **info,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"exp_{args.experiment}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("block_angular_distance", "greedy_trace")}, indent=2))


if __name__ == "__main__":
    main()
