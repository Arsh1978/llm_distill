"""Run one pruning experiment at a fixed ~20% parameter budget and save the pruned model.

Usage:
  python scripts/run_pruning_experiment.py <experiment> [--src models/qwen2.5-3b-instruct]
  python scripts/run_pruning_experiment.py --list

Writes models/exp_<experiment>/ (HF format, bf16) and results/exp_<experiment>.json with the
removed components, parameter counts and two perplexities:
  heldout_ppl       generic text (wikitext-2 test + GSM8K train Q&A), all tokens
  self_heldout_ppl  the original model's own held-out reasoning answers, response tokens only
Then evaluate:  python scripts/run_eval.py models/exp_<experiment> exp_<experiment> --batch-size 16

Budget: 8 of 36 layers = 616.6M params (20.0%); MLP 11008 -> 8192 = 622.9M (20.2%);
hybrid 4 layers + MLP 9472 in the other 32 = 609.3M (19.7%). 8192 and 9472 are multiples of 256
(llama.cpp k-quant block size).

Calibration ("_self" experiments): data/self_calib.jsonl from make_self_calibration.py, i.e. the
dense model's own correct answers to GSM8K-train / ARC-train prompts, loss on response tokens.
"_wiki" experiments use generic text (wikitext-2 train + GSM8K train Q&A) for comparison.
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
from make_self_calibration import load_self_calib

EXPERIMENTS = {
    "depth_block8_self": "8 consecutive layers with smallest angular distance (Gromov et al.)",
    "depth_block8_replaceme_self": "same block + ReplaceMe least-squares linear map folded into the preceding down_proj",
    "depth_greedy8_self": "iterative greedy removal: each step drop the layer whose removal raises the "
                          "response-token loss on self-generated reasoning the least (SLEB / task-driven)",
    "width_minitron8192_self": "MLP 11008 -> 8192 in every layer, Minitron activation importance",
    "width_minitron8192_ls_self": "same + bias-free least-squares compensation of down_proj (FASP/SlimGPT-style)",
    "width_minitron8192_wiki": "same as width_minitron8192_self but calibrated on generic text (calibration ablation)",
    "hybrid_block4_minitron9472_ls_self": "4-layer angular block + MLP 11008 -> 9472 (Minitron + LS compensation)",
}


LS_DTYPE = torch.float32   # --ls-fp64 switches the LS compensation to float64


def width(model, tok, calib, size, compensate, log):
    scores = P.mlp_neuron_scores(model, tok, calib)
    keep = P.topk_keep([s["minitron"] for s in scores], size)
    if compensate:
        log("  least-squares compensation of down_proj ...")
        P.compensate_down_proj(model, tok, calib, keep, gram_dtype=LS_DTYPE)
    P.prune_mlp_neurons(model, keep)


import re

# Higher budgets (35% / 45%) for the top-3 candidates. Per MLP neuron across 36 layers = 221,184
# params; per layer = 77.08M.  35%: 14 layers (35.0%) or MLP 6144 (34.9%);
# 45%: 18 layers (45.0%) or MLP 4864 (44.0%). Widths are multiples of 256.
for _w, _pct in ((6144, 35), (4864, 45)):
    EXPERIMENTS[f"width_minitron{_w}_self"] = f"MLP 11008 -> {_w} (~{_pct}%), Minitron importance"
    EXPERIMENTS[f"width_minitron{_w}_ls_self"] = f"MLP 11008 -> {_w} (~{_pct}%), Minitron + LS compensation"
# Qwen2.5-1.5B (MLP 8960): 3840 keeps 42.9% of the neurons, the multiple of 256 closest to
# the 3B's 4864/11008 = 44.2% (3968 would not be a multiple of 256).
EXPERIMENTS["width_minitron3840_ls_self"] = "MLP 8960 -> 3840 (Qwen2.5-1.5B), Minitron + LS compensation"
for _n, _pct in ((14, 35), (18, 45)):
    EXPERIMENTS[f"depth_block{_n}_replaceme_self"] = f"{_n}-layer angular block (~{_pct}%) + ReplaceMe"


def run(name, model, tok, calib, log):
    info = {}
    if name not in EXPERIMENTS:
        raise SystemExit(f"unknown experiment {name}; use --list")
    m = re.match(r"depth_block(\d+)_", name)
    if m:
        n = int(m.group(1))
        start, dist = P.block_by_angular_distance(model, tok, calib, n)
        remove = list(range(start, start + n))
        info["block_angular_distance"] = {k: round(v, 5) for k, v in dist.items()}
        if "replaceme" in name:
            P.replaceme_fold(model, tok, calib, start, n)
            info["replaceme_folded_into_layer"] = start - 1
        P.remove_layers(model, remove)
        info["removed_layers"] = remove
    elif name.startswith("depth_greedy8"):
        # protect the attention-sink layers measured on this model: 0-3 form it, 34-35 cancel it
        remove, trace = P.greedy_ppl_removal(model, tok, calib[:32], 8, protect=(0, 1, 2, 3, 34), log=log)
        P.remove_layers(model, remove)
        info.update(removed_layers=remove, greedy_trace=trace)
    elif name.startswith("width_minitron"):
        size = int(re.match(r"width_minitron(\d+)_", name).group(1))
        width(model, tok, calib, size, "_ls" in name, log)
        info.update(importance="minitron", intermediate_size=size, ls_compensation="_ls" in name)
    elif name.startswith("hybrid_block4"):
        start, _ = P.block_by_angular_distance(model, tok, calib, 4)
        remove = list(range(start, start + 4))
        P.remove_layers(model, remove)
        width(model, tok, calib, 9472, True, log)
        info.update(removed_layers=remove, importance="minitron", intermediate_size=9472, ls_compensation=True)
    else:
        raise SystemExit(f"unknown experiment {name}; use --list")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", nargs="?")
    ap.add_argument("--src", default=str(TEACHER))
    ap.add_argument("--calib", type=int, default=128)
    ap.add_argument("--heldout", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--self-calib", help="self-calibration file (default data/self_calib.jsonl, the 3B's answers)")
    ap.add_argument("--out-suffix", default="", help="appended to models/exp_<name> and results/exp_<name>.json")
    ap.add_argument("--ls-fp64", action="store_true", help="LS compensation in float64 (ill-conditioned models)")
    args = ap.parse_args()
    global LS_DTYPE
    if args.ls_fp64:
        LS_DTYPE = torch.float64
    if args.list or not args.experiment:
        for k, v in EXPERIMENTS.items():
            print(f"{k:<36} {v}")
        return

    t0 = time.time()
    log = lambda s: print(s, flush=True)
    model, tok = load(args.src)
    calib = calibration_texts(args.calib) if args.experiment.endswith("_wiki") else load_self_calib("calib", args.self_calib)[: args.calib]
    held = heldout_texts(args.heldout)
    self_held = load_self_calib("heldout", args.self_calib)[: args.heldout]
    before = P.count_params(model)
    base = (P.perplexity(model, tok, held, args.seq_len), P.perplexity(model, tok, self_held, args.seq_len))
    log(f"baseline: {before:,} params, held-out ppl {base[0]:.3f}, self held-out ppl {base[1]:.3f}, "
        f"{len(calib)} calibration examples")

    info = run(args.experiment, model, tok, calib, log)
    after = P.count_params(model)
    ppl = (P.perplexity(model, tok, held, args.seq_len), P.perplexity(model, tok, self_held, args.seq_len))

    out_dir = MODELS / f"exp_{args.experiment}{args.out_suffix}"
    assert not out_dir.exists(), f"{out_dir} exists; refusing to overwrite"
    model.to(torch.bfloat16).save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    res = {
        "experiment": args.experiment, "description": EXPERIMENTS[args.experiment],
        "source": Path(args.src).name, "self_calib": args.self_calib, "ls_dtype": str(LS_DTYPE), "params_before": before, "params_after": after,
        "params_removed_pct": round(100 * (before - after) / before, 2),
        "num_layers": model.config.num_hidden_layers, "intermediate_size": model.config.intermediate_size,
        "baseline_heldout_ppl": round(base[0], 4), "heldout_ppl": round(ppl[0], 4),
        "baseline_self_heldout_ppl": round(base[1], 4), "self_heldout_ppl": round(ppl[1], 4),
        "calibration": "generic" if args.experiment.endswith("_wiki") else "self",
        "calib_examples": len(calib), "seq_len": args.seq_len,
        "minutes": round((time.time() - t0) / 60, 1), **info,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"exp_{args.experiment}{args.out_suffix}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("block_angular_distance", "greedy_trace")}, indent=2))


if __name__ == "__main__":
    main()
