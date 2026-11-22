"""Recovery for a pruned model: LoRA self-distillation SFT on data/distill.jsonl, then merge.

Sequence-level distillation: the student imitates the original model's own answers
(make_distill_data.py). Loss on response tokens only. LoRA (rank 16) on every linear layer of
the decoder; embeddings / lm_head stay frozen (they are tied). On GPU the frozen base runs in
fp16 with autocast + GradScaler and the LoRA weights stay fp32 (T4 has no bf16).
After training the adapter is merged, so the output is a plain Qwen2 model of the SAME size.

Writes: <out_dir>/ (merged, bf16), results/lora_<tag>/ (adapter only, small),
        results/recover_<tag>.json (loss curve, self held-out ppl before/after)
Usage: python recover_lora.py ../models/exp_X ../models/rec_X --tag X [--epochs 1] [--limit N]
"""
import argparse
import json
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup

import pruning as P
from common import DATA, RESULTS, load
from make_self_calibration import load_self_calib

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def batches(tok, rows, bs, max_len, device, rng):
    enc = [P._encode(tok, r, max_len, "cpu") for r in rows]
    order = list(range(len(enc)))
    rng.shuffle(order)
    # bucket by length inside chunks of 32 batches -> little padding, still shuffled
    chunk = bs * 32
    for c in range(0, len(order), chunk):
        part = sorted(order[c:c + chunk], key=lambda i: enc[i][0].shape[1])
        groups = [part[i:i + bs] for i in range(0, len(part), bs)]
        rng.shuffle(groups)
        for g in groups:
            L = max(enc[i][0].shape[1] for i in g)
            ids = torch.full((len(g), L), tok.pad_token_id)
            lab = torch.full((len(g), L), -100)
            att = torch.zeros((len(g), L), dtype=torch.long)
            for j, i in enumerate(g):
                n = enc[i][0].shape[1]
                ids[j, :n], lab[j, :n], att[j, :n] = enc[i][0][0], enc[i][1][0], 1
            yield ids.to(device), lab.to(device), att.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default=str(DATA / "distill.jsonl"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--limit", type=int, default=0, help="use only N examples (smoke test)")
    args = ap.parse_args()
    t0 = time.time()
    rng = random.Random(0)
    torch.manual_seed(0)

    model, tok = load(args.model_dir)
    gpu = model.device.type == "cuda"
    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    if (DATA / "self_calib.jsonl").exists():
        held = load_self_calib("heldout")[:32]
    else:  # fallback: hold out the last 32 distill rows
        held, rows = rows[-32:], rows[:-32] if len(rows) > 64 else rows
    ppl_before = P.perplexity(model, tok, held)
    print(f"{len(rows)} training examples, self held-out ppl before {ppl_before:.4f}", flush=True)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=TARGETS,
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(rows) / args.bs / args.grad_accum)
    total = max(1, int(steps_per_epoch * args.epochs))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, total // 20), total)
    scaler = torch.amp.GradScaler("cuda", enabled=gpu)
    model.train()
    step, micro, log, run_loss = 0, 0, [], []
    while step < total:
        for ids, lab, att in batches(tok, rows, args.bs, args.max_len, model.device, rng):
            with torch.autocast("cuda", dtype=torch.float16, enabled=gpu):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / args.grad_accum
            scaler.scale(loss).backward()
            run_loss.append(loss.item() * args.grad_accum)
            micro += 1
            if micro % args.grad_accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 10 == 0 or step == total:
                l = sum(run_loss) / len(run_loss)
                run_loss = []
                log.append({"step": step, "loss": round(l, 4)})
                print(f"step {step}/{total} loss {l:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
            if step >= total:
                break

    model.eval()
    adapter_dir = RESULTS / f"lora_{args.tag}"
    model.save_pretrained(adapter_dir)
    model = model.merge_and_unload()
    model.config.use_cache = True
    ppl_after = P.perplexity(model, tok, held)
    model.to(torch.bfloat16).save_pretrained(args.out_dir)
    tok.save_pretrained(args.out_dir)
    res = {"tag": args.tag, "source": args.model_dir, "examples": len(rows), "steps": total,
           "epochs": args.epochs, "lr": args.lr, "rank": args.rank,
           "effective_batch": args.bs * args.grad_accum, "max_len": args.max_len,
           "self_heldout_ppl_before": round(ppl_before, 4), "self_heldout_ppl_after": round(ppl_after, 4),
           "minutes": round((time.time() - t0) / 60, 1), "loss_curve": log}
    (RESULTS / f"recover_{args.tag}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "loss_curve"}, indent=2))


if __name__ == "__main__":
    main()
