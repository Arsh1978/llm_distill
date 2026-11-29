"""Full-parameter logit distillation (KD) of a pruned model from the original 3B (live teacher).

Loss, on answer tokens only (the prompt is context, as in recover_lora.py):
    alpha * T^2 * KL(teacher || student) at temperature T   +   (1 - alpha) * CE(next token)
over the full vocabulary (151,936), summed over every answer token of an optimizer step and
divided once by that step's answer-token count (every token weighs the same, however the
tokens are spread over rows or chunks). Defaults T=1, alpha=0.9 (T=2 was tried: in a
20-step A/B it gave worse held-out KL and perplexity at T=1, which is what generation uses).

Speed-ups that do NOT change the maths (each one is checked by --selftest before training):
  packing       several examples per row of up to --row-len tokens, positions restart at 0 for
                each example and attention_mask=None, so transformers builds a block-diagonal
                causal mask: an example never sees another one, and no padding is computed
  chunked loss  lm_head + log-softmax + KL on --chunk answer tokens at a time, inside
                torch.utils.checkpoint, so the 151,936-wide logits never exist for a whole row
  no gradient checkpointing in the decoder; teacher runs without autograd

Precision: student master weights fp32 with bf16 autocast for the decoder (small updates are
not rounded away, which pure-bf16 weights would do at lr ~1e-5); lm_head/softmax/KL in fp32
(TF32 matmul); 8-bit AdamW states (bitsandbytes). Embeddings are frozen; they are tied with
lm_head, so the output layer stays frozen too. Teacher in bf16.

Writes: <out_dir>/ (bf16), <out_dir>_half/ (checkpoint at 50% of the steps),
        results/kd_<tag>.json (loss curve, held-out KL / ppl before, at 50%, after)
Usage:  python recover_kd.py STUDENT_DIR OUT_DIR --tag X --data ../data/distill_kd.jsonl
        python recover_kd.py STUDENT_DIR OUT_DIR --tag X --selftest      (checks only, no training)
        python recover_kd.py STUDENT_DIR OUT_DIR --tag X --max-steps 20 --no-save   (smoke test)
"""
import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

import pruning as P
from common import DATA, RESULTS, TEACHER
from make_self_calibration import load_self_calib

DEV = "cuda"


# ------------------------------------------------------------------ data
def encode(tok, ex, max_len):
    """One {"prompt","response"} example -> (ids, tgt), both 1-D on CPU.
    Same chat format and masking as recover_lora.py (pruning._encode). tgt is already shifted:
    tgt[t] = ids[t+1] if token t+1 is an answer token, else -100 (prompt, and the last position),
    so position t of the logits is scored against tgt[t] with no further shifting."""
    ids, labels = P._encode(tok, ex, max_len, "cpu")
    ids, labels = ids[0], labels[0]
    tgt = torch.full_like(ids, -100)
    tgt[:-1] = labels[1:]
    return ids, tgt


def pack(examples, row_len, rng, window=16):
    """Shuffle, then put each example into the first of the last `window` rows that still has
    room (a row never exceeds row_len). Returns rows as lists of example indices."""
    order = list(range(len(examples)))
    rng.shuffle(order)
    rows, used = [], []
    for i in order:
        n = len(examples[i][0])
        assert n <= row_len, f"example of {n} tokens > row_len {row_len}"
        for r in range(max(0, len(rows) - window), len(rows)):
            if used[r] + n <= row_len:
                rows[r].append(i)
                used[r] += n
                break
        else:
            rows.append([i])
            used.append(n)
    rng.shuffle(rows)
    return rows


def row_tensors(examples, idx):
    """Concatenate the examples of one row. position_ids restart at 0 for each example; that
    restart is what transformers uses to detect the packed examples and mask between them."""
    ids = torch.cat([examples[i][0] for i in idx])
    tgt = torch.cat([examples[i][1] for i in idx])
    pos = torch.cat([torch.arange(len(examples[i][0])) for i in idx])
    return ids[None].to(DEV), tgt.to(DEV), pos[None].to(DEV)


# ------------------------------------------------------------------ model / loss
def hidden(model, ids, pos):
    """Final hidden states (after the last norm) of one row, shape (L, hidden).
    attention_mask=None + position_ids + no cache -> per-example (block-diagonal) causal mask."""
    out = model.model(input_ids=ids, position_ids=pos, attention_mask=None, use_cache=False)
    return out.last_hidden_state[0]


def chunk_loss(h_s, h_t, tgt, W_s, W_t, T, alpha):
    """Summed (not averaged) loss over one chunk of answer positions, in fp32.
    Returns (alpha*T^2*KL_sum + (1-alpha)*CE_sum, KL_sum, CE_sum)."""
    with torch.autocast("cuda", enabled=False):
        s = F.linear(h_s.float(), W_s.float())
        with torch.no_grad():
            t = F.linear(h_t.float(), W_t)
            lt = F.log_softmax(t / T, dim=-1)
        ls = F.log_softmax(s / T, dim=-1)
        kl = (lt.exp() * (lt - ls)).sum()            # KL(teacher || student), forward KL
        ce = F.cross_entropy(s, tgt, reduction="sum")  # plain next-token loss at T=1
        return alpha * T * T * kl + (1 - alpha) * ce, kl.detach(), ce.detach()


def row_loss(student, teacher, W_t, ids, tgt, pos, T, alpha, chunk, train=True, amp=True):
    """Summed loss terms of one packed row + its number of answer tokens.
    amp=False runs the student decoder in full fp32 (self-test only)."""
    with torch.no_grad():
        h_t = hidden(teacher, ids, pos)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        h_s = hidden(student, ids, pos)
    m = tgt != -100
    hs, ht, tg = h_s[m], h_t[m], tgt[m]
    W_s = student.lm_head.weight
    total = kl = ce = 0.0
    for a in range(0, len(tg), chunk):
        args = (hs[a:a + chunk], ht[a:a + chunk], tg[a:a + chunk], W_s, W_t, T, alpha)
        l, k, c = checkpoint(chunk_loss, *args, use_reentrant=False) if train else chunk_loss(*args)
        total, kl, ce = total + l, kl + k, ce + c
    return total, kl, ce, int(m.sum())


@torch.no_grad()
def heldout(student, teacher, W_t, examples, chunk):
    """Mean per-token KL(teacher || student) and self perplexity on held-out teacher answers,
    both at T=1 (what greedy generation uses), whatever T the training loss uses."""
    student.eval()
    kl = ce = n = 0.0
    for e in examples:
        ids, tgt, pos = row_tensors([e], [0])
        _, k, c, m = row_loss(student, teacher, W_t, ids, tgt, pos, 1.0, 0.0, chunk, train=False)
        kl, ce, n = kl + float(k), ce + float(c), n + m
    student.train()
    return {"kl": round(kl / n, 5), "ppl": round(math.exp(ce / n), 4)}


def save_ckpt(student, tok, out_dir):
    """bf16 copy of the current weights, made in CPU RAM (no extra GPU memory mid-training); the
    fp32 training weights are left untouched. lm_head.weight is left out: it is tied to
    embed_tokens (tie_word_embeddings=True)."""
    sd = {k: v.detach().to("cpu", torch.bfloat16) for k, v in student.state_dict().items() if k != "lm_head.weight"}
    student.save_pretrained(out_dir, state_dict=sd)
    cfg = json.loads((Path(out_dir) / "config.json").read_text())
    cfg["dtype"] = "bfloat16"
    (Path(out_dir) / "config.json").write_text(json.dumps(cfg, indent=2))
    tok.save_pretrained(out_dir)


# ------------------------------------------------------------------ self-test
def selftest(student, teacher, W_t, tok, examples, args):
    """Checks that the speed-ups compute exactly what plain, unpacked, unchunked training would."""
    ok = True

    def check(name, val, limit, cmp="<"):
        nonlocal ok
        good = val < limit if cmp == "<" else val > limit
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}: {val:.3e} (must be {cmp} {limit:.0e})", flush=True)

    student.eval()
    idx = [0, 1, 2]
    lens = [len(examples[i][0]) for i in idx]
    print(f"selftest on 3 examples of {lens} tokens", flush=True)

    # 1. packing: packed row == each example on its own (fp32, no autocast -> only kernel noise)
    with torch.no_grad():
        sep = torch.cat([hidden(student, *[t for k, t in enumerate(row_tensors(examples, [i])) if k != 1])
                         for i in idx])
        ids, tgt, pos = row_tensors(examples, idx)
        packed = hidden(student, ids, pos)
        # control: the same row as ONE long sequence (no restart) -> examples 2 and 3 see example 1
        leaky = hidden(student, ids, torch.arange(ids.shape[1], device=DEV)[None])
    scale = sep.abs().max().item()
    a = lens[0]
    check("1a packed vs separate, example 1 (relative max diff)", (packed[:a] - sep[:a]).abs().max().item() / scale, 1e-4)
    check("1b packed vs separate, examples 2-3 (relative max diff)", (packed[a:] - sep[a:]).abs().max().item() / scale, 1e-4)
    check("1c control: no per-example mask DOES change examples 2-3", (leaky[a:] - sep[a:]).abs().max().item() / scale, 1e-2, ">")

    # 2. our CE (shifted tgt, answer tokens only) == HF's own loss on the same example
    ex0 = {"prompt": examples[0][2]["prompt"], "response": examples[0][2]["response"]}
    hf_ids, hf_lab = P._encode(tok, ex0, args.max_len, DEV)
    with torch.no_grad():
        hf_loss = student(input_ids=hf_ids, labels=hf_lab, use_cache=False).loss.item()
        ids0, tgt0, pos0 = row_tensors(examples, [0])
        h0 = hidden(student, ids0, pos0)
        m0 = tgt0 != -100
        _, _, ce0 = chunk_loss(h0[m0], h0[m0], tgt0[m0], student.lm_head.weight, W_t, args.T, 0.0)
    check("2  our CE vs HF loss (relative diff)", abs(ce0.item() / int(m0.sum()) - hf_loss) / hf_loss, 1e-4)

    # 3. KL(teacher || teacher) == 0, and KL(teacher || student) > 0
    with torch.no_grad():
        ht = hidden(teacher, ids, pos)
        m = tgt != -100
        _, kl_tt, _ = chunk_loss(ht[m], ht[m], tgt[m], W_t, W_t, args.T, args.alpha)
        _, kl_ts, _ = chunk_loss(packed[m], ht[m], tgt[m], student.lm_head.weight, W_t, args.T, args.alpha)
    check("3a KL(teacher||teacher) per token", abs(kl_tt.item()) / int(m.sum()), 1e-5)
    check("3b KL(teacher||student) per token is > 0", kl_ts.item() / int(m.sum()), 1e-4, ">")

    # 4. chunked loss + grads == one-chunk loss + grads
    student.train()
    probe = [student.model.layers[-1].mlp.down_proj.weight, student.model.layers[0].self_attn.q_proj.weight]
    names = ["last layer down_proj", "first layer q_proj"]

    def run(ch, amp):
        student.zero_grad(set_to_none=True)
        total, _, _, n = row_loss(student, teacher, W_t, ids, tgt, pos, args.T, args.alpha, ch, amp=amp)
        (total / n).backward()
        out = (total.item() / n, [p.grad.detach().clone() for p in probe])
        student.zero_grad(set_to_none=True)
        return out

    rel = lambda x, y: ((x - y).norm() / y.norm()).item()
    # 4a/4b: the maths, in full fp32 (only kernel noise left, ~1e-6)
    (l1, g1), (l2, g2) = run(64, False), run(10 ** 9, False)
    check("4a fp32: chunked vs one-chunk loss (relative diff)", abs(l1 - l2) / abs(l2), 1e-5)
    for j in range(2):
        check(f"4b fp32: chunked vs one-chunk grad, {names[j]} (relative norm diff)", rel(g1[j], g2[j]), 1e-3)
    # 4c: in training precision (bf16 decoder) chunking must not add more than the noise that
    # running the SAME step twice already has (attention backward is not deterministic)
    (_, b1), (_, b2), (_, b3) = run(64, True), run(10 ** 9, True), run(10 ** 9, True)
    for j in range(2):
        floor, diff = rel(b3[j], b2[j]), rel(b1[j], b2[j])
        print(f"       bf16 {names[j]}: chunked vs one-chunk {diff:.3e}, same step twice {floor:.3e}")
        check(f"4c bf16: chunking adds no more than run-to-run noise, {names[j]} (diff / max(3*noise, 1e-3))",
              diff / max(3 * floor, 1e-3), 1.0)

    # 5. frozen / tied weights
    tied = student.lm_head.weight is student.model.embed_tokens.weight
    frozen = not student.model.embed_tokens.weight.requires_grad
    print(f"  [{'PASS' if tied and frozen else 'FAIL'}] 5  lm_head tied to embeddings: {tied}, embeddings frozen: {frozen}")
    ok &= tied and frozen

    # 6. checkpoint save -> reload gives exactly the bf16 weights, still tied, same width
    tmp = Path(args.out_dir + "_selftest_ckpt")
    save_ckpt(student, tok, tmp)
    re = AutoModelForCausalLM.from_pretrained(tmp, dtype=torch.bfloat16)
    sd = student.state_dict()
    bad = [k for k, v in re.state_dict().items() if not torch.equal(v, sd[k].detach().to("cpu", torch.bfloat16))]
    same = not bad and re.lm_head.weight.data_ptr() == re.model.embed_tokens.weight.data_ptr() \
        and re.config.intermediate_size == student.config.intermediate_size
    print(f"  [{'PASS' if same else 'FAIL'}] 6  save/reload: {len(bad)} tensors differ, tied, "
          f"intermediate_size {re.config.intermediate_size}")
    ok &= same
    del re
    shutil.rmtree(tmp)
    print("SELFTEST", "PASSED" if ok else "FAILED", flush=True)
    return ok


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("student_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--teacher", default=str(TEACHER))
    ap.add_argument("--data", default=str(DATA / "distill_kd.jsonl"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--row-len", type=int, default=4096)
    ap.add_argument("--rows-per-step", type=int, default=16, help="rows (each up to row-len tokens) per optimizer step")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=2048, help="truncate a single example to this many tokens")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke test)")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)
    # exact fp32 for the self-test comparisons; TF32 is switched on only for training (below)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    tok = AutoTokenizer.from_pretrained(args.student_dir)
    student = AutoModelForCausalLM.from_pretrained(args.student_dir, dtype=torch.float32,
                                                   attn_implementation="sdpa").to(DEV)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16,
                                                   attn_implementation="sdpa").to(DEV).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student.config.use_cache = False
    student.model.embed_tokens.weight.requires_grad_(False)   # tied -> lm_head frozen too
    assert student.lm_head.weight is student.model.embed_tokens.weight, "expected tied embeddings"
    assert student.lm_head.weight.shape == teacher.lm_head.weight.shape, "student/teacher vocab differ"
    W_t = teacher.lm_head.weight.float()                       # fp32 copy for the teacher logits
    train_params = [p for p in student.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in train_params)
    print(f"student {sum(p.numel() for p in student.parameters()) / 1e9:.3f}B params, "
          f"trainable {n_train / 1e9:.3f}B (embeddings frozen)", flush=True)

    rows_json = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    examples = [(*encode(tok, r, args.max_len), r) for r in rows_json]
    held_rows = load_self_calib("heldout")
    held = [(*encode(tok, r, args.max_len), r) for r in held_rows]
    # no leakage: training prompts must not be held-out prompts or eval questions
    train_prompts = {r["prompt"] for r in rows_json}
    assert not train_prompts & {r["prompt"] for r in held_rows}, "held-out prompt in training data"
    for ev in ("eval_set.jsonl", "eval_set_700.jsonl"):
        ev_prompts = {json.loads(l)["prompt"] for l in open(DATA / ev, encoding="utf-8")}
        assert not train_prompts & ev_prompts, f"{ev} prompt in training data"
    print(f"{len(examples)} training examples, {sum(len(e[0]) for e in examples) / 1e6:.2f}M tokens "
          f"({sum(int((e[1] != -100).sum()) for e in examples) / 1e6:.2f}M answer tokens); "
          f"{len(held)} held-out", flush=True)

    if args.selftest:
        raise SystemExit(0 if selftest(student, teacher, W_t, tok, examples, args) else 1)
    torch.backends.cuda.matmul.allow_tf32 = True   # training: TF32 for the fp32 lm_head/KL matmuls
    torch.backends.cudnn.allow_tf32 = True

    rows = []
    for ep in range(math.ceil(args.epochs)):
        rows += pack(examples, args.row_len, random.Random(ep))
    rows = rows[:int(len(rows) * args.epochs / math.ceil(args.epochs))]
    fill = sum(len(examples[i][0]) for r in rows for i in r) / (len(rows) * args.row_len)
    total = math.ceil(len(rows) / args.rows_per_step)
    if args.max_steps:
        total = min(total, args.max_steps)
    print(f"{len(rows)} packed rows (fill {fill:.1%}), {total} optimizer steps of "
          f"{args.rows_per_step} rows", flush=True)

    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(train_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(3, total // 20), total)

    res = {"tag": args.tag, "student": args.student_dir, "teacher": args.teacher, "data": args.data,
           "examples": len(examples), "T": args.T, "alpha": args.alpha, "lr": args.lr,
           "epochs": args.epochs, "steps": total, "rows_per_step": args.rows_per_step,
           "row_len": args.row_len, "trainable_params": n_train}
    res["self_heldout_ppl_before"] = round(P.perplexity(student, tok, held_rows[:32]), 4)  # as recover_lora.py
    res["heldout_before"] = heldout(student, teacher, W_t, held, args.chunk)
    print(f"before: self ppl (32, as LoRA) {res['self_heldout_ppl_before']}, held-out {res['heldout_before']}", flush=True)

    student.train()
    log, tok_seen, t_train = [], 0, time.time()
    for step in range(total):
        group = [row_tensors(examples, r) for r in rows[step * args.rows_per_step:(step + 1) * args.rows_per_step]]
        n_step = sum(int((g[1] != -100).sum()) for g in group)   # answer tokens in this whole step
        kl_s = ce_s = 0.0
        for ids, tgt, pos in group:
            tot, kl, ce, _ = row_loss(student, teacher, W_t, ids, tgt, pos, args.T, args.alpha, args.chunk)
            (tot / n_step).backward()
            kl_s, ce_s = kl_s + kl, ce_s + ce
            tok_seen += ids.shape[1]
        gnorm = torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        kl_t, ce_t = float(kl_s) / n_step, float(ce_s) / n_step
        if not (math.isfinite(kl_t) and math.isfinite(ce_t)):
            raise SystemExit(f"non-finite loss at step {step + 1}: kl {kl_t} ce {ce_t}")
        el = time.time() - t_train
        log.append({"step": step + 1, "kl": round(kl_t, 5), "ce": round(ce_t, 5), "gnorm": round(float(gnorm), 3),
                    "lr": sched.get_last_lr()[0]})
        if (step + 1) % 5 == 0 or step < 5 or step + 1 == total:
            print(f"step {step + 1}/{total} kl {kl_t:.4f} ce {ce_t:.4f} gnorm {float(gnorm):.2f} "
                  f"lr {sched.get_last_lr()[0]:.2e} | {tok_seen / el:,.0f} tok/s, "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB peak, {el / 60:.1f} min", flush=True)
        if step + 1 == total // 2 and not args.no_save and not args.max_steps:
            res["heldout_half"] = heldout(student, teacher, W_t, held, args.chunk)
            save_ckpt(student, tok, args.out_dir + "_half")
            print(f"50% checkpoint saved, held-out {res['heldout_half']}", flush=True)

    res["heldout_after"] = heldout(student, teacher, W_t, held, args.chunk)
    student.eval()
    res["self_heldout_ppl_after"] = round(P.perplexity(student, tok, held_rows[:32]), 4)
    res.update(tokens_per_s=round(tok_seen / (time.time() - t_train)), train_tokens=tok_seen,
               peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1),
               minutes=round((time.time() - t0) / 60, 1), loss_curve=log)
    print(f"after: self ppl {res['self_heldout_ppl_after']}, held-out {res['heldout_after']}", flush=True)
    if not args.no_save:
        save_ckpt(student, tok, args.out_dir)
        (RESULTS / f"kd_{args.tag}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "loss_curve"}, indent=2))


if __name__ == "__main__":
    main()
