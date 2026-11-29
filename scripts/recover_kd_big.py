"""Large-scale logit distillation (100M+ tokens), built on recover_kd.py.

Same loss, precision and chunking as recover_kd.py (its functions are reused unchanged):
    alpha * T^2 * KL(teacher || student) + (1 - alpha) * CE,  T=1, alpha=0.9, answer tokens only,
    full vocabulary, summed per optimizer step and divided once by that step's token count.

New here:
  data          multi-turn chats (loss on every assistant turn), raw text (loss on every token)
                and the old {"prompt","response"} rows, all encoded by encode_any(); the data
                builder (build_kd_mix.py) uses the same function and stores token ids on disk
  attention     flex_attention (~1.8x faster than sdpa here). transformers compiles it for a
                fixed shape, so every training row is padded to exactly --row-len tokens; the
                padding is its own packed block (positions restart, no loss) and cannot be seen
                by real tokens. Held-out metrics run on sdpa (variable lengths).
  schedule      WSD: linear warmup, constant lr, linear decay to 0 over the last --decay share
                of steps, so the checkpoints taken before the decay are usable for evaluation
  segments      --stop-at-step N saves a bf16 eval checkpoint (<out>_step<N>/) plus the full
                resumable state (<out>_state/: fp32 weights, 8-bit Adam state, scheduler, log)
                and exits; --resume continues bit-exactly from that state
--selftest checks all of this (and re-runs nothing from recover_kd.py's own self-test, which
must still pass on its own).

Usage: python recover_kd_big.py STUDENT OUT --tag X --data ../data/kd_mix --selftest
       python recover_kd_big.py STUDENT OUT --tag X --data ../data/kd_mix --stop-at-step 760
       python recover_kd_big.py STUDENT OUT --tag X --data ../data/kd_mix --resume --stop-at-step 1520
"""
import argparse
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import pruning as P
import recover_kd as K
from common import DATA, RESULTS, TEACHER
from make_self_calibration import load_self_calib

DEV = "cuda"


# ------------------------------------------------------------------ encoding
def _shift(ids, labels):
    """labels (unshifted, -100 = no loss) -> tgt[t] = labels[t+1] (what position t must predict)."""
    tgt = torch.full_like(ids, -100)
    tgt[:-1] = labels[1:]
    return tgt


def encode_messages(tok, msgs, max_len):
    """Multi-turn chat -> (ids, tgt) or None. Loss on the content + <|im_end|> of every assistant
    turn; system/user turns and the chat markup are context. Each segment is tokenized on its
    own, exactly like pruning._encode does for one turn (so a 1-turn chat gives identical ids)."""
    eos = tok.eos_token
    if not msgs or not all(isinstance(m.get("content"), str) and m.get("role") in ("system", "user", "assistant")
                           for m in msgs):
        return None
    ids, labels, prev = [], [], ""
    n_asst = 0
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        if not str(m.get("content", "")).strip():
            return None
        prefix = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs[:i + 1], tokenize=False)
        if not prefix.startswith(prev) or not full.startswith(prefix):
            return None                       # template not incremental: skip, never guess
        ctx, ans = prefix[len(prev):], full[len(prefix):]
        end = ans.rfind(eos)
        if end < 0:
            return None
        c = tok(ctx, add_special_tokens=False).input_ids
        a = tok(ans[:end + len(eos)], add_special_tokens=False).input_ids
        ids += c + a
        labels += [-100] * len(c) + a
        tail = ans[end + len(eos):]           # the "\n" after <|im_end|>: context for the next turn
        if tail:
            t = tok(tail, add_special_tokens=False).input_ids
            ids += t
            labels += [-100] * len(t)
        prev = full
        n_asst += 1
    if n_asst == 0:
        return None
    # drop the context tokens after the last answer (pruning._encode ends at <|im_end|> too)
    while labels and labels[-1] == -100:
        ids.pop()
        labels.pop()
    if len(ids) > max_len:
        return None
    ids, labels = torch.tensor(ids), torch.tensor(labels)
    return ids, _shift(ids, labels)


def encode_text(tok, text, max_len):
    """Raw text (no chat template) -> (ids, tgt): every token is predicted."""
    ids = tok(text, add_special_tokens=False).input_ids[:max_len]
    if len(ids) < 2:
        return None
    ids = torch.tensor(ids)
    return ids, _shift(ids, ids)


def encode_any(tok, r, max_len):
    if "messages" in r:
        return encode_messages(tok, r["messages"], max_len)
    if "text" in r:
        return encode_text(tok, r["text"], max_len)
    ids, tgt = K.encode(tok, r, max_len)      # {"prompt","response"}: the tested v1 path
    return (ids, tgt) if len(ids) <= max_len else None


# ------------------------------------------------------------------ data on disk
class Corpus:
    """Token ids of all examples, flat on disk: <base>.ids.npy, <base>.tgt.npy (int32),
    <base>.off.npy (int64 start offsets, len n+1), <base>.src.json (source per example)."""

    def __init__(self, base):
        self.ids = np.load(f"{base}.ids.npy", mmap_mode="r")
        self.tgt = np.load(f"{base}.tgt.npy", mmap_mode="r")
        self.off = np.load(f"{base}.off.npy")
        self.src = json.loads(Path(f"{base}.src.json").read_text())
        assert len(self.off) == len(self.src) + 1 and self.off[-1] == len(self.ids) == len(self.tgt)

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        a, b = self.off[i], self.off[i + 1]
        return (torch.from_numpy(np.array(self.ids[a:b], dtype=np.int64)),
                torch.from_numpy(np.array(self.tgt[a:b], dtype=np.int64)))

    def length(self, i):
        return int(self.off[i + 1] - self.off[i])


def pack_lengths(lengths, row_len, rng, window=16):
    """recover_kd.pack, but on a list of lengths (no tensors needed)."""
    fake = [(range(n),) for n in lengths]
    return K.pack(fake, row_len, rng, window)


def row_tensors_fixed(corpus, idx, row_len, pad_id):
    """One packed row padded to exactly row_len tokens. The padding is an extra block with its own
    positions (0..p-1) and no loss, so transformers masks it off from the real examples."""
    parts = [corpus[i] for i in idx]
    ids = torch.cat([p[0] for p in parts])
    tgt = torch.cat([p[1] for p in parts])
    pos = torch.cat([torch.arange(len(p[0])) for p in parts])
    pad = row_len - len(ids)
    assert pad >= 0
    if pad:
        ids = torch.cat([ids, torch.full((pad,), pad_id)])
        tgt = torch.cat([tgt, torch.full((pad,), -100)])
        pos = torch.cat([pos, torch.arange(pad)])
    return ids[None].to(DEV), tgt.to(DEV), pos[None].to(DEV)


# ------------------------------------------------------------------ schedule / state
def wsd(step, total, warmup, decay_share):
    """lr multiplier: linear warmup -> 1.0 -> linear decay to 0 over the last decay_share of steps."""
    d0 = int(total * (1 - decay_share))
    if step < warmup:
        return (step + 1) / warmup
    if step < d0:
        return 1.0
    return max(0.0, (total - step) / max(1, total - d0))


def save_state(path, student, opt, sched, extra):
    path = Path(path)
    tmp = path.with_name(path.name + "_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()}, tmp / "student_fp32.pt")
    torch.save(opt.state_dict(), tmp / "optimizer.pt")
    torch.save(sched.state_dict(), tmp / "scheduler.pt")
    (tmp / "extra.json").write_text(json.dumps(extra))
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)                          # atomic swap: a crash mid-save never corrupts state


def load_state(path, student, opt, sched):
    path = Path(path)
    student.load_state_dict(torch.load(path / "student_fp32.pt", map_location=DEV))
    opt.load_state_dict(torch.load(path / "optimizer.pt", map_location=DEV, weights_only=False))
    sched.load_state_dict(torch.load(path / "scheduler.pt", weights_only=False))
    return json.loads((path / "extra.json").read_text())


def set_attn(models, impl):
    for m in models:
        m.set_attn_implementation(impl)


# ------------------------------------------------------------------ self-test
def selftest(student, teacher, W_t, tok, corpus, rows, args):
    ok = True

    def check(name, val, limit, cmp="<"):
        nonlocal ok
        good = val < limit if cmp == "<" else val > limit
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}: {val:.3e} (must be {cmp} {limit:.0e})", flush=True)

    # A. encoders
    old = [json.loads(l) for l in open(DATA / "distill_kd.jsonl", encoding="utf-8")][:300]
    same = 0
    for r in old:
        a = K.encode(tok, r, args.max_len)
        b = encode_messages(tok, [{"role": "user", "content": r["prompt"]},
                                  {"role": "assistant", "content": r["response"]}], args.max_len)
        same += b is not None and torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    print(f"  [{'PASS' if same == len(old) else 'FAIL'}] A1 1-turn chat encoder == v1 encoder: {same}/{len(old)} identical")
    ok &= same == len(old)
    conv = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Say hi."},
            {"role": "assistant", "content": "Hi."}, {"role": "user", "content": "Now say bye."},
            {"role": "assistant", "content": "Bye!"}]
    ids, tgt = encode_messages(tok, conv, args.max_len)
    labeled = tok.decode(tgt[tgt != -100])
    want = "Hi.<|im_end|>Bye!<|im_end|>"
    good = labeled == want
    print(f"  [{'PASS' if good else 'FAIL'}] A2 2-turn chat: tokens with loss decode to {labeled!r} (want {want!r})")
    ok &= good
    full = tok.apply_chat_template(conv, tokenize=False).rstrip("\n")
    good = tok.decode(ids) == full
    print(f"  [{'PASS' if good else 'FAIL'}] A3 2-turn chat: ids decode to the exact chat-template text")
    ok &= good
    ids, tgt = encode_text(tok, "The quick brown fox jumps over the lazy dog.", args.max_len)
    good = torch.equal(tgt[:-1], ids[1:]) and tgt[-1] == -100
    print(f"  [{'PASS' if good else 'FAIL'}] A4 raw text: every next token is a target")
    ok &= good

    # B. multi-turn CE == HF loss (fp32, sdpa)
    set_attn([student, teacher], "sdpa")
    student.eval()
    ids, tgt = encode_messages(tok, conv, args.max_len)
    labels = torch.full_like(ids, -100)
    labels[1:] = tgt[:-1]
    with torch.no_grad():
        hf = student(input_ids=ids[None].to(DEV), labels=labels[None].to(DEV), use_cache=False).loss.item()
        h = K.hidden(student, ids[None].to(DEV), torch.arange(len(ids), device=DEV)[None])
        m = tgt.to(DEV) != -100
        # CE-only check (alpha=0): the "teacher" slot gets the student's own hidden states, so it
        # also needs the student's own head (the real teacher's hidden size may differ)
        W_s32 = student.lm_head.weight.float()
        _, _, ce = K.chunk_loss(h[m], h[m], tgt.to(DEV)[m], student.lm_head.weight, W_s32, 1.0, 0.0)
    check("B  multi-turn: our CE vs HF loss (relative diff)", abs(ce.item() / int(m.sum()) - hf) / hf, 1e-4)

    # C. flex_attention on a padded fixed-length row == sdpa on each example alone (fp32)
    #    C1 on a real full training row (no grad), C2 on a short row padded to 1024 (used by D)
    short = [i for i in range(len(corpus)) if corpus.length(i) <= 300][:3]
    for name, row, rl in (("C1", rows[0], args.row_len), ("C2", short, 1024)):
        x_ids, _, x_pos = row_tensors_fixed(corpus, row, rl, tok.pad_token_id)
        n_real = sum(corpus.length(i) for i in row)
        set_attn([student, teacher], "sdpa")
        with torch.no_grad():
            sep = torch.cat([K.hidden(student, corpus[i][0][None].to(DEV),
                                      torch.arange(corpus.length(i), device=DEV)[None]) for i in row])
            set_attn([student, teacher], args.attn)
            fx = K.hidden(student, x_ids, x_pos)[:n_real]
        check(f"{name} {args.attn} padded row ({len(row)} examples + {rl - n_real} pad) vs sdpa alone, fp32",
              (fx - sep).abs().max().item() / sep.abs().max().item(), 1e-4)
    r_ids, r_tgt, r_pos = row_tensors_fixed(corpus, short, 1024, tok.pad_token_id)

    # D. gradients: flex vs sdpa on the same (short, padded) row, fp32
    probe = [student.model.layers[-1].mlp.down_proj.weight, student.model.layers[0].self_attn.q_proj.weight]
    student.train()
    grads = {}
    set_attn([teacher], "sdpa")     # teacher (bf16) fixed, so only the student's attention differs
    for impl in (args.attn, "sdpa"):
        set_attn([student], impl)
        student.zero_grad(set_to_none=True)
        tot, _, _, n = K.row_loss(student, teacher, W_t, r_ids, r_tgt, r_pos, args.T, args.alpha, args.chunk, amp=False)
        (tot / n).backward()
        grads[impl] = ([p.grad.detach().clone() for p in probe], tot.item() / n)
    student.zero_grad(set_to_none=True)
    (ga, la), (gb, lb) = grads[args.attn], grads["sdpa"]
    check(f"D1 {args.attn} vs sdpa loss, fp32 (relative diff)", abs(la - lb) / abs(lb), 1e-5)
    for j, name in enumerate(["last layer down_proj", "first layer q_proj"]):
        check(f"D2 {args.attn} vs sdpa grad, {name}, fp32 (relative norm diff)",
              ((ga[j] - gb[j]).norm() / gb[j].norm()).item(), 1e-3)

    # E. save -> load state restores weights, optimizer and scheduler exactly
    import bitsandbytes as bnb
    set_attn([student, teacher], args.attn)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = bnb.optim.AdamW8bit(params, lr=1e-6, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: wsd(s, 100, 5, 0.2))
    e_ids, e_tgt, e_pos = row_tensors_fixed(corpus, rows[0], args.row_len, tok.pad_token_id)  # a real training step
    tot, _, _, n = K.row_loss(student, teacher, W_t, e_ids, e_tgt, e_pos, args.T, args.alpha, args.chunk)
    (tot / n).backward()
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    tmp = Path(args.out_dir + "_selftest_state")
    save_state(tmp, student, opt, sched, {"step": 1})
    w_before = {k: v.detach().clone() for k, v in student.state_dict().items()}
    o_before = opt.state_dict()
    with torch.no_grad():
        for p in params:
            p.add_(1.0)                       # scramble, then restore from disk
    opt2 = bnb.optim.AdamW8bit(params, lr=1e-6, betas=(0.9, 0.95), weight_decay=0.0)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: wsd(s, 100, 5, 0.2))
    extra = load_state(tmp, student, opt2, sched2)
    w_same = all(torch.equal(v, w_before[k]) for k, v in student.state_dict().items())
    o2 = opt2.state_dict()

    def eq(a, b):
        """Exact equality for nested optimizer state (tensors, numbers, lists/tuples, dicts)."""
        if torch.is_tensor(a) or torch.is_tensor(b):
            if not (torch.is_tensor(a) and torch.is_tensor(b)):
                return False
            return a.shape == b.shape and a.dtype == b.dtype and bool((a.cpu() == b.cpu()).all())
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
        return type(a) == type(b) and a == b

    diffs = [(pk, k) for pk in o_before["state"] for k in o_before["state"][pk]
             if k not in o2["state"].get(pk, {}) or not eq(o_before["state"][pk][k], o2["state"][pk][k])]
    o_same = not diffs and o_before["state"].keys() == o2["state"].keys()
    if diffs:
        print(f"       optimizer state differs at {diffs[:5]}")
    s_same = sched2.last_epoch == sched.last_epoch and extra["step"] == 1
    good = w_same and o_same and s_same
    print(f"  [{'PASS' if good else 'FAIL'}] E  resume: weights {w_same}, optimizer {o_same}, scheduler {s_same}")
    ok &= good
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
    ap.add_argument("--data", default=str(DATA / "kd_mix"), help="corpus base path from build_kd_mix.py")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--row-len", type=int, default=4096)
    ap.add_argument("--rows-per-step", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--decay", type=float, default=0.2, help="share of steps for the final linear decay")
    ap.add_argument("--attn", default="flex_attention", choices=["flex_attention", "sdpa"])
    ap.add_argument("--stop-at-step", type=int, default=0, help="save state + eval checkpoint at this step and exit")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--token-budget", type=int, default=0,
                    help="train on a random subset of whole examples totalling about this many tokens (0 = all)")
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch._dynamo.config.recompile_limit = 64      # fixed-shape rows need 1 compile; eval/selftest a few

    tok = AutoTokenizer.from_pretrained(args.student_dir)
    student = AutoModelForCausalLM.from_pretrained(args.student_dir, dtype=torch.float32,
                                                   attn_implementation="sdpa").to(DEV)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16,
                                                   attn_implementation="sdpa").to(DEV).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student.config.use_cache = False
    student.model.embed_tokens.weight.requires_grad_(False)
    assert student.lm_head.weight is student.model.embed_tokens.weight
    # same vocabulary is all the loss needs; the hidden sizes may differ (e.g. a 1.5B student)
    assert student.lm_head.weight.shape[0] == teacher.lm_head.weight.shape[0]
    W_t = teacher.lm_head.weight.float()
    train_params = [p for p in student.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in train_params)

    corpus = Corpus(args.data)
    sel = list(range(len(corpus)))
    if args.token_budget:
        # uniform random subset of whole examples (seed 1), so every source keeps its share
        order = sel[:]
        random.Random(1).shuffle(order)
        sel, acc = [], 0
        for i in order:
            if acc >= args.token_budget:
                break
            sel.append(i)
            acc += corpus.length(i)
        sel.sort()
    lengths = [corpus.length(i) for i in sel]
    assert max(lengths) <= args.max_len <= args.row_len
    rows = [[sel[j] for j in r] for r in pack_lengths(lengths, args.row_len, random.Random(0))]
    rows_hash = hashlib.sha1(json.dumps(rows[:50]).encode()).hexdigest()
    total = math.ceil(len(rows) / args.rows_per_step)
    n_tok = sum(lengths)
    has_loss = np.concatenate([[0], np.cumsum(np.asarray(corpus.tgt) != -100)])
    n_ans = int(sum(has_loss[corpus.off[i + 1]] - has_loss[corpus.off[i]] for i in sel))
    if args.token_budget:
        from collections import Counter
        print(f"token budget {args.token_budget:,}: {len(sel)} of {len(corpus)} examples, by source "
              f"{dict(Counter(corpus.src[i] for i in sel))}", flush=True)
    print(f"student trainable {n_train / 1e9:.3f}B | corpus {len(sel)} examples, {n_tok / 1e6:.1f}M tokens "
          f"({n_ans / 1e6:.1f}M with loss), {len(rows)} rows of {args.row_len} "
          f"(fill {n_tok / (len(rows) * args.row_len):.1%}), {total} steps", flush=True)

    held_rows = load_self_calib("heldout")
    held = [(*K.encode(tok, r, args.max_len), r) for r in held_rows]

    if args.selftest:
        raise SystemExit(0 if selftest(student, teacher, W_t, tok, corpus, rows, args) else 1)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(train_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: wsd(s, total, args.warmup, args.decay))
    state_dir = args.out_dir + "_state"
    res_path = RESULTS / f"kdbig_{args.tag}.json"

    def evaluate():
        set_attn([student, teacher], "sdpa")
        r = K.heldout(student, teacher, W_t, held, args.chunk)
        student.eval()
        r["self_ppl_32"] = round(P.perplexity(student, tok, held_rows[:32]), 4)
        student.train()
        set_attn([student, teacher], args.attn)
        return r

    if not args.resume:  # a fresh run never overwrites an earlier model or training state
        assert not Path(args.out_dir).exists(), f"{args.out_dir} exists; refusing to overwrite"
        assert not Path(state_dir).exists(), f"{state_dir} exists; use --resume"
    if args.resume:
        extra = load_state(state_dir, student, opt, sched)
        assert extra["rows_hash"] == rows_hash and extra["total"] == total, "data/packing changed since the save"
        start, log, tok_seen, res = extra["step"], extra["log"], extra["tok_seen"], extra["res"]
        print(f"resumed at step {start}/{total}", flush=True)
    else:
        start, log, tok_seen = 0, [], 0
        res = {"tag": args.tag, "student": args.student_dir, "teacher": args.teacher, "data": args.data,
               "examples": len(corpus), "tokens": n_tok, "loss_tokens": n_ans, "steps": total,
               "T": args.T, "alpha": args.alpha, "lr": args.lr, "warmup": args.warmup, "decay": args.decay,
               "row_len": args.row_len, "rows_per_step": args.rows_per_step, "attn": args.attn,
               "trainable_params": n_train, "token_budget": args.token_budget, "examples_used": len(sel),
               "evals": {}}
        res["evals"]["0"] = evaluate()
        print(f"step 0 held-out {res['evals']['0']}", flush=True)
    set_attn([student, teacher], args.attn)
    stop = min(args.stop_at_step or total, total)

    student.train()
    t_seg = time.time()
    seg_tok = 0
    for step in range(start, stop):
        group = [row_tensors_fixed(corpus, r, args.row_len, tok.pad_token_id)
                 for r in rows[step * args.rows_per_step:(step + 1) * args.rows_per_step]]
        n_step = sum(int((g[1] != -100).sum()) for g in group)
        kl_s = ce_s = 0.0
        for ids, tgt, pos in group:
            tot, kl, ce, _ = K.row_loss(student, teacher, W_t, ids, tgt, pos, args.T, args.alpha, args.chunk)
            (tot / n_step).backward()
            kl_s, ce_s = kl_s + kl, ce_s + ce
        seg_tok += len(group) * args.row_len
        gnorm = torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        kl_t, ce_t = float(kl_s) / n_step, float(ce_s) / n_step
        if not (math.isfinite(kl_t) and math.isfinite(ce_t) and math.isfinite(float(gnorm))):
            raise SystemExit(f"non-finite at step {step + 1}: kl {kl_t} ce {ce_t} gnorm {float(gnorm)}")
        log.append({"step": step + 1, "kl": round(kl_t, 5), "ce": round(ce_t, 5),
                    "gnorm": round(float(gnorm), 3), "lr": sched.get_last_lr()[0]})
        if (step + 1) % 10 == 0 or step < start + 3:
            el = time.time() - t_seg
            print(f"step {step + 1}/{total} kl {kl_t:.4f} ce {ce_t:.4f} gnorm {float(gnorm):.2f} "
                  f"lr {sched.get_last_lr()[0]:.2e} | {seg_tok / el:,.0f} tok/s, "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB peak, "
                  f"eta {(stop - step - 1) * el / (step + 1 - start) / 60:.0f} min to step {stop}", flush=True)
    tok_seen += seg_tok

    res["evals"][str(stop)] = evaluate()
    print(f"step {stop} held-out {res['evals'][str(stop)]}", flush=True)
    res.update(train_tokens=tok_seen, peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1),
               loss_curve=log)
    out = args.out_dir if stop == total else f"{args.out_dir}_step{stop}"
    K.save_ckpt(student, tok, out)
    res_path.write_text(json.dumps(res, indent=2))
    if stop < total:
        save_state(state_dir, student, opt, sched, {"step": stop, "log": log, "tok_seen": tok_seen,
                                                    "res": res, "rows_hash": rows_hash, "total": total})
        print(f"paused at step {stop}/{total}: eval checkpoint {out}, state {state_dir}", flush=True)
    else:
        print(f"finished: {out}", flush=True)
    print(f"segment took {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
