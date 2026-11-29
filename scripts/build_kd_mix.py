"""Build the large distillation corpus -> data/kd_mix.{ids,tgt,off}.npy + .src.json + .stats.json

Budgets are in tokens (prompt + answer, as the student sees them), at --scale 1.0 = ~200M:

  group          source                                                      budget  why
  tulu_general   Tulu-3 SFT: wildchat, flan_v2, no_robots, oasst1, sciriff,  40M    varied chat / knowledge
                 table_gpt
  tulu_safety    Tulu-3 SFT: coconot, wildjailbreak, wildguardmix              4M    keep refusals sane, small
  tulu_math      Tulu-3 SFT: personahub math (+grade, algebra), numinamath   25M    math reasoning
                 TIR, OpenMath-2 GSM8K (built from GSM8K *train*)
  tulu_if        Tulu-3 SFT: personahub IF (~30k constraint tasks)          15M    instruction following
  tulu_code      Tulu-3 SFT: evol_codealpaca, personahub code                 8M    a little code
  smol_general   SmolTalk: magpie-ultra, openhermes, rewrite, summarize,     55M    varied chat, made for small
                 explore-instruct, systemchats, everyday-conversations              models
  smol_if        SmolTalk: smol-constraints                                  15M    instruction following
  smol_math      SmolTalk: numina-cot-100k                                   10M    math
  metamath       MetaMathQA (GSM8K/MATH *train* rephrasings)                 15M    math
  fineweb_edu    FineWeb-Edu sample-10BT, raw text (no chat template)        10M    knowledge
  own_teacher    data/distill_kd.jsonl (answers written by the 3B itself)    all    on-policy text

Dropped on purpose: Tulu aya (non-English) and hard_coded ("I am Tulu"), SmolTalk apigen
(function calls), longalign (too long), self-oss-instruct (code), metamathqa-50k (dup of MetaMathQA).

Every example must pass, in this order: plain-text roles/contents, >= 90% ASCII characters,
encode_any() (same encoder as training) within --max-len tokens, not a duplicate first user turn,
and the leak check: no 13-word sequence (lower-case, alphanumeric words) in common with any
question of GSM8K test, ARC-Challenge test, the 5 BBH subsets we evaluate, IFEval (all 541) or the
self-calibration held-out prompts; for those with < 13 words (>= 6), the whole question may not
appear. Drop counts per reason are written to the stats file.

Usage: python build_kd_mix.py [--scale 1.0] [--out ../data/kd_mix] [--workers 10]
"""
import argparse
import json
import random
import re
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from common import DATA, TEACHER

TULU = "allenai/tulu-3-sft-mixture"
SMOL = "HuggingFaceTB/smoltalk"
GROUPS = [  # name, dataset key, source-name filter (substrings), budget in M tokens at scale 1
    ("tulu_general", "tulu", ["wildchat_100k", "flan_v2_converted", "no_robots_converted", "oasst1_converted",
                              "sciriff_10k", "table_gpt_5k"], 40),
    ("tulu_safety", "tulu", ["coconot_converted", "wildjailbreak", "wildguardmix"], 4),
    ("tulu_math", "tulu", ["personahub_math_v5", "personas-math-grade", "math_interm_algebra",
                           "numinamath_tir", "open_math_2_gsm8k"], 25),
    ("tulu_if", "tulu", ["personahub_ifdata"], 15),
    ("tulu_code", "tulu", ["evol_codealpaca", "personahub_code"], 8),
    ("smol_general", "smol", ["smol-magpie-ultra", "openhermes-100k", "smol-rewrite", "smol-summarize",
                              "explore-instruct-rewriting", "systemchats-30k", "everyday-conversations"], 55),
    ("smol_if", "smol", ["smol-constraints"], 15),
    ("smol_math", "smol", ["numina-cot-100k"], 10),
    ("metamath", "metamath", None, 15),
    ("fineweb_edu", "fineweb", None, 10),
    ("own_teacher", "own", None, None),        # None = take everything that passes
]
NGRAM, SHORT_MIN = 13, 6
WORD = re.compile(r"[a-z0-9]+")

# worker globals (set before the pool forks)
G = {}


def words(s):
    return WORD.findall(s.lower())


def build_leak_index():
    qs = []
    qs += [ex["question"] for ex in load_dataset("openai/gsm8k", "main", split="test")]
    qs += [ex["question"] for ex in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")]
    for sub in ("logical_deduction_three_objects", "boolean_expressions", "web_of_lies",
                "multistep_arithmetic_two", "tracking_shuffled_objects_three_objects"):
        qs += [ex["input"] for ex in load_dataset("lukaemon/bbh", sub, split="test")]
    qs += [ex["prompt"] for ex in load_dataset("google/IFEval", split="train")]
    qs += [json.loads(l)["prompt"] for l in open(DATA / "self_calib.jsonl", encoding="utf-8")
           if json.loads(l)["split"] == "heldout"]
    grams, short, skipped = set(), [], 0
    for q in qs:
        w = words(q)
        if len(w) >= NGRAM:
            grams.update(" ".join(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1))
        elif len(w) >= SHORT_MIN:
            short.append(" " + " ".join(w) + " ")
        else:
            skipped += 1
    # the held-out prompts end with our own answer-format hints, which every one of our own
    # training prompts also ends with: n-grams lying entirely inside those templates are not leaks
    from build_eval_set import FINAL, LOGIC_FORMAT, final_hint
    templates = [FINAL, final_hint("(A), (B), (C) or (D)")] + [final_hint(v) for v in LOGIC_FORMAT.values()]
    tmpl = set()
    for t in templates:
        w = words(t)
        tmpl.update(" ".join(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1))
    n_before = len(grams)
    grams -= tmpl
    print(f"leak index: {len(qs)} eval questions -> {len(grams)} {NGRAM}-grams ({n_before - len(grams)} "
          f"template-only grams removed), {len(short)} short questions, {skipped} too short to check "
          f"(< {SHORT_MIN} words)", flush=True)
    return grams, short


def leaks(text):
    w = words(text)
    for i in range(len(w) - NGRAM + 1):
        if " ".join(w[i:i + NGRAM]) in G["grams"]:
            return True
    if G["short"]:
        joined = " " + " ".join(w) + " "
        return any(s in joined for s in G["short"])
    return False


def ascii_share(s):
    return sum(c < "\x80" for c in s) / max(1, len(s))


def to_row(key, ex):
    if key in ("tulu", "smol"):
        return {"messages": [{"role": m["role"], "content": m["content"]} for m in ex["messages"]]}
    if key == "metamath":
        return {"messages": [{"role": "user", "content": ex["query"]},
                             {"role": "assistant", "content": ex["response"]}]}
    if key == "fineweb":
        return {"text": ex["text"]}
    return {"prompt": ex["prompt"], "response": ex["response"]}


def row_text(r):
    if "messages" in r:
        return "\n".join(m["content"] for m in r["messages"] if isinstance(m.get("content"), str))
    if "text" in r:
        return r["text"]
    return r["prompt"] + "\n" + r["response"]


def first_user(r):
    if "messages" in r:
        return next((m["content"] for m in r["messages"] if m.get("role") == "user"), "")
    return r.get("prompt") or r.get("text", "")[:2000]


def work(item):
    """-> list of (status, payload). status 'ok' payload = (ids, tgt, first_user_hash)."""
    from recover_kd_big import encode_any, encode_text
    import numpy as np
    key, ex = item
    tok, max_len = G["tok"], G["max_len"]
    try:
        r = to_row(key, ex)
    except Exception:
        return [("malformed", None)]
    text = row_text(r)
    if ascii_share(text) < 0.9:
        return [("non_ascii", None)]
    if leaks(text):
        return [("leak", None)]
    if key == "fineweb":                       # split long documents into max_len-token pieces
        ids = tok(text, add_special_tokens=False).input_ids
        if len(ids) < 128:
            return [("too_short", None)]
        out = []
        for a in range(0, len(ids), max_len):
            piece = ids[a:a + max_len]
            if len(piece) >= 128:
                import torch
                t = torch.tensor(piece)
                tgt = torch.full_like(t, -100)
                tgt[:-1] = t[1:]
                out.append(("ok", (np.asarray(piece, np.int32), tgt.numpy().astype(np.int32), None)))
        return out or [("too_short", None)]
    enc = encode_any(tok, r, max_len)
    if enc is None:
        return [("too_long_or_bad", None)]
    ids, tgt = enc
    if int((tgt != -100).sum()) == 0:
        return [("no_loss_tokens", None)]
    import hashlib
    uh = hashlib.sha1(first_user(r).strip().encode("utf-8", "ignore")).hexdigest()
    return [("ok", (ids.numpy().astype(np.int32), tgt.numpy().astype(np.int32), uh))]


def candidates(key, filt, rng):
    """Yields raw examples of one group in random order."""
    if key in ("tulu", "smol"):
        ds = G["ds"][key]
        idx = [i for i, s in enumerate(G["src"][key]) if any(f in s for f in filt)]
        rng.shuffle(idx)
        for a in range(0, len(idx), 4096):
            for ex in ds.select(idx[a:a + 4096]):
                yield ex
    elif key == "metamath":
        ds = G["ds"]["metamath"]
        idx = list(range(len(ds)))
        rng.shuffle(idx)
        for a in range(0, len(idx), 4096):
            for ex in ds.select(idx[a:a + 4096]):
                yield ex
    elif key == "fineweb":
        for ex in load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True):
            yield ex
    else:
        for l in open(DATA / "distill_kd.jsonl", encoding="utf-8"):
            yield json.loads(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=str(DATA / "kd_mix"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()
    t0 = time.time()
    G["tok"] = AutoTokenizer.from_pretrained(TEACHER)
    G["max_len"] = args.max_len
    G["grams"], G["short"] = build_leak_index()
    G["ds"] = {"tulu": load_dataset(TULU, split="train"), "smol": load_dataset(SMOL, "all", split="train"),
               "metamath": load_dataset("meta-math/MetaMathQA", split="train")}
    G["src"] = {k: G["ds"][k]["source"] for k in ("tulu", "smol")}

    all_ids, all_tgt, src_of, stats, seen_users = [], [], [], {}, set()
    with Pool(args.workers) as pool:
        for name, key, filt, budget in GROUPS:
            cap = None if budget is None else budget * 1e6 * args.scale
            rng = random.Random(f"{name}-0")
            st = Counter()
            n_tok = 0
            gen = candidates(key, filt, rng)
            done = False
            while not done:
                # bounded batches: Pool.imap would read the whole (possibly streaming) source up front
                batch = [(key, ex) for _, ex in zip(range(2048), gen)]
                if not batch:
                    break
                for res in pool.map(work, batch, chunksize=32):
                    st["candidates"] += 1
                    for status, pay in res:
                        if status != "ok":
                            st[status] += 1
                            continue
                        ids, tgt, uh = pay
                        if uh is not None and uh in seen_users:
                            st["duplicate"] += 1
                            continue
                        if uh is not None:
                            seen_users.add(uh)
                        all_ids.append(ids)
                        all_tgt.append(tgt)
                        src_of.append(name)
                        n_tok += len(ids)
                        st["kept"] += 1
                    if cap is not None and n_tok >= cap:
                        done = True
                        break
            st["tokens"] = n_tok
            st["loss_tokens"] = int(sum(int((t != -100).sum()) for t, s in zip(all_tgt, src_of) if s == name))
            stats[name] = dict(st)
            print(f"{name:<13} {n_tok / 1e6:6.1f}M tokens, {dict(st)}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        pool.terminate()

    off = np.zeros(len(all_ids) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(x) for x in all_ids])
    np.save(f"{args.out}.ids.npy", np.concatenate(all_ids))
    np.save(f"{args.out}.tgt.npy", np.concatenate(all_tgt))
    np.save(f"{args.out}.off.npy", off)
    Path(f"{args.out}.src.json").write_text(json.dumps(src_of))
    total = {"examples": len(src_of), "tokens": int(off[-1]),
             "loss_tokens": int(sum(s["loss_tokens"] for s in stats.values())), "scale": args.scale,
             "max_len": args.max_len, "groups": stats, "minutes": round((time.time() - t0) / 60, 1)}
    Path(f"{args.out}.stats.json").write_text(json.dumps(total, indent=2))
    print(json.dumps({k: v for k, v in total.items() if k != "groups"}, indent=2))


if __name__ == "__main__":
    main()
