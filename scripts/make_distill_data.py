"""Self-distillation data for LoRA recovery: the ORIGINAL model's answers -> data/distill.jsonl

Sources (all disjoint from the 50-question eval set, which uses GSM8K test, BBH and ARC-Challenge test):
  gsm8k_train      GSM8K train questions                    keep only correct final numbers
  arc_train        ARC-Challenge + ARC-Easy train           keep only correct letters
  logic_synth      code-generated puzzles with fresh random values (boolean expressions, liar
                   chains, nested arithmetic); known answers, keep only correct. --no-logic to skip
  alpaca           yahma/alpaca-cleaned instructions        keep all finished answers (general chat)
Prompts in data/self_calib.jsonl's heldout split are excluded, so self-ppl stays a clean check.
Resumable: prompts already in the output file are skipped.

Usage: python make_distill_data.py [--gsm8k 3000] [--arc 1000] [--logic 500] [--alpaca 500] [--batch-size 32]
"""
import argparse
import json
import random

import torch
from datasets import load_dataset

from build_eval_set import FINAL, LOGIC_FORMAT, final_hint
from common import DATA, TEACHER, load
from run_eval import generate_batch, score

NAMES = ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi", "Ivan", "Judy", "Ken", "Lena"]


def logic_items(n, rng):
    out = []
    for i in range(n):
        kind = i % 3
        if kind == 0:   # boolean expression
            def expr(d):
                if d == 0:
                    return rng.choice(["True", "False"])
                op = rng.choice(["and", "or", "not"])
                return f"not {expr(d - 1)}" if op == "not" else f"( {expr(d - 1)} {op} {expr(d - 1)} )"
            e = expr(rng.randint(2, 3))
            ans = str(eval(e))
            p = f"Evaluate the result of a random Boolean expression.\n\n{e} is" + final_hint(LOGIC_FORMAT["boolean_expressions"])
            out.append(dict(source="logic_synth", prompt=p, scorer="word", answer=ans, max_new_tokens=512))
        elif kind == 1:  # chain of liars
            people = rng.sample(NAMES, 5)
            truth = rng.choice([True, False])
            s = [f"{people[0]} {'tells the truth' if truth else 'lies'}."]
            for a, b in zip(people, people[1:]):
                says = rng.choice([True, False])
                s.append(f"{b} says {a} {'tells the truth' if says else 'lies'}.")
                truth = truth if says else not truth
            p = f"Question: {' '.join(s)} Does {people[-1]} tell the truth?" + final_hint(LOGIC_FORMAT["web_of_lies"])
            out.append(dict(source="logic_synth", prompt=p, scorer="word", answer="Yes" if truth else "No",
                            max_new_tokens=512))
        else:            # nested arithmetic
            def term():
                xs = [rng.randint(-9, 9) for _ in range(4)]
                ops = [rng.choice(["+", "-", "*"]) for _ in range(3)]
                return "(" + " ".join(f"{x} {o}" for x, o in zip(xs, ops)) + f" {rng.randint(-9, 9)})"
            e = f"({term()} {rng.choice(['+', '-', '*'])} {term()})"
            out.append(dict(source="logic_synth", prompt=e + " =" + FINAL, scorer="numeric",
                            answer=str(eval(e)), max_new_tokens=384))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(TEACHER))
    ap.add_argument("--gsm8k", type=int, default=3000)
    ap.add_argument("--arc", type=int, default=1000)
    ap.add_argument("--logic", type=int, default=500)
    ap.add_argument("--no-logic", action="store_true")
    ap.add_argument("--alpaca", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default=str(DATA / "distill.jsonl"))
    ap.add_argument("--shard", default="0/1", help="k/n: generate only every n-th prompt starting at k (multi-GPU)")
    args = ap.parse_args()
    rng = random.Random(11)

    held = set()
    if (DATA / "self_calib.jsonl").exists():
        held = {json.loads(l)["prompt"] for l in open(DATA / "self_calib.jsonl", encoding="utf-8")
                if json.loads(l)["split"] == "heldout"}

    items = []
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    for i in rng.sample(range(len(gsm)), min(args.gsm8k, len(gsm))):
        ex = gsm[i]
        items.append(dict(source="gsm8k_train", prompt=ex["question"] + FINAL, scorer="numeric",
                          answer=ex["answer"].split("####")[-1].strip().replace(",", ""), max_new_tokens=384))
    arc = [ex for cfg in ("ARC-Challenge", "ARC-Easy") for ex in load_dataset("allenai/ai2_arc", cfg, split="train")]
    for i in rng.sample(range(len(arc)), min(args.arc, len(arc))):
        ex = arc[i]
        opts = "\n".join(f"({l}) {t}" for l, t in zip(ex["choices"]["label"], ex["choices"]["text"]))
        items.append(dict(source="arc_train", prompt=f"{ex['question']}\nOptions:\n{opts}" + final_hint("(A), (B), (C) or (D)"),
                          scorer="choice", answer=ex["answerKey"], max_new_tokens=512))
    if not args.no_logic:
        items += logic_items(args.logic, rng)
    alp = [ex for ex in load_dataset("yahma/alpaca-cleaned", split="train") if not ex["input"].strip()]
    for i in rng.sample(range(len(alp)), min(args.alpaca, len(alp))):
        items.append(dict(source="alpaca", prompt=alp[i]["instruction"], scorer=None, answer=None, max_new_tokens=256))
    items = [it for it in items if it["prompt"] not in held]

    out_path = __import__("pathlib").Path(args.out)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["prompt"] for l in open(out_path, encoding="utf-8")}
    k, n = map(int, args.shard.split("/"))
    todo = [it for it in items if it["prompt"] not in done][k::n]
    print(f"{len(items)} prompts, {len(done)} already done, {len(todo)} to generate", flush=True)

    model, tok = load(args.model)
    kept = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for lim in sorted({it["max_new_tokens"] for it in todo}):
            grp = sorted([it for it in todo if it["max_new_tokens"] == lim], key=lambda it: len(it["prompt"]))
            for b in range(0, len(grp), args.batch_size):
                batch = grp[b:b + args.batch_size]
                for it, g in zip(batch, generate_batch(model, tok, [it["prompt"] for it in batch], lim)):
                    ok = g["n_out"] < lim if it["scorer"] is None else score(it, g["output"])
                    if ok:
                        f.write(json.dumps({"source": it["source"], "prompt": it["prompt"],
                                            "response": g["output"].strip()}, ensure_ascii=False) + "\n")
                        kept += 1
                f.flush()
                print(f"limit {lim}: {min(b + args.batch_size, len(grp))}/{len(grp)}, kept {kept} new", flush=True)
    rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
    by = {}
    for r in rows:
        by[r["source"]] = by.get(r["source"], 0) + 1
    print(f"saved {len(rows)} examples: {by}")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
