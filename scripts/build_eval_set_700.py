"""Build the 700-question eval set -> data/eval_set_700.jsonl

Same method as build_eval_set.py (public benchmarks, test splits, fixed seed, answers
checked by code), scaled up so differences between models are not lost in noise.

  math        (150)  GSM8K test                                              numeric
  logic       (150)  BBH logical_deduction_3 / boolean_expressions / web_of_lies, 50 each
  multistep   (100)  BBH multistep_arithmetic_two / tracking_shuffled_objects_3, 50 each
  knowledge   (150)  ARC-Challenge test                                      letter
  instruction (150)  IFEval (google/IFEval, 541 prompts, only split "train")  official checks

The 45 benchmark items of the old 50-question set (data/eval_set.jsonl) are kept and the
rest is sampled from what's left, so old results stay comparable on that subset
(field "in_v50"). The 5 hand-written instruction items are dropped in favour of IFEval.

None of these sources were used for training: training used GSM8K/ARC *train* splits,
code-generated puzzles and Alpaca. Never generate training data from IFEval prompts.

Token limit is 4096 for every item, about 9x the original model's longest answer (456
tokens), so no answer should fail because it was cut off. run_eval.py also reruns any
answer that still reaches the limit with 8192, and marks it "runaway" if it hits that too
(a model stuck repeating itself, which is a real failure, not a limit problem).
"""
import json
import random
from collections import Counter

from datasets import load_dataset

from build_eval_set import FINAL, LABEL_FIXES, LOGIC_FORMAT, final_hint
from common import DATA

SEED = 42
OUT = DATA / "eval_set_700.jsonl"

PLAN = [  # (kind, subset, category, scorer, n, max_new_tokens)
    ("gsm8k", None, "math", "numeric", 150, 4096),
    ("bbh", "logical_deduction_three_objects", "logic", "choice", 50, 4096),
    ("bbh", "boolean_expressions", "logic", "word", 50, 4096),
    ("bbh", "web_of_lies", "logic", "word", 50, 4096),
    ("bbh", "multistep_arithmetic_two", "multistep", "numeric", 50, 4096),
    ("bbh", "tracking_shuffled_objects_three_objects", "multistep", "choice", 50, 4096),
    ("arc", None, "knowledge", "choice", 150, 4096),
    ("ifeval", None, "instruction", "ifeval", 150, 4096),
]


def gsm8k_item(ex):
    ans = ex["answer"].split("####")[-1].strip().replace(",", "")
    for prefix, fixed in LABEL_FIXES.items():
        if ex["question"].startswith(prefix):
            ans = fixed
    return dict(source="gsm8k", prompt=ex["question"] + FINAL, answer=ans)


def bbh_item(ex, subset):
    suffix = final_hint(LOGIC_FORMAT[subset]) if subset in LOGIC_FORMAT else FINAL
    return dict(source=f"bbh/{subset}", prompt=ex["input"] + suffix, answer=ex["target"].strip("()"))


def arc_item(ex):
    # a few ARC items label options 1-4 instead of A-D; map them to letters for the choice scorer
    to_letter = lambda l: "ABCDE"[int(l) - 1] if l.isdigit() else l
    labels = [to_letter(l) for l in ex["choices"]["label"]]
    opts = "\n".join(f"({l}) {t}" for l, t in zip(labels, ex["choices"]["text"]))
    return dict(source="arc_challenge",
                prompt=f"{ex['question']}\nOptions:\n{opts}" + final_hint("(A), (B), (C) or (D)"),
                answer=to_letter(ex["answerKey"]))


def ifeval_item(ex):
    kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in ex["kwargs"]]
    return dict(source="ifeval", prompt=ex["prompt"],
                answer=dict(key=ex["key"], instruction_id_list=ex["instruction_id_list"], kwargs=kwargs))


def load(kind, subset):
    if kind == "gsm8k":
        return load_dataset("openai/gsm8k", "main", split="test"), gsm8k_item
    if kind == "bbh":
        return load_dataset("lukaemon/bbh", subset, split="test"), lambda ex: bbh_item(ex, subset)
    if kind == "arc":
        return load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"), arc_item
    if kind == "ifeval":
        return load_dataset("google/IFEval", split="train"), ifeval_item
    raise ValueError(kind)


def main():
    old = [json.loads(l) for l in open(DATA / "eval_set.jsonl", encoding="utf-8")]
    old_prompts = {it["prompt"] for it in old if it["source"] != "handwritten_if"}

    rng = random.Random(SEED)
    items, kept_old = [], 0
    for kind, subset, category, scorer, n, max_new in PLAN:
        ds, make = load(kind, subset)
        built = [make(ex) for ex in ds]
        # prompt text is rebuilt identically to the old builder, so old items match exactly
        keep = [i for i, b in enumerate(built) if b["prompt"] in old_prompts]
        rest = [i for i in range(len(built)) if i not in set(keep)]
        chosen = keep + rng.sample(rest, n - len(keep))
        kept_old += len(keep)
        for i in chosen:
            items.append(dict(category=category, scorer=scorer, max_new_tokens=max_new,
                              in_v50=i in keep, **built[i]))

    assert len({it["prompt"] for it in items}) == len(items), "duplicate prompts"
    with open(OUT, "w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            f.write(json.dumps({"id": i, **it}, ensure_ascii=False) + "\n")
    print(len(items), dict(Counter(it["category"] for it in items)))
    print(f"kept {kept_old}/45 benchmark items from the old 50-question set")


if __name__ == "__main__":
    main()
