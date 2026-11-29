"""Build the reasoning + instruction-following 700-question set -> data/eval_set_rif700.jsonl

The client benchmark asks for "reasoning and instruction-following accuracy", so this set has
no knowledge questions. It is eval_set_700.jsonl minus the 150 ARC items, plus 150 new items
from the same sources, sampled with a fixed seed from items not already in the set:

  instruction (250)  IFEval: 150 from eval_set_700 + 100 new
  math        (150)  GSM8K test: all 150 from eval_set_700
  logic       (200)  BBH logical_deduction_3 / boolean_expressions / web_of_lies:
                     150 from eval_set_700 + 17 / 17 / 16 new
  multistep   (100)  BBH multistep_arithmetic_two / tracking_shuffled_objects_3: all 100 from eval_set_700

The 550 kept items are copied byte for byte and keep their ids (0-699), so answers already
scored on eval_set_700 can be matched by id. New items get ids 700-849 and "new_in_rif": true.
Prompts, scorers and the 4096-token limit are built by the same functions as eval_set_700.

Leak safety: the 13-gram leak filter in build_kd_mix.py indexed all 541 IFEval prompts and the
full test split of every BBH subset used here, so the new items were already excluded from
training data.
"""
import json
import random
from collections import Counter

from build_eval_set_700 import bbh_item, ifeval_item, load
from common import DATA

SEED = 42
SRC = DATA / "eval_set_700.jsonl"
OUT = DATA / "eval_set_rif700.jsonl"

NEW = [  # (kind, subset, category, scorer, n_new)
    ("ifeval", None, "instruction", "ifeval", 100),
    ("bbh", "logical_deduction_three_objects", "logic", "choice", 17),
    ("bbh", "boolean_expressions", "logic", "word", 17),
    ("bbh", "web_of_lies", "logic", "word", 16),
]


def main():
    old = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    kept = [it for it in old if it["category"] != "knowledge"]
    assert len(kept) == 550, len(kept)
    used = {it["prompt"] for it in old}

    rng = random.Random(SEED)
    new, next_id = [], 700
    for kind, subset, category, scorer, n in NEW:
        ds, make = load(kind, subset)
        built = [make(ex) for ex in ds]
        source = built[0]["source"]
        n_old = sum(it["source"] == source for it in old)
        # every old item of this source must be rebuilt identically, else prompts drifted
        assert sum(b["prompt"] in used for b in built) == n_old, (source, n_old)
        rest = [b for b in built if b["prompt"] not in used]
        for b in rng.sample(rest, n):
            new.append(dict(id=next_id, category=category, scorer=scorer, max_new_tokens=4096,
                            in_v50=False, new_in_rif=True, **b))
            next_id += 1
        print(f"{source:<45} old {n_old:>3}  pool {len(rest):>3}  new {n}")

    items = kept + new
    assert len(items) == 700
    assert len({it["prompt"] for it in items}) == 700, "duplicate prompts"
    assert len({it["id"] for it in items}) == 700, "duplicate ids"
    with open(OUT, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(len(items), dict(Counter(it["category"] for it in items)))
    print(dict(Counter(it["source"] for it in items)))


if __name__ == "__main__":
    main()
