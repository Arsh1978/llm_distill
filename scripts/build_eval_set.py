"""Build the fixed 50-question eval set -> data/eval_set.jsonl

Sampled from public benchmarks with a fixed seed so it is fully reproducible.
Every item has an automatically checkable answer (no judging of explanations).

  math (15)        GSM8K test                                   numeric
  logic (15)       BBH logical_deduction_3 / boolean_expressions / web_of_lies (5 each)
  multistep (10)   BBH multistep_arithmetic_two / tracking_shuffled_objects_3 (5 each)
  knowledge_if (10) ARC-Challenge test (5, letter) + 5 hand-written instruction-following
                   prompts with programmatic checks (see INSTRUCTION_ITEMS)

Token limits: math/multistep 384, logic/ARC 512, IF 64. (v1 used 256/192 for logic/ARC,
which cut off the original model's reasoning on 8 items, so v2 raised them.)
Logic and ARC prompts state the exact answer format; math/multistep prompts are unchanged.
"""
import json
import random

from datasets import load_dataset

from common import DATA

SEED = 42

# Known label errors in the source benchmarks, verified by hand: {question_prefix: corrected_answer}
LABEL_FIXES = {
    # Kim 430+320=750, Maryam 300+400=700 -> 430+750+300+700 = 2180 (GSM8K label says 2280)
    "The girls are trying to raise money for a carnival.": "2180",
}
FINAL = "\n\nThink step by step if needed, then end your reply with a line of the form 'Final answer: <answer>'."


def final_hint(fmt):
    """Same instruction as FINAL, but states the exact answer format (used for logic + ARC)."""
    return ("\n\nThink step by step if needed, then end your reply with a line of the form "
            f"'Final answer: {fmt}'.")


# answer-format hint per BBH logic subtask (math/multistep prompts are unchanged)
LOGIC_FORMAT = {
    "logical_deduction_three_objects": "(A), (B) or (C)",
    "boolean_expressions": "True or False",
    "web_of_lies": "Yes or No",
}


def sample(ds, n, rng):
    idx = rng.sample(range(len(ds)), n)
    return [ds[i] for i in idx]


def gsm8k(n, rng):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    for i, ex in enumerate(sample(ds, n, rng)):
        ans = ex["answer"].split("####")[-1].strip().replace(",", "")
        for prefix, fixed in LABEL_FIXES.items():
            if ex["question"].startswith(prefix):
                ans = fixed
        yield dict(category="math", source="gsm8k", prompt=ex["question"] + FINAL,
                   answer=ans, scorer="numeric", max_new_tokens=384)


def bbh(subset, category, scorer, n, rng, max_new_tokens):
    ds = load_dataset("lukaemon/bbh", subset, split="test")
    suffix = final_hint(LOGIC_FORMAT[subset]) if subset in LOGIC_FORMAT else FINAL
    for ex in sample(ds, n, rng):
        yield dict(category=category, source=f"bbh/{subset}", prompt=ex["input"] + suffix,
                   answer=ex["target"].strip("()"), scorer=scorer, max_new_tokens=max_new_tokens)


def arc(n, rng):
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    for ex in sample(ds, n, rng):
        opts = "\n".join(f"({l}) {t}" for l, t in zip(ex["choices"]["label"], ex["choices"]["text"]))
        yield dict(category="knowledge_if", source="arc_challenge",
                   prompt=f"{ex['question']}\nOptions:\n{opts}" + final_hint("(A), (B), (C) or (D)"),
                   answer=ex["answerKey"], scorer="choice", max_new_tokens=512)


INSTRUCTION_ITEMS = [
    dict(prompt="Write the word banana in all uppercase letters. Output nothing else.",
         answer="BANANA", scorer="exact_strip"),
    dict(prompt="How many days are in a leap year? Reply with only the number, no other text.",
         answer="366", scorer="exact_strip"),
    dict(prompt="Spell the word 'cat' backwards in lowercase. Output only the result.",
         answer="tac", scorer="exact_strip"),
    dict(prompt="Return a JSON object with keys \"city\" and \"country\" for the capital of Japan. "
                "Output only the JSON, no code fences, no explanation.",
         answer={"city": "tokyo", "country": "japan"}, scorer="json_keys"),
    dict(prompt="List the three primary colors of light as a single comma-separated line in lowercase, "
                "in the order red, green, blue. Output nothing else.",
         answer="red, green, blue", scorer="exact_strip"),
]


def main():
    rng = random.Random(SEED)
    items = []
    items += gsm8k(15, rng)
    items += bbh("logical_deduction_three_objects", "logic", "choice", 5, rng, 512)
    items += bbh("boolean_expressions", "logic", "word", 5, rng, 512)
    items += bbh("web_of_lies", "logic", "word", 5, rng, 512)
    items += bbh("multistep_arithmetic_two", "multistep", "numeric", 5, rng, 384)
    items += bbh("tracking_shuffled_objects_three_objects", "multistep", "choice", 5, rng, 384)
    items += arc(5, rng)
    items += [dict(category="knowledge_if", source="handwritten_if", max_new_tokens=64, **it)
              for it in INSTRUCTION_ITEMS]

    DATA.mkdir(exist_ok=True)
    with open(DATA / "eval_set.jsonl", "w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            f.write(json.dumps({"id": i, **it}, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(items), Counter(it["category"] for it in items))


if __name__ == "__main__":
    main()
