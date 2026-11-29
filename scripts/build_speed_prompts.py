"""Build the fixed prompts for the speed benchmark -> data/speed_prompts.json

Speed only, not accuracy: the same 20 prompts are sent to every model on the GPU and on the
laptop CPU, one request at a time, each generating exactly 256 tokens.

  short (10)  questions from eval_set_rif700 (seed 42), typically 60-250 prompt tokens
  long  (10)  ~1,000-token prompts: GSM8K test problems listed one after another, then
              "solve the last one" (a realistic long-context request)

Token counts use the Qwen2.5 tokenizer, which is identical for the 3B, our model and the 1.5B.
"""
import json
import random

from datasets import load_dataset
from transformers import AutoTokenizer

from common import DATA, TEACHER

SEED, N, LONG_TARGET = 42, 10, 1000


def n_tokens(tok, text):
    chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                   add_generation_prompt=True)
    return len(tok(chat, add_special_tokens=False)["input_ids"])


def main():
    tok = AutoTokenizer.from_pretrained(TEACHER)
    rng = random.Random(SEED)
    rif = [json.loads(l) for l in open(DATA / "eval_set_rif700.jsonl", encoding="utf-8")]
    short = [dict(kind="short", eval_id=it["id"], prompt=it["prompt"]) for it in rng.sample(rif, N)]

    gsm = [ex["question"] for ex in load_dataset("openai/gsm8k", "main", split="test")]
    rng.shuffle(gsm)
    long, pos = [], 0
    for _ in range(N):
        probs = []
        while True:
            probs.append(gsm[pos]); pos += 1
            body = "\n\n".join(f"Problem {i + 1}: {q}" for i, q in enumerate(probs))
            text = (f"Below are {len(probs)} math problems.\n\n{body}\n\n"
                    f"Solve only Problem {len(probs)}. Think step by step, then end with "
                    f"'Final answer: <answer>'.")
            if n_tokens(tok, text) >= LONG_TARGET:
                break
        long.append(dict(kind="long", eval_id=None, prompt=text))

    prompts = short + long
    for p in prompts:
        p["n_prompt_tokens"] = n_tokens(tok, p["prompt"])
    (DATA / "speed_prompts.json").write_text(json.dumps(prompts, indent=1, ensure_ascii=False), encoding="utf-8")
    for kind in ("short", "long"):
        n = [p["n_prompt_tokens"] for p in prompts if p["kind"] == kind]
        print(f"{kind}: {len(n)} prompts, {min(n)}-{max(n)} tokens, mean {sum(n) / len(n):.0f}")


if __name__ == "__main__":
    main()
