"""Accuracy tables for the client benchmark (eval_set_rif700: instruction-following + reasoning).

- full precision (vLLM) and Q8_0 (llama.cpp): scored on all 700 directly
- Q4_K_M (llama.cpp): the 550 questions shared with eval_set_700 reuse the answers already
  scored there (same file, image, prompts, settings); only the 150 new ones were run now.
  Ours at Q4 was also rerun on all 700 as a check of this reuse and of run-to-run noise.
Every answer is rescored here with the current scorer. Knowledge (ARC, 150) is reported from
the earlier eval_set_700 runs, separately.
Also scores the edge-model runs (the 0.88B cut of the 1.5B at every stage and precision, the
official 0.5B, and the 3-bit files).
Writes results/bench_accuracy_all.json (results/bench_accuracy.json is the earlier, smaller table).
"""
import json
import math
from collections import defaultdict
from pathlib import Path

from run_eval import score

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results" / "run2" / "results"
CATS = ["instruction", "math", "logic", "multistep"]
items = {it["id"]: it for it in map(json.loads, open(ROOT / "data" / "eval_set_rif700.jsonl", encoding="utf-8"))}
old700 = {it["id"]: it for it in map(json.loads, open(ROOT / "data" / "eval_set_700.jsonl", encoding="utf-8"))}


def rows(tag, ref=items):
    out = {}
    for r in map(json.loads, open(R / f"eval_{tag}.jsonl", encoding="utf-8")):
        it = ref.get(r["id"])
        if it is not None and it["prompt"] == ref[r["id"]]["prompt"]:
            out[r["id"]] = dict(correct=bool(score(it, r["output"])), runaway=r["runaway"], saved=r["correct"])
    return out


def merged(old_tag, new_tag):
    old = rows(old_tag)            # only ids in rif700 survive (the 550 shared ones)
    new = rows(new_tag)
    assert set(old) | set(new) == set(items) and not set(old) & set(new), (old_tag, new_tag)
    return {**old, **new}


def table(rs):
    by = defaultdict(list)
    for i, r in rs.items():
        by[items[i]["category"]].append(r["correct"])
    assert len(rs) == 700
    t = {c: round(100 * sum(by[c]) / len(by[c]), 1) for c in CATS}
    t["overall"] = round(100 * sum(r["correct"] for r in rs.values()) / 700, 1)
    t["runaway"] = sum(r["runaway"] for r in rs.values())
    t["rescore_changed"] = sum(r["correct"] != bool(r["saved"]) for r in rs.values())
    return t


def mcnemar(a, b):
    ids = sorted(set(a) & set(b))
    x = sum(a[i]["correct"] and not b[i]["correct"] for i in ids)
    y = sum(b[i]["correct"] and not a[i]["correct"] for i in ids)
    n, k = x + y, min(x, y)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    return dict(a_only=x, b_only=y, p=round(p, 4))


def knowledge(tag):
    rs = [r for r in map(json.loads, open(R / f"eval_{tag}.jsonl", encoding="utf-8"))
          if old700[r["id"]]["category"] == "knowledge"]
    assert len(rs) == 150
    return round(100 * sum(bool(score(old700[r["id"]], r["output"])) for r in rs) / 150, 1)


def main():
    runs = {
        "3B / full precision (vLLM)": rows("V_rif_3b"),
        "Ours / full precision (vLLM)": rows("V_rif_ours"),
        "1.5B / full precision (vLLM)": rows("V_rif_1p5b"),
        "3B / Q8_0": rows("L_rif_3b_q8"),
        "Ours / Q8_0": rows("L_rif_ours_q8"),
        "3B / Q4_K_M": merged("R700_3b_q4", "L_new_3b_q4"),
        "Ours / Q4_K_M": None,
        "1.5B / Q4_K_M": merged("G700_1p5b_q4", "L_new_1p5b_q4"),
        "Ours / Q4_K_M (full rerun)": rows("L_rif_ours_q4"),
    }
    # ours Q4 merged must use only the 150 new ids from the rerun
    rerun = runs["Ours / Q4_K_M (full rerun)"]
    old_q4 = rows("G700_ours_q4")
    runs["Ours / Q4_K_M"] = {**old_q4, **{i: rerun[i] for i in rerun if i not in old_q4}}

    runs.update({
        "0.88B cut (of 1.5B) / Stage B, no training (vLLM)": rows("V_rif_1p5bcut_B"),
        "0.88B cut / KD 25% (vLLM)": rows("V_rif_kd15_s441"),
        "0.88B cut / KD 50% (vLLM)": rows("V_rif_kd15_s883"),
        "0.88B cut / KD 75% (vLLM)": rows("V_rif_kd15_s1325"),
        "0.88B cut / final, full precision (vLLM)": rows("V_rif_kd15_s1767"),
        "0.88B cut / Q8_0": rows("L_rif_kd15_q8"),
        "0.88B cut / Q4_K_M": rows("L_rif_kd15_q4"),
        "Official 0.5B / full precision (vLLM)": rows("V_rif_0p5b"),
        "Official 0.5B / Q4_K_M": rows("L_rif_0p5b_q4"),
        "1.5B / Q3_K_M": rows("L_rif_1p5b_q3"),
    })
    out = {"accuracy": {k: table(v) for k, v in runs.items()}}
    shared = sorted(old_q4)
    flips = sum(old_q4[i]["correct"] != rerun[i]["correct"] for i in shared)
    out["q4_rerun_check"] = dict(
        n_shared=len(shared), answers_changed=flips,
        old_score=round(100 * sum(old_q4[i]["correct"] for i in shared) / len(shared), 2),
        rerun_score=round(100 * sum(rerun[i]["correct"] for i in shared) / len(shared), 2),
        mcnemar=mcnemar(old_q4, {i: rerun[i] for i in shared}))
    out["mcnemar"] = {
        "ours vs 1.5B, full precision": mcnemar(runs["Ours / full precision (vLLM)"], runs["1.5B / full precision (vLLM)"]),
        "ours vs 1.5B, Q4_K_M": mcnemar(runs["Ours / Q4_K_M"], runs["1.5B / Q4_K_M"]),
        "ours full precision vs ours Q4_K_M": mcnemar(runs["Ours / full precision (vLLM)"], runs["Ours / Q4_K_M"]),
        "3B full precision vs 3B Q4_K_M": mcnemar(runs["3B / full precision (vLLM)"], runs["3B / Q4_K_M"]),
        "0.88B cut Q4_K_M vs official 0.5B Q4_K_M": mcnemar(runs["0.88B cut / Q4_K_M"], runs["Official 0.5B / Q4_K_M"]),
        "0.88B cut Q4_K_M vs 1.5B Q3_K_M": mcnemar(runs["0.88B cut / Q4_K_M"], runs["1.5B / Q3_K_M"]),
        "0.88B cut Q4_K_M vs 1.5B Q4_K_M": mcnemar(runs["0.88B cut / Q4_K_M"], runs["1.5B / Q4_K_M"]),
        "0.88B cut full precision vs 0.88B cut Q4_K_M": mcnemar(runs["0.88B cut / final, full precision (vLLM)"], runs["0.88B cut / Q4_K_M"]),
    }
    out["knowledge_arc150"] = {
        "3B": {"full": knowledge("A700_original"), "q4": knowledge("R700_3b_q4")},
        "Ours": {"full": knowledge("KB700_w4864_s2877"), "q4": knowledge("G700_ours_q4")},
        "1.5B": {"full": knowledge("R700_1.5b"), "q4": knowledge("G700_1p5b_q4")},
        "0.88B cut": {"full": knowledge("V700_kd15")},
    }
    (ROOT / "results" / "bench_accuracy_all.json").write_text(json.dumps(out, indent=2))
    print(f"{'run':<50}" + "".join(f"{c:>12}" for c in CATS + ["overall", "runaway", "rescored"]))
    for k, t in out["accuracy"].items():
        print(f"{k:<50}" + "".join(f"{t[c]:>12}" for c in CATS + ["overall", "runaway", "rescore_changed"]))
    for k in ("q4_rerun_check", "mcnemar", "knowledge_arc150"):
        print(k, json.dumps(out[k], indent=1))


if __name__ == "__main__":
    main()
