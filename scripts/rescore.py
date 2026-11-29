"""Re-score saved eval outputs against the current data/eval_set.jsonl (no model needed).

Usage: python scripts/rescore.py <tag> [eval_set file in data/, default eval_set.jsonl]
Useful after correcting a label or fixing a scorer; updates the summary's accuracy fields.
"""
import json
import sys

from common import DATA, RESULTS
from run_eval import score, summarize

tag = sys.argv[1]
items = {it["id"]: it for it in map(json.loads, open(DATA / (sys.argv[2] if len(sys.argv) > 2 else "eval_set.jsonl"), encoding="utf-8"))}
path = RESULTS / f"eval_{tag}.jsonl"
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
for r in rows:
    r["answer"] = items[r["id"]]["answer"]
    r["correct"] = score(items[r["id"]], r["output"])
path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
sp = RESULTS / f"eval_{tag}_summary.json"
old = json.loads(sp.read_text()) if sp.exists() else {}
keep = {k: v for k, v in old.items() if k in ("params", "peak_ram_gb", "dtype", "threads")}
s = summarize(rows, tag, old.get("model_dir", ""), keep)
sp.write_text(json.dumps(s, indent=2))
print(json.dumps(s, indent=2))
