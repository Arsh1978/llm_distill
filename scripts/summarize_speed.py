"""Speed table for the client benchmark: GPU (L40S) and laptop CPU (Ryzen 5 5600U).

Reads results/run2/results/{speed,llamabench}_gpu_* and results/{speed,llamabench}_cpu_*.
Writes results/bench_speed_all.json (results/bench_speed.json is the earlier 7-model table) and prints the tables.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIRS = {"gpu": ROOT / "results" / "run2" / "results", "cpu": ROOT / "results"}
MODELS = ["qwen3b-f16", "qwen3b-Q8_0", "qwen3b-Q4_K_M", "ours44-kd-f16", "ours44-kd-Q8_0",
          "ours44-kd-Q4_K_M", "qwen1.5b-Q4_K_M", "qwen1.5b-Q3_K_M", "ours44-kd-Q3_K_M",
          "ours15-kd-f16", "ours15-kd-Q8_0", "ours15-kd-Q4_K_M", "qwen0.5b-Q4_K_M"]
PARAMS = {"qwen3b": 3085938688, "ours44-kd": 1726984192, "qwen1.5b": 1543714304,
          "ours15-kd": 883111424, "qwen0.5b": 494032768}


SIZES = {"qwen1.5b-Q3_K_M": 824178944, "ours44-kd-Q3_K_M": 943241760}  # GPU-only files (server sizes)


def bench(d, n):
    f = d / f"llamabench_{n}.json"
    if not f.exists() or not f.stat().st_size:
        return {}
    out = {}
    for r in json.loads(f.read_text()):
        key = "pp512" if r["n_prompt"] and not r["n_gen"] else "tg128"
        out[key] = round(r["avg_ts"], 1)
        out[key + "_sd"] = round(r["stddev_ts"], 1)
    return out


def main():
    gguf = ROOT / "models" / "gguf"
    res = {}
    for dev, d in DIRS.items():
        res[dev] = {}
        for n in MODELS:
            f = d / f"speed_{dev}_{n}_summary.json"
            if not f.exists():
                continue
            s = json.loads(f.read_text())
            g = gguf / f"{n}.gguf"
            size = g.stat().st_size if g.exists() else SIZES[n]
            row = dict(size_gb=round(size / 1e9, 3), params=PARAMS[n.rsplit("-", 2)[0] + "-kd" if "-kd-" in n else n.rsplit("-", 1)[0]],
                       ttft_short_s=s["short"]["ttft_s"], ttft_long_s=s["long"]["ttft_s"],
                       prompt_tok_s_short=s["short"]["prompt_tok_s"], prompt_tok_s_long=s["long"]["prompt_tok_s"],
                       gen_tok_s=s["all_gen_tok_s_median"],
                       total_short_s=s["short"]["total_s"], total_long_s=s["long"]["total_s"],
                       peak_ram_gb=s.get("peak_wset_gb", s.get("peak_rss_gb")),
                       cpu_percent=s.get("cpu_percent_mean"), peak_vram_mib=s.get("peak_vram_mib"),
                       gpu_util=s.get("gpu_util_mean"), **bench(d, f"{dev}_{n}"))
            res[dev][n] = row
    (ROOT / "results" / "bench_speed_all.json").write_text(json.dumps(res, indent=2))
    cols = ["size_gb", "ttft_short_s", "ttft_long_s", "prompt_tok_s_long", "gen_tok_s", "total_short_s",
            "total_long_s", "peak_ram_gb", "peak_vram_mib", "cpu_percent", "pp512", "tg128"]
    for dev, t in res.items():
        print(f"\n== {dev}\n{'model':<18}" + "".join(f"{c[:13]:>14}" for c in cols))
        for n, r in t.items():
            print(f"{n:<18}" + "".join(f"{str(r.get(c, '-')):>14}" for c in cols))


if __name__ == "__main__":
    main()
