"""Latency / throughput / memory benchmark against a running llama-server (GPU or CPU).

Usage: python scripts/bench_speed.py <server_url> <tag> --tokenizer <hf_dir> [--pid PID] [--gpu]

Sends the 20 fixed prompts of data/speed_prompts.json one at a time (no batching), streaming,
greedy, exactly 256 generated tokens each (ignore_eos), prompt cache off so every request
processes its whole prompt. Two warm-up requests are run first and not counted.

Per request it records:
  ttft_s        client-side time from sending the request to the first generated token
  total_s       client-side time for the whole response (prompt + 256 tokens)
  prompt_tok_s  prompt processing speed reported by llama-server
  gen_tok_s     generation speed reported by llama-server
With --pid (the llama-server process) it samples that process's RAM and CPU use every 0.2 s;
with --gpu it also samples GPU memory and utilisation from nvidia-smi.

Writes results/speed_<tag>.jsonl and results/speed_<tag>_summary.json.
"""
import argparse
import json
import statistics as st
import subprocess
import threading
import time

import psutil
import requests
from transformers import AutoTokenizer

from common import DATA, RESULTS

N_GEN = 256


class Sampler(threading.Thread):
    def __init__(self, pid=None, gpu=False, every=0.2):
        super().__init__(daemon=True)
        self.proc = psutil.Process(pid) if pid else None
        self.gpu, self.every, self.stop = gpu, every, threading.Event()
        self.rss, self.cpu, self.vram, self.gutil = [], [], [], []
        if self.proc:
            self.proc.cpu_percent(None)

    def run(self):
        while not self.stop.is_set():
            if self.proc:
                try:
                    self.rss.append(self.proc.memory_info().rss)
                    self.cpu.append(self.proc.cpu_percent(None))
                except psutil.Error:
                    pass
            if self.gpu:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                m, u = out.strip().splitlines()[0].split(",")
                self.vram.append(float(m)); self.gutil.append(float(u))
            time.sleep(self.every)


def one(url, text):
    body = dict(prompt=text, n_predict=N_GEN, ignore_eos=True, temperature=0.0, top_k=1,
                repeat_penalty=1.05, repeat_last_n=16384, cache_prompt=False, seed=0, stream=True)
    t0 = time.perf_counter()
    ttft, final = None, None
    with requests.post(f"{url}/completion", json=body, stream=True, timeout=3600) as r:
        for line in r.iter_lines():
            if not line.startswith(b"data: "):
                continue
            ev = json.loads(line[6:])
            if ttft is None and ev.get("content"):
                ttft = time.perf_counter() - t0
            if ev.get("stop"):
                final = ev
    total = time.perf_counter() - t0
    t = final["timings"]
    return dict(ttft_s=round(ttft, 4), total_s=round(total, 3), n_prompt=t["prompt_n"], n_gen=t["predicted_n"],
                prompt_ms=round(t["prompt_ms"], 2), prompt_tok_s=round(t["prompt_per_second"], 2),
                gen_tok_s=round(t["predicted_per_second"], 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("tag")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--pid", type=int, help="llama-server process to sample RAM / CPU from")
    ap.add_argument("--gpu", action="store_true", help="also sample nvidia-smi")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    prompts = json.loads((DATA / "speed_prompts.json").read_text(encoding="utf-8"))[: args.limit]
    fmt = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                            add_generation_prompt=True)
    props = requests.get(f"{args.url}/props", timeout=60).json()
    for p in (prompts[0], prompts[-1]):  # warm-up, not counted
        one(args.url, fmt(p["prompt"]))

    sampler = Sampler(args.pid, args.gpu)
    sampler.start()
    rows = []
    for i, p in enumerate(prompts):
        r = dict(i=i, kind=p["kind"], **one(args.url, fmt(p["prompt"])))
        assert r["n_gen"] == N_GEN, r
        rows.append(r)
        print(f"[{i:02d}] {p['kind']:<5} {r['n_prompt']:>5} in  ttft {r['ttft_s']:.3f}s  "
              f"pp {r['prompt_tok_s']:>8.1f} tok/s  gen {r['gen_tok_s']:>6.1f} tok/s  total {r['total_s']:.2f}s", flush=True)
    sampler.stop.set(); sampler.join()

    (RESULTS / f"speed_{args.tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summ = {"tag": args.tag, "model": props.get("model_path"), "n_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
            "build": props.get("build_info"), "n_gen_per_request": N_GEN}
    for kind in ("short", "long"):
        g = [r for r in rows if r["kind"] == kind]
        if g:
            summ[kind] = {k: round(st.median(r[k] for r in g), 4) for k in
                          ("n_prompt", "ttft_s", "prompt_tok_s", "gen_tok_s", "total_s")}
    summ["all_gen_tok_s_median"] = round(st.median(r["gen_tok_s"] for r in rows), 2)
    if sampler.rss:
        summ["peak_rss_gb"] = round(max(sampler.rss) / 1e9, 3)
        try:  # Windows: true peak working set of the process
            summ["peak_wset_gb"] = round(sampler.proc.memory_info().peak_wset / 1e9, 3)
        except AttributeError:
            pass
        summ["cpu_percent_mean"] = round(st.mean(sampler.cpu), 1)
        summ["logical_cpus"] = psutil.cpu_count()
    if sampler.vram:
        summ["peak_vram_mib"] = max(sampler.vram)
        summ["gpu_util_mean"] = round(st.mean(sampler.gutil), 1)
    (RESULTS / f"speed_{args.tag}_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
