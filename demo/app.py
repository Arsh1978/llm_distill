"""Local demo: chat with the original and the compressed models side by side, on the CPU.

Usage (from the repo root):
    python demo/app.py                      then open http://127.0.0.1:7860
    python demo/app.py --threads 6 --port 7860 --max-loaded 2

What it does:
  * Finds the GGUF files in models/gguf/ (see the README for getting or building them).
  * Starts one llama.cpp server (llama-server, release b12808) per model when it is first used,
    each on its own local port, and stops the least recently used one when more than
    --max-loaded models would be in memory.
  * Serves a web page where you pick a model for each side, type a question or pick one from the
    evaluation set, and watch both answers stream in with their time to first token,
    generation speed, peak RAM and CPU use.
  * For questions taken from the evaluation set, it checks the answer with the same rules as
    scripts/run_eval.py (IFEval items need lm-eval installed; otherwise they are not checked).

Decoding matches the benchmark: the Qwen chat template, greedy decoding, repetition penalty 1.05,
no prompt cache. Nothing leaves the machine: every server listens on 127.0.0.1 only.

Needs Python 3.10+ with psutil and requests (both in requirements.txt).
"""
import argparse
import atexit
import json
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]
GGUF = ROOT / "models" / "gguf"
STATIC = Path(__file__).resolve().parent / "static"
LOGS = Path(__file__).resolve().parent / "logs"

# Every model the demo knows. Accuracy is on the 700-question final benchmark
# (data/eval_set_rif700.jsonl) and CPU speed is generation speed on a Ryzen 5 5600U with 6 threads;
# both come from the README tables (results/bench_accuracy_all.json, results/bench_speed_all.json).
# "full" accuracy was measured at full precision (bf16) in vLLM; the f16 GGUF scores the same.
MODELS = [
    # key                file stem            label                               group        acc   cpu tok/s
    ("qwen3b-f16",       "qwen3b-f16",        "Original Qwen2.5-3B, f16",          "Original",  71.4, 3.8),
    ("qwen3b-Q8_0",      "qwen3b-Q8_0",       "Original Qwen2.5-3B, Q8_0",         "Original",  71.7, 7.0),
    ("qwen3b-Q4_K_M",    "qwen3b-Q4_K_M",     "Original Qwen2.5-3B, Q4_K_M",       "Original",  70.3, 12.4),
    ("ours44-kd-f16",    "ours44-kd-f16",     "ours44-kd (3B pruned 44%), f16",    "Ours",      59.9, 6.7),
    ("ours44-kd-Q8_0",   "ours44-kd-Q8_0",    "ours44-kd (3B pruned 44%), Q8_0",   "Ours",      59.3, 11.4),
    ("ours44-kd-Q4_K_M", "ours44-kd-Q4_K_M",  "ours44-kd (3B pruned 44%), Q4_K_M", "Ours",      61.1, 18.0),
    ("ours15-kd-f16",    "ours15-kd-f16",     "ours15-kd (edge, 0.88B), f16",      "Ours",      51.3, None),
    ("ours15-kd-Q8_0",   "ours15-kd-Q8_0",    "ours15-kd (edge, 0.88B), Q8_0",     "Ours",      50.3, None),
    ("ours15-kd-Q4_K_M", "ours15-kd-Q4_K_M",  "ours15-kd (edge, 0.88B), Q4_K_M",   "Ours",      48.6, 32.1),
    ("qwen1.5b-Q4_K_M",  "qwen1.5b-Q4_K_M",   "Official Qwen2.5-1.5B, Q4_K_M",     "Reference", 53.4, 22.3),
    ("qwen0.5b-f16",     "qwen0.5b-f16",      "Official Qwen2.5-0.5B, f16",        "Reference", 36.1, None),
    ("qwen0.5b-Q4_K_M",  "qwen0.5b-Q4_K_M",   "Official Qwen2.5-0.5B, Q4_K_M",     "Reference", 33.7, 50.6),
]

# Qwen2.5's chat template for a single user turn, exactly what the tokenizer's template produces
# when no system message is given (the evaluation applied the same template).
TEMPLATE = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
            "<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")

# Example questions shown in the page: the first few of each category of the final benchmark.
EXAMPLES_PER_CATEGORY = 8


# ---------------- answer checking (same rules as score() in scripts/run_eval.py) ----------------
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def final_answer(text):
    m = re.findall(r"final answer\s*[:\-]?\s*(.+)", text, flags=re.I)
    if m:
        return m[-1].strip()
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def check(item, text):
    """Returns True or False, or None when the answer cannot be checked here."""
    s = item["scorer"]
    if s == "ifeval":
        try:
            import random
            from langdetect import DetectorFactory
            DetectorFactory.seed = 0
            from lm_eval.tasks.ifeval.utils import InputExample, test_instruction_following_strict
        except ImportError:
            return None
        a = item["answer"]
        inp = InputExample(key=a["key"], instruction_id_list=a["instruction_id_list"],
                           prompt=item["prompt"], kwargs=a["kwargs"])
        state = random.getstate()
        random.seed(0)
        try:
            return bool(test_instruction_following_strict(inp, text).follow_all_instructions)
        finally:
            random.setstate(state)
    fa = final_answer(text)
    if s == "numeric":
        nums = NUM.findall(fa.replace("$", ""))
        if not nums:
            return False
        try:
            return abs(float(nums[-1].replace(",", "").rstrip(".")) - float(item["answer"])) < 1e-6
        except ValueError:
            return False
    if s == "choice":
        m = re.search(r"\(?\b([A-E])\b\)?", fa)
        return bool(m) and m.group(1) == item["answer"]
    if s == "word":
        words = re.findall(r"\b(yes|no|true|false)\b", fa, flags=re.I)
        return bool(words) and words[0].lower() == item["answer"].lower()
    return None


def load_examples():
    path = ROOT / "data" / "eval_set_rif700.jsonl"
    out, per_cat = [], {}
    if not path.exists():
        return out
    for line in path.open(encoding="utf-8"):
        it = json.loads(line)
        c = it["category"]
        if per_cat.get(c, 0) >= EXAMPLES_PER_CATEGORY:
            continue
        per_cat[c] = per_cat.get(c, 0) + 1
        out.append(it)
    return out


def expected_text(item):
    if item["scorer"] == "ifeval":
        return "follows every instruction: " + ", ".join(item["answer"]["instruction_id_list"])
    return str(item["answer"])


# ---------------- llama-server processes ----------------
def _port_free(port):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


class Server:
    def __init__(self, key, path, port, proc, log):
        self.key, self.path, self.port, self.proc, self.log = key, path, port, proc, log
        self.ps = psutil.Process(proc.pid)
        self.last_used = time.time()
        self.busy = threading.Lock()  # one request at a time per model (one server slot)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def alive(self):
        return self.proc.poll() is None

    def stop(self):
        if self.alive():
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()


class Manager:
    def __init__(self, exe, threads, ctx, max_loaded, base_port):
        self.exe, self.threads, self.ctx = exe, threads, ctx
        self.max_loaded, self.base_port = max_loaded, base_port
        self.servers = {}
        self.lock = threading.Lock()
        self.loading = {}  # key -> Event, so two requests never start the same model twice

    def available(self):
        return {k: GGUF / f"{stem}.gguf" for k, stem, *_ in MODELS if (GGUF / f"{stem}.gguf").exists()}

    def _free_port(self):
        used = {s.port for s in self.servers.values()}
        p = self.base_port
        while p in used or not _port_free(p):
            p += 1
        return p

    def get(self, key, on_status=lambda msg: None):
        """Return a running server for this model, starting it (and evicting another) if needed."""
        while True:
            with self.lock:
                s = self.servers.get(key)
                if s and s.alive():
                    s.last_used = time.time()
                    return s
                if s:  # it died; forget it
                    self.servers.pop(key).stop()
                ev = self.loading.get(key)
                if ev is None:
                    ev = self.loading[key] = threading.Event()
                    break
            on_status("waiting for the model to load")
            ev.wait()
        try:
            return self._start(key, on_status)
        finally:
            with self.lock:
                self.loading.pop(key).set()

    def _start(self, key, on_status):
        path = self.available().get(key)
        if path is None:
            raise RuntimeError(f"{key}.gguf is not in models/gguf/")
        with self.lock:
            while len(self.servers) >= self.max_loaded:
                idle = [s for s in self.servers.values() if not s.busy.locked()]
                if not idle:
                    break  # everything is busy; go over the limit rather than kill a running answer
                old = min(idle, key=lambda s: s.last_used)
                on_status(f"unloading {old.key} to free memory")
                self.servers.pop(old.key).stop()
            port = self._free_port()
        LOGS.mkdir(exist_ok=True)
        log = open(LOGS / f"server_{key}.log", "w", encoding="utf-8")
        cmd = [str(self.exe), "-m", str(path), "-t", str(self.threads), "-np", "1", "-c", str(self.ctx),
               "--host", "127.0.0.1", "--port", str(port)]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        s = Server(key, path, port, proc, log)
        on_status(f"loading {path.name} ({path.stat().st_size / 1e9:.2f} GB)")
        t0 = time.time()
        while time.time() - t0 < 300:
            if not s.alive():
                s.stop()
                raise RuntimeError(f"llama-server exited while loading; see demo/logs/server_{key}.log")
            try:
                if requests.get(f"{s.url}/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.3)
        else:
            s.stop()
            raise RuntimeError("the model did not load within 5 minutes")
        s.load_s = round(time.time() - t0, 1)
        with self.lock:
            self.servers[key] = s
        return s

    def unload_all(self):
        with self.lock:
            for s in self.servers.values():
                s.stop()
            self.servers.clear()

    def status(self):
        with self.lock:
            loaded = {}
            for k, s in self.servers.items():
                try:
                    loaded[k] = round(s.ps.memory_info().rss / 1e9, 2)
                except psutil.Error:
                    pass
        return loaded


class Sampler(threading.Thread):
    """Samples RAM and CPU use of one llama-server process while it answers."""

    def __init__(self, ps):
        super().__init__(daemon=True)
        self.ps, self.stop_ev = ps, threading.Event()
        self.rss, self.cpu = [], []
        try:
            self.ps.cpu_percent(None)
        except psutil.Error:
            pass

    def run(self):
        while not self.stop_ev.wait(0.2):
            try:
                self.rss.append(self.ps.memory_info().rss)
                self.cpu.append(self.ps.cpu_percent(None))
            except psutil.Error:
                return

    def finish(self):
        self.stop_ev.set()
        self.join(1)
        busy = [c for c in self.cpu if c > 0] or self.cpu
        return dict(peak_ram_gb=round(max(self.rss) / 1e9, 2) if self.rss else None,
                    cpu_percent=round(sum(busy) / len(busy)) if busy else None,
                    cpu_cores=psutil.cpu_count())


# ---------------- web server ----------------
def make_handler(mgr, examples):
    by_id = {str(it["id"]): it for it in examples}
    info = {k: dict(key=k, label=label, group=group, accuracy=acc, cpu_tok_s=tps)
            for k, _, label, group, acc, tps in MODELS}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = (STATIC / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/models":
                avail, loaded = mgr.available(), mgr.status()
                rows = []
                for k, m in info.items():
                    if k in avail:
                        rows.append(dict(m, size_gb=round(avail[k].stat().st_size / 1e9, 2),
                                         loaded=k in loaded, ram_gb=loaded.get(k)))
                self._json(dict(models=rows, threads=mgr.threads, max_loaded=mgr.max_loaded))
            elif self.path == "/api/examples":
                self._json([dict(id=str(it["id"]), category=it["category"], source=it["source"],
                                 prompt=it["prompt"], expected=expected_text(it)) for it in examples])
            else:
                self._json(dict(error="not found"), 404)

        def do_POST(self):
            if self.path == "/api/unload":
                mgr.unload_all()
                return self._json(dict(ok=True))
            if self.path != "/api/generate":
                return self._json(dict(error="not found"), 404)
            req = self._body()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self._generate(req)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # the page stopped or closed the request

        def _send(self, **ev):
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            self.wfile.flush()

        def _generate(self, req):
            key, prompt = req.get("model"), (req.get("prompt") or "").strip()
            max_tokens = max(16, min(int(req.get("max_tokens") or 1024), 4096))
            item = by_id.get(str(req.get("example_id"))) if req.get("example_id") is not None else None
            if item is not None and prompt != item["prompt"].strip():
                item = None  # the example text was edited, so its answer key no longer applies
            if not prompt:
                return self._send(type="error", message="empty question")
            try:
                srv = mgr.get(key, on_status=lambda m: self._send(type="status", message=m))
            except Exception as e:  # noqa: BLE001
                return self._send(type="error", message=str(e))
            with srv.busy:
                srv.last_used = time.time()
                self._send(type="status", message="thinking")
                sampler = Sampler(srv.ps)
                sampler.start()
                body = dict(prompt=TEMPLATE.format(prompt=prompt), n_predict=max_tokens, temperature=0.0,
                            top_k=1, repeat_penalty=1.05, repeat_last_n=16384, cache_prompt=False, seed=0,
                            stream=True)
                t0 = time.perf_counter()
                ttft, text, final = None, [], {}
                try:
                    with requests.post(f"{srv.url}/completion", json=body, stream=True, timeout=3600) as r:
                        if r.status_code != 200:
                            try:
                                msg = r.json()["error"]["message"]
                            except Exception:  # noqa: BLE001
                                msg = r.text[:300]
                            return self._send(type="error", message=f"llama-server: {msg}")
                        for raw in r.iter_lines():
                            if not raw.startswith(b"data: "):
                                continue
                            chunk = json.loads(raw[6:])
                            piece = chunk.get("content", "")
                            if piece:
                                if ttft is None:
                                    ttft = time.perf_counter() - t0
                                text.append(piece)
                                self._send(type="token", text=piece)
                            if chunk.get("stop"):
                                final = chunk
                                break
                finally:
                    usage = sampler.finish()
                total = time.perf_counter() - t0
                t = final.get("timings", {})
                metrics = dict(
                    ttft_s=round(ttft, 2) if ttft is not None else None,
                    total_s=round(total, 2),
                    prompt_tokens=t.get("prompt_n"),
                    prompt_tok_s=round(t["prompt_per_second"], 1) if t.get("prompt_per_second") else None,
                    gen_tokens=t.get("predicted_n"),
                    gen_tok_s=round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else None,
                    stopped_at_limit=final.get("stop_type") == "limit",
                    load_s=getattr(srv, "load_s", None), **usage)
                srv.load_s = None  # report the load time only on the first answer
                result = None
                if item is not None:
                    answer = "".join(text)
                    result = dict(expected=expected_text(item), correct=check(item, answer),
                                  extracted=None if item["scorer"] == "ifeval" else final_answer(answer))
                self._send(type="done", metrics=metrics, check=result)

    return Handler


def find_server_exe(arg):
    cands = [Path(arg)] if arg else []
    cands += [ROOT / "tools" / "llama-b12808-cpu" / "llama-server.exe", ROOT / "tools" / "llama-b12808-cpu" / "llama-server"]
    for c in cands:
        if c.is_file():
            return c
        for name in ("llama-server.exe", "llama-server"):
            if (c / name).is_file():
                return c / name
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7860, help="port of the demo page (default 7860)")
    ap.add_argument("--threads", type=int, default=max(1, (psutil.cpu_count(logical=False) or 4)),
                    help="CPU threads per model (default: number of physical cores)")
    ap.add_argument("--ctx", type=int, default=4096, help="context size per model (default 4096)")
    ap.add_argument("--max-loaded", type=int, default=2, help="models kept in memory at once (default 2)")
    ap.add_argument("--llama-bin", default=None,
                    help="llama-server executable or its folder (default: tools/llama-b12808-cpu/)")
    ap.add_argument("--server-base-port", type=int, default=8101, help="first port for the model servers")
    args = ap.parse_args()

    exe = find_server_exe(args.llama_bin)
    if exe is None:
        sys.exit("llama-server not found. Download llama.cpp release b12808 from "
                 "https://github.com/ggml-org/llama.cpp/releases/tag/b12808, unzip it into "
                 "tools/llama-b12808-cpu/, or pass --llama-bin.")
    mgr = Manager(exe, args.threads, args.ctx, args.max_loaded, args.server_base_port)
    if not mgr.available():
        sys.exit(f"No known GGUF files in {GGUF}. See the README (Models and checksums) to get them.")
    atexit.register(mgr.unload_all)

    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(mgr, load_examples()))
    httpd.daemon_threads = True
    print(f"llama-server: {exe}", flush=True)
    print(f"models found: {', '.join(mgr.available())}", flush=True)
    print(f"Demo running at http://127.0.0.1:{args.port}  (Ctrl+C to stop; model servers stop with it)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        mgr.unload_all()


if __name__ == "__main__":
    main()
