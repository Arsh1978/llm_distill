"""Download our compressed models (and reference GGUFs) from Hugging Face into models/ and check them.

Hugging Face repo: https://huggingface.co/Arsh1978/qwen2.5-3b-compressed-kd

Usage (from the repository root or from scripts/):
  python scripts/download_our_models.py              # Q4_K_M GGUFs: ours44-kd, ours15-kd and the three originals (5.0 GB)
  python scripts/download_our_models.py q8           # also the Q8_0 GGUFs of our two models (2.8 GB more)
  python scripts/download_our_models.py hf           # also the bf16 safetensors folders of our two models (5.2 GB more)
  python scripts/download_our_models.py q8 hf        # everything (13 GB)
  python scripts/download_our_models.py --no-originals   # skip the reference Q4_K_M files of the official models

Files land where the rest of the repo expects them: models/gguf/*.gguf, models/kdbig_w4864/, models/kd15_w3840/.
After downloading, every file is checked against checksums/SHA256SUMS.txt.
"""
import argparse
import hashlib
import sys

from huggingface_hub import hf_hub_download

from common import MODELS, ROOT

REPO = "Arsh1978/qwen2.5-3b-compressed-kd"
HF_FILES = ["config.json", "generation_config.json", "model.safetensors",
            "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]

GROUPS = {
    "q4": ["gguf/ours44-kd-Q4_K_M.gguf", "gguf/ours15-kd-Q4_K_M.gguf"],
    "originals": ["gguf/qwen3b-Q4_K_M.gguf", "gguf/qwen1.5b-Q4_K_M.gguf", "gguf/qwen0.5b-Q4_K_M.gguf"],
    "q8": ["gguf/ours44-kd-Q8_0.gguf", "gguf/ours15-kd-Q8_0.gguf"],
    "hf": [f"{d}/{f}" for d in ("kdbig_w4864", "kd15_w3840") for f in HF_FILES],
}


def load_sums():
    sums = {}
    for line in (ROOT / "checksums" / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            sums[parts[1]] = parts[0]
    return sums


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("extra", nargs="*", choices=["q8", "hf"], help="extra file groups to download")
    ap.add_argument("--no-originals", action="store_true", help="skip the Q4_K_M files of the official models")
    args = ap.parse_args()

    files = list(GROUPS["q4"])
    if not args.no_originals:
        files += GROUPS["originals"]
    for group in args.extra:
        files += GROUPS[group]

    sums = load_sums()
    bad = []
    for name in files:
        print(f"Downloading {name}", flush=True)
        path = hf_hub_download(REPO, name, local_dir=str(MODELS))
        expected = sums.get(name)
        if expected is None:
            print("  no checksum listed, not checked")
            continue
        ok = sha256(path) == expected
        print("  sha256 OK" if ok else "  sha256 MISMATCH")
        if not ok:
            bad.append(name)

    if bad:
        print("Checksum mismatch for:", ", ".join(bad))
        sys.exit(1)
    print(f"All {len(files)} files downloaded to {MODELS} and checked.")


if __name__ == "__main__":
    main()
