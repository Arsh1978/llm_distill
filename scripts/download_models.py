"""Download the official Qwen2.5 models used in this project into models/.

Usage (from the repository root or from scripts/):
  python scripts/download_models.py                 # 3B teacher + 1.5B + 0.5B references
  python scripts/download_models.py 3b              # only the 3B teacher
  python scripts/download_models.py 3b 1.5b         # any subset

  3b    Qwen/Qwen2.5-3B-Instruct    teacher / original model, ~6.2 GB   -> models/qwen2.5-3b-instruct
  1.5b  Qwen/Qwen2.5-1.5B-Instruct  reference + source of the 0.88B cut -> models/qwen2.5-1.5b-instruct
  0.5b  Qwen/Qwen2.5-0.5B-Instruct  small reference, ~1 GB             -> models/qwen2.5-0.5b-instruct

The 3B and 0.5B are pinned to the exact Hugging Face revisions used in this project, so a
fresh download gives the same weights. The 1.5B was downloaded from "main" on 27 Nov 2026;
its checksums are in checksums/SHA256SUMS.txt.
"""
import argparse

from huggingface_hub import snapshot_download

from common import MODELS

REPOS = {
    "3b": ("Qwen/Qwen2.5-3B-Instruct", "qwen2.5-3b-instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-1.5b-instruct", None),
    "0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "qwen2.5-0.5b-instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="*", choices=list(REPOS), default=list(REPOS),
                    help="models to download (default: all three)")
    args = ap.parse_args()
    for key in args.which:
        repo_id, folder, revision = REPOS[key]
        local_dir = MODELS / folder
        print(f"Downloading {repo_id} (revision {revision or 'main'}) -> {local_dir}")
        path = snapshot_download(repo_id=repo_id, local_dir=str(local_dir), revision=revision)
        print("Done:", path)


if __name__ == "__main__":
    main()
