#!/bin/bash
# One-time setup of a Linux GPU machine (we used an NVIDIA L40S 48 GB on Brev, Ubuntu, CUDA driver
# installed, Docker with the NVIDIA runtime). Creates two Python environments, builds the
# llama.cpp CPU tools used for GGUF conversion and quantization, pulls the llama.cpp CUDA server
# image, and downloads the three official models.
#
#   ~/venv        PyTorch + transformers: pruning, LoRA, logit distillation  (requirements.txt)
#   ~/venv-vllm   vLLM: fast evals and teacher answer generation             (requirements-vllm.txt)
#
# Two environments because vLLM pins its own torch build; keeping training in a separate
# environment means a vLLM upgrade can never change the training code's numerics.
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

echo "== uv (fast Python package installer)"
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
source ~/.local/bin/env 2>/dev/null || true

echo "== training environment ~/venv"
uv venv ~/venv --python 3.11
uv pip install -p ~/venv/bin/python -r "$ROOT/requirements.txt" cmake
~/venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

echo "== vLLM environment ~/venv-vllm"
uv venv ~/venv-vllm --python 3.11
uv pip install -p ~/venv-vllm/bin/python -r "$ROOT/requirements-vllm.txt"
for py in ~/venv/bin/python ~/venv-vllm/bin/python; do $py -c "import nltk; nltk.download('punkt_tab', quiet=True)"; done

echo "== llama.cpp at commit 8e23278 (converter + llama-quantize, CPU build is enough)"
L=~/llama.cpp
[ -d $L ] || git clone https://github.com/ggml-org/llama.cpp $L
git -C $L checkout 8e23278
uv pip install -p ~/venv/bin/python "$L/gguf-py"
uv pip install -p ~/venv-vllm/bin/python "$L/gguf-py"
~/venv/bin/cmake -S $L -B $L/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
~/venv/bin/cmake --build $L/build --target llama-quantize -j "$(nproc)"

echo "== llama.cpp CUDA server image (pinned digest) and llama-bench image"
docker pull ghcr.io/ggml-org/llama.cpp@sha256:c94503b4e7839fcacebc7fd04b7cef66376dc15a38e50e221e73871241a12982
docker pull ghcr.io/ggml-org/llama.cpp:full-cuda-b12808 || echo "llama-bench image not available: llama-bench numbers will be skipped"

echo "== models"
cd "$ROOT" && ~/venv/bin/python scripts/download_models.py
echo "== SETUP DONE"
