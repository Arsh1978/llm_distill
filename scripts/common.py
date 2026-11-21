"""Shared helpers: paths and model loading."""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
DATA = ROOT / "data"

TEACHER = MODELS / "qwen2.5-3b-instruct"


def load(model_dir, dtype=torch.float32):
    """Load model + tokenizer from a local folder.

    fp32 by default: Zen3 CPUs have no native bf16 matmul, so bf16 is much
    slower for compute on this laptop (bf16 is fine for inspection only).
    """
    model_dir = Path(model_dir)
    assert model_dir.exists(), f"Model folder not found: {model_dir}"
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, low_cpu_mem_usage=True)
    model.eval()
    return model, tok
