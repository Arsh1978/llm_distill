"""Shared helpers: paths and model loading."""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
DATA = ROOT / "data"

TEACHER = MODELS / "qwen2.5-3b-instruct"


def load(model_dir, dtype=None):
    """Load model + tokenizer. GPU (fp16) if available, else CPU (fp32)."""
    model_dir = Path(model_dir)
    assert model_dir.exists(), f"Model folder not found: {model_dir}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, low_cpu_mem_usage=True).to(device)
    model.eval()
    return model, tok
