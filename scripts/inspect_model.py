"""Print a model's config, its module tree and a short parameter summary (no GPU needed).

Usage: python scripts/inspect_model.py [model_dir]     (default: models/qwen2.5-3b-instruct)

Works for the original models and for every pruned model in this project, because the pruned
models are standard Qwen2 checkpoints. For the full per-component parameter breakdown that
the report uses, run analyze_architecture.py instead.
"""
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from common import TEACHER


def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else str(TEACHER)
    config = AutoConfig.from_pretrained(model_dir)
    print(config)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,     # ~half the RAM of fp32
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(model)  # the module tree
    total = sum(p.numel() for p in model.parameters())
    print(f"\nlayers {config.num_hidden_layers}, hidden {config.hidden_size}, "
          f"MLP width {config.intermediate_size}, heads {config.num_attention_heads} "
          f"(KV heads {config.num_key_value_heads}), vocab {config.vocab_size}")
    print(f"parameters: {total:,} (tied embedding counted once)")


if __name__ == "__main__":
    main()
