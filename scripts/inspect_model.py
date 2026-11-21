import torch
from transformers import AutoModelForCausalLM, AutoConfig

MODEL_DIR = "models/qwen2.5-3b-instruct"

config = AutoConfig.from_pretrained(MODEL_DIR)
print(config)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.bfloat16,   # ~6 GB in RAM instead of ~12 GB in fp32
    low_cpu_mem_usage=True,
)
model.eval()

print(model)  # the module tree

# --- YOUR CODE BELOW ---
# Loop over model.named_parameters() and group the parameter counts
# into: embeddings, attention (q/k/v/o), MLP (gate/up/down), norms, lm_head.