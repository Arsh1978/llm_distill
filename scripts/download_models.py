from huggingface_hub import snapshot_download

MODELS = {
    "Qwen/Qwen2.5-3B-Instruct": "models/qwen2.5-3b-instruct",   # teacher (~6 GB)
    "Qwen/Qwen2.5-0.5B-Instruct": "models/qwen2.5-0.5b-instruct", # future student (~1 GB)
}

for repo_id, local_dir in MODELS.items():
    print(f"Downloading {repo_id} -> {local_dir}")
    path = snapshot_download(repo_id=repo_id, local_dir=local_dir)
    print("Done:", path)