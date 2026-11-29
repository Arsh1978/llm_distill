"""Structured pruning strategies for Qwen2-style models (all keep a standard architecture).

Depth (remove whole decoder layers):
  remove_layers(model, idx)               drop layers, renumber KV-cache slots, fix config
  block_by_angular_distance(...)          Gromov et al. 2024: n consecutive layers whose
                                          input/output hidden states are closest in angle
  greedy_ppl_removal(...)                 SLEB / Shortened-LLaMA style: iteratively remove the
                                          layer whose removal raises calibration ppl least
  replaceme_fold(...)                     ReplaceMe (2025): fit a linear map T for the removed
                                          block by least squares and fold it into the
                                          down_proj of the layer before the block (0 new params)

Width (shrink every MLP uniformly, so config.intermediate_size stays a single value):
  mlp_neuron_scores(...)                  activation-based neuron importance (Minitron) and
                                          Wanda-style |activation| x ||W_down column||
  prune_mlp_neurons(model, keep_idx)      slice gate/up rows and down columns

Everything works on GPU (fp16) or CPU (fp32). Calibration texts come from
layer_importance.calibration_texts (wikitext-2 train + GSM8K train), disjoint from the eval set.
"""
import math

import torch


# ------------------------------------------------------------------ helpers
def _encode(tok, ex, seq_len, device):
    """ex is plain text (loss on all tokens) or {"prompt", "response"} (chat-formatted,
    loss on response tokens only, as in RESP / self-data distillation)."""
    if isinstance(ex, str):
        ids = tok(ex, return_tensors="pt", truncation=True, max_length=seq_len).input_ids.to(device)
        return ids, ids
    prompt = tok.apply_chat_template([{"role": "user", "content": ex["prompt"]}], tokenize=False,
                                     add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    r_ids = tok(ex["response"] + tok.eos_token, add_special_tokens=False).input_ids
    ids = torch.tensor([(p_ids + r_ids)[:seq_len]], device=device)
    labels = ids.clone()
    labels[0, :min(len(p_ids), seq_len)] = -100
    return ids, labels


def _ids(tok, ex, seq_len, device):
    return _encode(tok, ex, seq_len, device)[0]


@torch.inference_mode()
def perplexity(model, tok, texts, seq_len=512):
    """exp(mean token NLL); for {"prompt","response"} examples only response tokens count."""
    nll, count = 0.0, 0
    for t in texts:
        ids, labels = _encode(tok, t, seq_len, model.device)
        out = model(input_ids=ids, labels=labels, use_cache=False)
        n = int((labels[0, 1:] != -100).sum())
        if n == 0:
            continue
        nll += out.loss.float().item() * n
        count += n
    return math.exp(nll / count)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------ depth
def remove_layers(model, remove):
    remove = set(remove)
    kept = [l for i, l in enumerate(model.model.layers) if i not in remove]
    for new_idx, layer in enumerate(kept):
        layer.self_attn.layer_idx = new_idx
    model.model.layers = torch.nn.ModuleList(kept)
    cfg = model.config
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = [t for i, t in enumerate(cfg.layer_types) if i not in remove]
    cfg.num_hidden_layers = len(kept)
    return model


class _Dropped:
    """Context manager: temporarily run the model without some layers."""

    def __init__(self, model, remove):
        self.model, self.remove = model, set(remove)

    def __enter__(self):
        m, cfg = self.model, self.model.config
        self.layers, self.n, self.types = m.model.layers, cfg.num_hidden_layers, getattr(cfg, "layer_types", None)
        m.model.layers = torch.nn.ModuleList([l for i, l in enumerate(self.layers) if i not in self.remove])
        cfg.num_hidden_layers = len(m.model.layers)
        if self.types:
            cfg.layer_types = [t for i, t in enumerate(self.types) if i not in self.remove]
        return m

    def __exit__(self, *a):
        m, cfg = self.model, self.model.config
        m.model.layers, cfg.num_hidden_layers = self.layers, self.n
        if self.types:
            cfg.layer_types = self.types


@torch.inference_mode()
def block_by_angular_distance(model, tok, texts, n, seq_len=512):
    """Return (best_start, {start: distance}). Keeps layer 0 and the last layer."""
    L = model.config.num_hidden_layers
    sums = {l: 0.0 for l in range(1, L - n)}
    count = 0
    for t in texts:
        hs = model(input_ids=_ids(tok, t, seq_len, model.device), output_hidden_states=True,
                   use_cache=False).hidden_states
        for l in sums:
            cos = torch.nn.functional.cosine_similarity(hs[l][0].float(), hs[l + n][0].float(), dim=-1)
            sums[l] += (torch.arccos(cos.clamp(-1, 1)) / math.pi).sum().item()
        count += hs[0].shape[1]
    dist = {l: s / count for l, s in sums.items()}
    return min(dist, key=dist.get), dist


def greedy_ppl_removal(model, tok, texts, n, seq_len=512, protect=(0,), log=print):
    """Iteratively remove the layer with the smallest ppl increase (re-measured each step)."""
    L = model.config.num_hidden_layers
    removed, trace = [], []
    for step in range(n):
        best, best_ppl = None, float("inf")
        for i in range(L):
            if i in removed or i in protect or i == L - 1:
                continue
            with _Dropped(model, removed + [i]):
                p = perplexity(model, tok, texts, seq_len)
            if p < best_ppl:
                best, best_ppl = i, p
        removed.append(best)
        trace.append({"step": step + 1, "removed": best, "ppl": round(best_ppl, 4)})
        log(f"  greedy step {step + 1}: remove layer {best} -> ppl {best_ppl:.3f}")
    return sorted(removed), trace


@torch.inference_mode()
def replaceme_fold(model, tok, texts, start, n, seq_len=512, ridge=1e-4):
    """ReplaceMe-style linear replacement of layers [start, start+n), folded into layer start-1.

    In layer start-1: h_start = Y + M, where M is its MLP output and Y the residual before the
    MLP add. We fit T minimising ||M T - (h_{start+n} - Y)||^2 (ridge-regularised least
    squares), i.e. the MLP output is re-mapped so that the residual stream lands where the
    removed block would have put it. Then W_down <- T^T W_down. No parameters are added.
    Call this BEFORE remove_layers (it needs the full model).
    """
    assert start >= 1
    prev = model.model.layers[start - 1]
    cap = {}
    hook = prev.mlp.register_forward_hook(lambda m, i, o: cap.__setitem__("M", o))
    H = model.config.hidden_size
    MtM = torch.zeros(H, H, dtype=torch.float64, device=model.device)
    MtR = torch.zeros(H, H, dtype=torch.float64, device=model.device)
    try:
        for t in texts:
            hs = model(input_ids=_ids(tok, t, seq_len, model.device), output_hidden_states=True,
                       use_cache=False).hidden_states
            M = cap["M"][0].double()
            Y = hs[start][0].double() - M
            R = hs[start + n][0].double() - Y
            MtM += M.T @ M
            MtR += M.T @ R
    finally:
        hook.remove()
    lam = ridge * MtM.diagonal().mean()
    T = torch.linalg.solve(MtM + lam * torch.eye(H, dtype=MtM.dtype, device=MtM.device), MtR)
    W = prev.mlp.down_proj.weight
    W.data = (T.T.to(torch.float32) @ W.data.float()).to(W.dtype)
    return T


# ------------------------------------------------------------------ width (MLP neurons)
@torch.inference_mode()
def mlp_neuron_scores(model, tok, texts, seq_len=512):
    """Per layer, per intermediate neuron j (input of down_proj, a = silu(gate x) * up x):
         act_l2[j]   = sqrt(mean_tokens a_j^2)                      (Minitron-style activation)
         wanda[j]    = act_l2[j] * ||W_down[:, j]||_2               (structured Wanda)
    """
    layers = model.model.layers
    I = model.config.intermediate_size
    sq = [torch.zeros(I, dtype=torch.float64, device=model.device) for _ in layers]
    mt = [torch.zeros(I, dtype=torch.float64, device=model.device) for _ in layers]
    count = [0]
    hooks = []
    for li, layer in enumerate(layers):
        def pre(mod, args, li=li):
            a = args[0][0].double()
            sq[li] += (a * a).sum(0)
            mt[li] += a.abs().mean(0) ** 2        # Minitron: (mean over sequence |a|)^2, summed over samples
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(pre))
    try:
        for t in texts:
            ids = _ids(tok, t, seq_len, model.device)
            model(input_ids=ids, use_cache=False)
            count[0] += ids.shape[1]
    finally:
        for h in hooks:
            h.remove()
    out = []
    for li, layer in enumerate(layers):
        act = (sq[li] / count[0]).sqrt().float()
        wnorm = layer.mlp.down_proj.weight.float().norm(dim=0)
        out.append({"act_l2": act, "wanda": act * wnorm, "minitron": mt[li].sqrt().float()})
    return out


@torch.inference_mode()
def compensate_down_proj(model, tok, texts, keep_per_layer, seq_len=512, layers_per_pass=4, ridge=1e-3,
                         gram_dtype=torch.float32):
    """Bias-free least-squares compensation (FASP / SlimGPT-style), done BEFORE slicing.

    For each layer with dense down_proj input a (all I neurons) and kept subset k, find
    W' = argmin ||a_k W'^T - a W^T||^2  =>  W'^T = (A_k^T A_k + lam I)^-1 A_k^T A W^T
    so the kept neurons reproduce the full MLP output as closely as possible.
    Needs the full I x I Gram matrix per layer, so layers are processed a few at a time.
    gram_dtype=torch.float64 accumulates and solves in double precision: needed when a few
    "massive" neurons make the Gram matrix ill-conditioned (Qwen2.5-1.5B), where fp32 rounding
    leaves it with negative eigenvalues and the solve can fail as singular.
    """
    layers = model.model.layers
    for g0 in range(0, len(layers), layers_per_pass):
        group = list(range(g0, min(g0 + layers_per_pass, len(layers))))
        I = model.config.intermediate_size
        gram = {li: torch.zeros(I, I, dtype=gram_dtype, device=model.device) for li in group}
        hooks = []
        for li in group:
            def pre(mod, args, li=li):
                a = args[0][0].to(gram_dtype)
                gram[li] += a.T @ a
            hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(pre))
        try:
            for t in texts:
                model(input_ids=_ids(tok, t, seq_len, model.device), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        for li in group:
            k = keep_per_layer[li].to(model.device).sort().values
            G = gram.pop(li)
            Gkk = G[k][:, k]
            Gkk += ridge * Gkk.diagonal().mean() * torch.eye(len(k), device=G.device)
            W = layers[li].mlp.down_proj.weight                     # [H, I]
            rhs = G[k] @ W.data.to(gram_dtype).T                    # [k, H]
            Wk = torch.linalg.solve(Gkk, rhs).T                     # [H, k]
            newW = W.data.clone()
            newW[:, k] = Wk.to(W.dtype)
            W.data = newW
            del G, Gkk, rhs
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


def prune_mlp_neurons(model, keep_per_layer):
    """keep_per_layer: list (one per layer) of LongTensor neuron indices; all same length."""
    sizes = {len(k) for k in keep_per_layer}
    assert len(sizes) == 1, "uniform width required (Qwen2 config has one intermediate_size)"
    for layer, keep in zip(model.model.layers, keep_per_layer):
        mlp = layer.mlp
        keep = keep.to(mlp.gate_proj.weight.device).sort().values
        for name in ("gate_proj", "up_proj"):
            lin = getattr(mlp, name)
            lin.weight = torch.nn.Parameter(lin.weight.data[keep].clone())
            lin.out_features = len(keep)
        mlp.down_proj.weight = torch.nn.Parameter(mlp.down_proj.weight.data[:, keep].clone())
        mlp.down_proj.in_features = len(keep)
        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = len(keep)
    model.config.intermediate_size = sizes.pop()
    return model


def topk_keep(scores, new_size):
    return [s.topk(new_size).indices for s in scores]
