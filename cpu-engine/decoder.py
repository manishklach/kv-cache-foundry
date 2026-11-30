"""Full-prefix Qwen3 forward pass. Tensor layout for attention: heads, tokens, width."""
import torch
import torch.nn.functional as F


def normalize(x, weight, epsilon):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + epsilon) * weight


class KVCache:
    """Batch-one append-only storage, allocated for a fixed token capacity."""
    def __init__(self, layers, heads, capacity, width, dtype):
        self.data = torch.empty(layers, 2, heads, capacity, width, dtype=dtype)
        self.length = 0


def forward(ids, weights, cfg, cache=None, linear=F.linear):
    x = weights["model.embed_tokens.weight"][ids]
    width = cfg.head_dim
    start = cache.length if cache is not None else 0
    end = start + len(ids)
    if cache is not None and end > cache.data.shape[3]:
        raise ValueError("KV cache capacity exceeded")
    positions = torch.arange(start, end, dtype=x.dtype)
    frequencies = 1 / cfg.rope_theta ** (torch.arange(0, width, 2) / width)
    angles = torch.outer(positions, frequencies).repeat(1, 2)
    mask = torch.arange(end)[None, :] > positions[:, None]

    def rotate(t):
        a, b = t.chunk(2, dim=-1)
        return t * angles.cos() + torch.cat((-b, a), dim=-1) * angles.sin()

    for i in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{i}."

        def weight(name):
            return weights[prefix + name + ".weight"]

        def project(name):
            return linear(h, weight("self_attn." + name)).reshape(len(ids), -1, width).transpose(0, 1)

        h = normalize(x, weight("input_layernorm"), cfg.rms_norm_eps)
        q = rotate(normalize(project("q_proj"), weight("self_attn.q_norm"), cfg.rms_norm_eps))
        k = rotate(normalize(project("k_proj"), weight("self_attn.k_norm"), cfg.rms_norm_eps))
        v = project("v_proj")
        if cache is not None:
            cache.data[i, 0, :, start:end].copy_(k)
            cache.data[i, 1, :, start:end].copy_(v)
            k, v = cache.data[i, :, :, :end].unbind(0)
        repeats = cfg.num_attention_heads // cfg.num_key_value_heads
        k = k.repeat_interleave(repeats, dim=0)
        v = v.repeat_interleave(repeats, dim=0)
        scores = (q @ k.transpose(-1, -2)) * width ** -0.5
        attended = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v
        x = x + linear(attended.transpose(0, 1).reshape(len(ids), -1), weight("self_attn.o_proj"))
        h = normalize(x, weight("post_attention_layernorm"), cfg.rms_norm_eps)
        gated = F.silu(linear(h, weight("mlp.gate_proj"))) * linear(h, weight("mlp.up_proj"))
        x = x + linear(gated, weight("mlp.down_proj"))

    if cache is not None:
        cache.length = end
    last = normalize(x[-1], weights["model.norm.weight"], cfg.rms_norm_eps)
    return linear(last, weights["lm_head.weight"])
