"""Full-prefix Qwen3 forward pass. Tensor layout for attention: heads, tokens, width."""
import torch
import torch.nn.functional as F


def normalize(x, weight, epsilon):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + epsilon) * weight


class KVCache:
    """Batch-one append-only storage, allocated for a fixed token capacity."""
    def __init__(self, layers, heads, capacity, width, dtype):
        self.capacity = capacity
        self.data = torch.empty(layers, 2, heads, capacity, width, dtype=dtype)
        self.length = 0

    def append_layer(self, layer, start, k, v):
        end = start + k.shape[1]
        self.data[layer, 0, :, start:end].copy_(k)
        self.data[layer, 1, :, start:end].copy_(v)
        return self.data[layer, :, :, :end].unbind(0)


class PagedKVCache:
    """Batch-one cache with lazily allocated 16-token pages shared across layers."""
    page_size = 16

    def __init__(self, layers, heads, capacity, width, dtype):
        self.capacity = capacity
        self.page_shape = (layers, 2, heads, self.page_size, width)
        self.dtype = dtype
        self.pages = []
        self.length = 0

    def reset(self):
        self.pages.clear()
        self.length = 0

    def append_layer(self, layer, start, k, v):
        end = start + k.shape[1]
        position = start
        while position < end:
            page_id, offset = divmod(position, self.page_size)
            if page_id == len(self.pages):
                self.pages.append(torch.empty(self.page_shape, dtype=self.dtype))
            count = min(end - position, self.page_size - offset)
            src = slice(position - start, position - start + count)
            dst = slice(offset, offset + count)
            page = self.pages[page_id]
            page[layer, 0, :, dst].copy_(k[:, src])
            page[layer, 1, :, dst].copy_(v[:, src])
            position += count

        # Materialize only the valid prefix for the existing dense attention kernel.
        pages = [page[layer, :, :, :min(self.page_size, end - i*self.page_size)]
                 for i, page in enumerate(self.pages) if i*self.page_size < end]
        return torch.cat(pages, dim=2).unbind(0)


def forward(ids, weights, cfg, cache=None, linear=F.linear):
    x = weights["model.embed_tokens.weight"][ids]
    width = cfg.head_dim
    start = cache.length if cache is not None else 0
    end = start + len(ids)
    if cache is not None and end > cache.capacity:
        raise ValueError("KV cache capacity exceeded")
    positions = torch.arange(start, end, dtype=x.dtype)
    frequencies = 1 / cfg.rope_theta ** (torch.arange(0, width, 2) / width)
    angles = torch.outer(positions, frequencies).repeat(1, 2)
    key_positions = cache.prepare(start, end) if hasattr(cache, "prepare") else torch.arange(end)
    mask = key_positions[None, :] > positions[:, None]
    observe = cache.observe if getattr(cache, "uses_history", False) else None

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
            k, v = cache.append_layer(i, start, k, v)
        repeats = cfg.num_attention_heads // cfg.num_key_value_heads
        k = k.repeat_interleave(repeats, dim=0)
        v = v.repeat_interleave(repeats, dim=0)
        scores = (q @ k.transpose(-1, -2)) * width ** -0.5
        probabilities = scores.masked_fill(mask, -torch.inf).softmax(-1)
        if observe is not None:
            observe(probabilities)
        attended = probabilities @ v
        x = x + linear(attended.transpose(0, 1).reshape(len(ids), -1), weight("self_attn.o_proj"))
        h = normalize(x, weight("post_attention_layernorm"), cfg.rms_norm_eps)
        gated = F.silu(linear(h, weight("mlp.gate_proj"))) * linear(h, weight("mlp.up_proj"))
        x = x + linear(gated, weight("mlp.down_proj"))

    if cache is not None:
        if getattr(cache, "policy", None) == "pinned_novelty":
            cache.record_novelty(start, ids)
        cache.length = end
    last = normalize(x[-1], weights["model.norm.weight"], cfg.rms_norm_eps)
    return linear(last, weights["lm_head.weight"])
