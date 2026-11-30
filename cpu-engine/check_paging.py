"""Paged vs contiguous boundary checks. Supply a local Qwen3-0.6B checkpoint."""
import json
import sys

import torch
from transformers import Qwen3ForCausalLM

from decoder import KVCache, PagedKVCache, forward


@torch.inference_mode()
def check(cfg, weights, linear):
    shape = (cfg.num_hidden_layers, cfg.num_key_value_heads, 33, cfg.head_dim, torch.float32)
    paged = PagedKVCache(*shape)
    ids = torch.tensor(([785, 6864, 315, 9822, 374] * 7)[:33])
    results = []
    for chunks in ([15, 1, 1, 16], [17, 16], [33]):
        paged.reset()
        assert not paged.pages and paged.length == 0
        contiguous = KVCache(*shape)
        for count in chunks:
            start = contiguous.length
            part = ids[start:start + count]
            expected = forward(part, weights, cfg, contiguous, linear)
            actual = forward(part, weights, cfg, paged, linear)
            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.0001)
            assert actual.argmax() == expected.argmax()
            assert paged.length == contiguous.length == start + count
            assert len(paged.pages) == (paged.length + 15) // 16
            results.append(dict(start=start, end=paged.length, pages=len(paged.pages),
                                kv_payload_bytes=sum(p.numel()*p.element_size() for p in paged.pages),
                                greedy=int(actual.argmax()), max_error=float((expected-actual).abs().max())))
    try:
        forward(ids[:1], weights, cfg, paged, linear)
    except ValueError as exc:
        assert str(exc) == "KV cache capacity exceeded"
    else:
        raise AssertionError("Expected capacity check")
    assert paged.length == 33 and len(paged.pages) == 3
    return results


if __name__ == "__main__":
    torch.set_num_threads(4)
    model = Qwen3ForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float32).eval()
    print(json.dumps(check(model.config, model.state_dict(), torch.nn.functional.linear), indent=2))
