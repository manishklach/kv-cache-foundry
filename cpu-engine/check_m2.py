"""Usage: python check_m2.py CHECKPOINT_DIRECTORY (run check_m1.py first)."""
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from transformers import Qwen3ForCausalLM

from decoder import KVCache, forward


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    model = Qwen3ForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float32, attn_implementation="eager").eval()
    cfg, weights = model.config, model.state_dict()
    prompt = torch.tensor([785, 6864, 315, 9822, 374])
    count = 8

    def allocate():
        return KVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, len(prompt) + count,
                       cfg.head_dim, torch.float32)

    cache = allocate()
    prefix = prompt
    tokens, errors = [], []
    for step in range(count):
        expected = model(prefix[None], use_cache=False).logits[0, -1]
        full = forward(prefix, weights, cfg)
        cached = forward(prefix if step == 0 else prefix[-1:], weights, cfg, cache)
        for logits in (full, cached):
            torch.testing.assert_close(logits, expected, atol=2e-4, rtol=1e-5)
            assert logits.argmax() == expected.argmax()
        errors.append(float((cached - full).abs().max()))
        token = cached.argmax().reshape(1)
        tokens.append(int(token))
        prefix = torch.cat((prefix, token))

    def trial(cached):
        kv = allocate() if cached else None
        ids = prompt
        start = perf_counter()
        logits = forward(ids, weights, cfg, kv)
        prefilled = perf_counter()
        token = logits.argmax().reshape(1)
        first = perf_counter()
        for _ in range(count - 1):
            ids = token if cached else torch.cat((ids, token))
            token = forward(ids, weights, cfg, kv).argmax().reshape(1)
        end = perf_counter()
        return dict(cached=cached, prefill_ms=1000*(prefilled-start), ttft_ms=1000*(first-start),
                    tpot_ms=1000*(end-first)/(count-1))

    trial(False)
    trial(True)
    runs = [trial(mode) for mode in (False, True, True, False, False, True)]
    allocated = cache.data.numel() * cache.data.element_size()
    report = dict(prompt_ids=prompt.tolist(), generated_ids=tokens, max_cache_vs_full_errors=errors,
                  logical_kv_bytes=allocated * cache.length // cache.data.shape[3],
                  allocated_kv_bytes=allocated, cpu_threads=4, runs=runs)
    Path("m2-result.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
