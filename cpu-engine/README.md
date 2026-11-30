# M1 — full-prefix CPU decode

The decoder uses PyTorch tensor primitives and reads parameters from the pinned model. The comparison uses Transformers eager attention in FP32, batch one and four CPU threads. Fixed input IDs bypass tokenization. The fixture contains the entire next-token logit vector for the last position.

With Python 3.11, CPU PyTorch 2.9.1, Transformers 4.57.6 and NumPy installed, run from this directory:

```sh
hf download Qwen/Qwen3-0.6B config.json model.safetensors --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir qwen-m1
python check_m1.py qwen-m1
```

The runner verifies the checkpoint hash, checks all logits and the greedy token, and regenerates reference-logits.npy and m1-result.json on success. M2 compares incremental cached decoding with this full-prefix implementation.

## M2 — contiguous KV cache

After M1, run `python check_m2.py qwen-m1` from this directory. The check compares the full vocabulary at each of eight greedy steps with both the reference model and full-prefix recomputation. The first call writes the prompt keys and values into a preallocated CPU tensor. Each subsequent call writes one position per layer. Cache storage uses the KV head count before grouped-query expansion.

The runner warms up each path then records three trials per path with alternating order. TTFT includes first-token selection. TPOT averages the following seven steps. Model loading and cache allocation occur outside timing. Logical KV bytes count processed tokens, including the prompt. The final sampled token has not yet been processed.

[M3 quantized 4B benchmark and reproduction steps](m3/README.md)
