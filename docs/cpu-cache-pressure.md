# M4 — KV cache under memory pressure

M1–M3 established a correct contiguous cache and measured short-context CPU decode. M4 asks how much memory a paged decoder can save before eviction changes its answers. Keep the pinned Qwen3-4B-Instruct-2507 Q4_0 model, FP32 KV, optimized kernel, batch size and thread count fixed. [M1–M3 measurements](EXPERIMENT.md)

1. **Implement 16-token pages and verify full-cache parity.** Compare paged and contiguous logits on identical token prefixes before, at and after a page boundary. Include a partially filled final page and a request reset. Reuse the M3 tolerances and require the same greedy IDs. Save maximum errors and peak allocated bytes.
2. **Force eviction at a 50% KV budget.** Compare a full-cache control, a recent-token window and eviction by decayed past attention. Freeze the prompt IDs, budget definition, score decay, protected blocks and tie handling before comparison. Give both constrained policies the same cap and access to the same historical information. Log each eviction and its resident bytes. If a workload never evicts, increase its context before comparing policies.
3. **Measure the trade-off.** Include prompts that require retrieving an early fact and prompts answerable from recent text. Use identical prefixes for logit comparisons and independent greedy continuations for answer scoring. Record correct answers and totals, peak cache bytes including page metadata, first-token time and subsequent-token time. Time warmed trials with diagnostic logging disabled. Account separately for attention statistics collected by the past-attention policy.

M4 is complete when paged parity passes, both constrained policies demonstrably evict, and the report explains how quality, memory and timing changed at the same cap. A recent-token policy winning is a valid result. The optional predictor and NVMe studies follow this milestone.

## Reproduce the page-boundary check

From `cpu-engine/`, run `python check_paging.py qwen-m1` on the M1 checkpoint. For the M3 model, prepare the pinned GGUF and build the optimized kernel using the [M3 instructions](../cpu-engine/m3/README.md). Then run `OMP_NUM_THREADS=4 python check_paging_4b.py` from `cpu-engine/m3/`.

Both checks feed the same fixed IDs to contiguous and paged caches. The first append sequence ends at 15, 16, 17 and 33 tokens. After reset, the next sequence starts with a 17-token prefill. A final fresh prefill spans three pages in one call. Each comparison checks the entire last-position logit vector, greedy ID, logical length and page count. An extra append at the 33-token capacity must fail without changing the cache length or page count.

The recorded byte count measures resident page tensors. For FP32 Qwen3-4B, each page occupies 4.5 MiB (36 layers × 2 tensors × 8 KV heads × 16 tokens × 128 values × 4 bytes). Dense attention currently gathers valid page slices into a temporary layer tensor. Future memory-pressure runs must also account for this workspace and page metadata when reporting peak usage.
