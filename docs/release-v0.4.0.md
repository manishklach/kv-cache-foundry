# v0.4.0 — CPU decode, quantized kernels and KV eviction

## What you can reproduce

- **Decoder correctness.** Compare a batch-one Qwen3-0.6B FP32 forward pass against all 151,936 reference logits. Incremental decode matches the reference greedy token at all eight tested steps. On a four-vCPU Sydney i4i.xlarge, the contiguous cache reduced subsequent-token time from 184.4 to 85.3 ms while first-token latency stayed near 141 ms.
- **Quantized CPU kernel.** On Qwen3-4B-Instruct-2507 Q4_0, packed projections accounted for 98.1% of a profiled incremental step. Explicit AVX2/FMA raised median decode throughput from 0.89 to 4.27 tokens/s. Both implementations passed the same-weight reference check. The timing covers three incremental tokens per warmed trial after a five-token prompt.
- **Paging and forced eviction.** Seven paged-versus-contiguous checks through 33 tokens matched exactly on the 4B model. In the crossed-color pilot, full cache answered 4/4 at 27 MiB of KV payload. At 13.5 MiB, protected recency answered 4/4, past attention 3/4, and plain recency 0/4. The early fact was on page zero and the recent fact on page four. These results cover a single 92-token template.
- **GPU and replay work since v0.3.0.** The release also includes the unified C cost model and corrected replay baselines, H100 and AMD MI350X prefix calibration, request-327 probes, a CUDA top-two margin kernel, live vLLM serving profiles and BF16 GEMM backend measurements. The H100 argmax proxy was slower than the stock operation in the profiled trace.

## Reproduction and evidence

Start with the 0.6B decoder instructions, then use the M3 guide for the quantized 4B kernel. The repository includes pinned model revisions, checksums, numerical tolerances, per-trial timings, generated token IDs and eviction logs. Model weights are obtained separately. [CPU quickstart](https://github.com/manishklach/kv-cache-foundry/blob/v0.4.0/cpu-engine/README.md) · [4B build and benchmark](https://github.com/manishklach/kv-cache-foundry/blob/v0.4.0/cpu-engine/m3/README.md) · [Experiment record](https://github.com/manishklach/kv-cache-foundry/blob/v0.4.0/docs/EXPERIMENT.md) · [Raw EC2 results](https://github.com/manishklach/kv-cache-foundry/tree/v0.4.0/cpu-engine/results/sydney-i4i-xlarge)

## Next experiment

Move the fact to a middle page. Protect page zero in both constrained policies and record which fact pages survive at answer time. This tests whether attention history helps choose among the remaining pages. [Changes since v0.3.0](https://github.com/manishklach/kv-cache-foundry/compare/v0.3.0...v0.4.0)
