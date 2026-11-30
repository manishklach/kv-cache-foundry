# CPU decoder experiment — 2026-11-30

M1 and M2 passed on a Sydney i4i.xlarge (ap-southeast-2a), instance i-0a7508ebf2f939ef6, Ubuntu AMI ami-0c66e65aa653719c5. The runner used four CPU threads and the pinned FP32 Qwen3-0.6B reference. Run metadata and individual timings are in cpu-engine/results/sydney-i4i-xlarge/.

We expected both paths to perform the same prompt work, followed by less work per token for the cached decoder. With five prompt tokens and eight greedy output tokens, median TTFT was 141.16 ms for full recomputation and 140.87 ms with caching. Median time per subsequent token was 184.38 ms and 85.29 ms respectively across three warmed trials per path. Both paths matched the reference greedy token and full logit tolerance at each step. The cached path retains prior K/V projections and processes only the newly appended token through the layers. The experiment measures the combined saving from avoiding full-prefix recomputation. Longer prompts, other models and quantized inference require separate measurements.

At the final comparison 12 processed positions occupied 2,752,512 bytes in a 2,981,888-byte buffer sized for 13 positions. One generated token was still awaiting its own forward pass. AWS quoted USD 0.411 per instance-hour for Linux on demand. Final billed cost is unverified until an invoice or billing record confirms it.

AWS confirmed instance termination. The temporary diagnostic security group was deleted.

## M3 — quantify and optimize Q4_0 decode

On 2026-11-30 a Sydney i4i.xlarge (i-04792240ca7249b79, ap-southeast-2a) ran Qwen3-4B-Instruct-2507 with FP32 activations and KV cache. Source shard checksums matched the pinned HF revision. Our GGUF uses HF parameter names and stores 2,263,342,464 bytes. The CPU was an Intel Xeon Platinum 8375C with two physical cores and four threads. Both runs used four threads, Ubuntu GCC 13.3.0, Linux 7.0.0-1018-aws, gguf 0.17.1, CPU PyTorch 2.9.1 and Transformers 4.57.6.

The initial baseline profile put 1,104.31 ms of a 1,125.68 ms incremental step inside packed Q4_0 linear operations. MLP gate, up and down projections together used 733.98 ms. We chose the common block dot product and vectorized nibble unpacking, activation multiplication and accumulation with AVX2/FMA. The scalar-source and intrinsic builds shared the same GCC flags, thread count, row scheduling, checkpoint and input. Both passed the independent same-weight eager reference at each of four greedy steps across all 151,936 logits.

| Comparison | Scalar-source baseline | Explicit AVX2/FMA |
|---|---:|---:|
| Sum of projection call times in one instrumented incremental step | 1,105.48 ms | 210.88 ms |
| Median incremental ms/token across three uninstrumented trials | 1,125.86 | 234.31 |
| Median incremental tokens/s | 0.888 | 4.268 |
| Maximum absolute logit difference from eager reference | 0.00002003 | 0.00002050 |

Each trial used five prompt tokens and three timed incremental tokens. This yields a 4.81× end-to-end decode speedup and 5.24× projection speedup in this short batch-one workload. This comparison establishes parity with the quantized weights. Quantization quality against the original BF16 model and performance at long context require separate measurements.

Reproduction instructions are in cpu-engine/m3/README.md. Raw initial and paired profiles, per-trial times, tolerances, token IDs and GGUF hash are in cpu-engine/results/sydney-i4i-xlarge/m3/. Final billed cost is unverified until an invoice or billing record confirms it.

AWS confirmed M3 instance termination and deletion of the temporary security group.
