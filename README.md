# KV Cache Foundry

KV Cache Foundry studies how an inference engine spends time and memory during token generation. The CPU decoder follows Qwen from a reference logit check through incremental KV caching and a quantized C kernel. The GPU experiments cover live vLLM admission and eviction, decode-aware llama.cpp transfers, and C/CUDA benchmarks on NVIDIA and AMD hardware.

**Latest release: v0.5.0.** Six middle-page prompts recovered every correct answer at half the full KV budget when the decoder kept the known fact. On two-shipment prompts, the decoder sometimes retained the requested fact and still gave the wrong color. [Detailed release notes and reproduction commands](docs/release-v0.5.0.md) | [Earlier CPU and GPU milestones](docs/release-v0.4.0.md)

### Illustrated field notes

| Read | What the experiment teaches |
| --- | --- |
| [The missing middle page](docs/blog/missing-middle-page.md) | Follow a fact through the budget sweep and see how a correct guess can hide a failed eviction decision. |
| [Two shipments, one question, and an unexpected blue](docs/blog/two-shipments.md) | Follow the rail/air controls and see how two changed question tokens produced the first 8/8 shipment baseline. |

## CPU decoder on EC2

| Question | Finding on a four-vCPU Sydney i4i.xlarge |
| --- | --- |
| Does the decoder compute the right next token? | Qwen3-0.6B matched all 151,936 reference logits within tolerance on the fixed prompt. |
| What does a KV cache save? | Keeping prior keys and values reduced median subsequent-token time from 184.4 to 85.3 ms. First-token time stayed near 141 ms. |
| Which operation should be optimized first? | Packed Q4_0 matrix-vector products took 98.1% of a profiled Qwen3-4B decode step. An AVX2/FMA kernel increased median throughput from 0.89 to 4.27 tokens/s on the same quantized weights. |

Both timing experiments used batch one and a five-token prompt. The 0.6B comparison timed seven subsequent tokens per trial and the 4B comparison timed three. Both used three warmed trials per implementation. The 4B decoder also passed seven contiguous-versus-paged logit comparisons through 33 tokens. At half the full page budget, a two-prompt color-recall pilot scored 2/2 for full cache, 0/2 for recency and 1/2 for past attention. A follow-up crossed the two colors and positions. Keeping the opening page plus recent pages scored 4/4 at the same half budget, versus 3/4 for past attention and 0/4 for plain recency. [Run the decoder](cpu-engine/README.md) · [Measurements](docs/EXPERIMENT.md) · [M4 experiment plan](docs/cpu-cache-pressure.md)

### Cache pressure and recall

Each 16-token page costs 4.5 MiB of KV payload. Six slots hold a 92-token prompt in 27 MiB. At three slots, protecting the opening page and admitting the current page leaves one slot for middle context. Each run records which page survived and whether the first alphabetic word of the four generated tokens matched the requested color.

In the post-release middle-page test, full cache answered 6/6. Both half-budget policies evicted the fact on every prompt. Protected past attention answered blue six times, scoring 2/6; protected recency scored 1/6. [Per-prompt answers and resident pages](docs/EXPERIMENT.md#middle-page-recall-after-v040)

In the [middle-page budget sweep](docs/EXPERIMENT.md#middle-page-budget-sweep-and-known-fact-diagnostic), both policies first reached 6/6 at five slots. Explicitly retaining the known fact page recovered 6/6 at the original three-slot budget.

A [three-slot token-novelty test](docs/EXPERIMENT.md#selecting-a-middle-page-from-observed-token-novelty) initially kept the fact over filler on the original prompts, then evicted it when the question page scored higher. Final fact retention was 0/12 across original and distractor cases.

Using the [observed question prefix](docs/EXPERIMENT.md#question-aware-eviction-from-an-observed-prefix) to rank eligible pages restored three-slot recall on 4/4 fresh prompts sharing words with the fact. A paraphrase with no shared content words scored 0/4.

On those same four paraphrase cases, [semantic scoring with frozen Qwen input embeddings](docs/EXPERIMENT.md#semantic-eviction-on-the-same-marked-question-prefix) retained the fact page and answered correctly in 4/4 at three slots. Exact-word matching reproduced 0/4.

With [two plausible shipment facts](docs/EXPERIMENT.md#two-competing-shipments-at-three-slots), semantic eviction kept the requested page in 6/8 prompts and produced the correct first word in 2/8. Full cache answered 4/8. A [follow-up with the question cue repeated on the final page](docs/EXPERIMENT.md#shipment-recall-with-a-resident-question-cue) scored 4/8 with full cache under both wordings, below the threshold for testing eviction. [Matching the shipment words exactly](docs/EXPERIMENT.md#exact-shipment-words-with-full-cache) raised full-cache completion accuracy to 8/8. Direct questions remained at 4/8.

On the [exact-word three-slot comparison](docs/EXPERIMENT.md#three-slot-exact-word-shipment-recall), semantic selection kept the requested page and answered 8/8, matching both full cache and deliberate retention at half the full KV payload. [Simple word overlap](docs/EXPERIMENT.md#exact-word-overlap-on-competing-shipments) also retained and answered 8/8, reproducing every semantic eviction and generated token.

## Unified cost model prototype

The first CPU-only pieces of the proposed unified decision engine are in [`foundry/`](foundry/README.md). The C11 model provides per-GPU, per-prefix EWMA estimates and a conservative reload-versus-recompute scorer; a separate synthetic replay compares true LRU, an explicitly privileged oracle reuse-rank comparator, and slack-priced admission with LRU eviction. These are not calibrated end-to-end, are not integrated into vLLM, and do not establish a serving speedup. The replay uses synthetic reuse hints and modeled latency costs; historical trace ingestion and uncertainty estimates remain next. New Foundry decision logic and tooling are C11; historical experiments remain in their original languages. The request-327 anomaly is grounded against archived traces and has isolated L4 and controlled-pair H100 probes; see [`docs/327-probe-plan.md`](docs/327-probe-plan.md).

| Experiment | Validation | Change | Result |
| --- | --- | --- | --- |
| [Prompt order](#h200-prompt-order) | H200 SXM | Put the shared manual before the question and enable prefix caching | 33.3% lower median time to first token with the manual first |
| [Adaptive cache admission](#h100-adaptive-cache-admission) | H100 SXM | Patch vLLM's KV cache manager to switch admission rules using recent missed-token counts | 8.8% fewer uncached prompt tokens and 6.2% lower median time to first token |
| [Cost-ranked block eviction](#h100-cost-ranked-block-eviction) | H100 SXM | Rank free KV blocks in C using estimated rebuild time and age | 3.0–5.0% fewer uncached tokens and 1.8–5.5% higher request throughput across two orders |
| [Reload versus recompute](#h200-reload-versus-recompute) | H200 SXM | Select the cheaper path using prefix length and copy backlog | 19.2% lower summed time than always reloading across the held-out synthetic grid |
| [Decode-aware KV reload](#decode-aware-kv-reload-prototype) | H200 SXM | Pace KV writes using live decode latency and allow prefix recomputation | Higher p95 first-token latency in all six settings. All 648 requests matched the reference tokens. |
| [Deadline-aware KV prefetch](#deadline-aware-kv-prefetch) | RTX PRO 6000 Blackwell | Overlap per-layer KV copies with attention and compare FIFO against deadline ordering | Layer prefetch cut median latency by about 18% for both prefix lengths. All three policies met 27/72 targets. |
| [GPU top-two margin gate](#output-stability-and-h100-margin-gate-kernel) | H100 80GB HBM3 | Hierarchical top-two and greedy-argmax proxy reductions over 151,936 logits, plus a live vLLM sampler profile | Standalone argmax proxy was slower than stock `aten::argmax` in the profiled serving trace; no-go for direct integration. Kernel-only results are documented separately; no end-to-end inference gain claimed. |

## Benchmark hardware and provenance

The GPU experiments used Runpod H100 SXM, H200 SXM, RTX PRO 6000 Blackwell Server Edition, and AMD MI350X instances. The saved records include exact GPU names, memory totals, driver versions, and sampled PCIe link states for some runs; other archives preserve only the selected GPU class or vLLM's memory report. The [hardware inventory](docs/hardware-inventory.md) lists the hardware and software metadata by experiment and marks fields the historical artifacts do not establish. In particular, the H100 admission and eviction archives do not contain a saved `nvidia-smi` record, so their original driver and CUDA versions are unknown. The [AMD MI350X calibration](foundry/results/amd-mi350x-prefix-calibration.md) records its ROCm environment and explicitly marks the CPU and data center details not returned by Runpod.

## Deadline-aware KV prefetch

The CUDA benchmark compares full restore, FIFO layer prefetch, and deadline ordering on the same synthetic attention workload. On the RTX PRO 6000 Blackwell, FIFO prefetch reduced median completion latency from 53.98 to 44.51 ms at 512 tokens and from 52.01 to 42.44 ms at 4,096 tokens. Deadline ordering reached 44.12 ms and 42.41 ms, respectively. All three policies met the same 27 of 72 request targets, and all 216 requests passed bitwise attention checks. The initial H200 run used a build with a CUDA error-checking bug and is recorded as preliminary. [Benchmark code, results, and reproduction](experiments/deadline-kv-prefetch/README.md)

## H200 reload versus recompute

Restoring a short prefix from host memory can cost more than rebuilding it when the GPU copy queue is busy. The C benchmark injected a serial host-to-device copy backlog. Recompute first won at 1 GiB for 128 tokens and at 2 GiB for 512 tokens. Reload still won at the largest tested backlog, 4 GiB, for 2,048 and 4,096 tokens. On 224 held-out pairs, a calibrated selector reduced summed time from 6,005.96 ms to 4,850.48 ms. The benchmark isolates the two paths and assumes prefill can proceed independently of the copy backlog. [Methodology, raw results, and reproduction](experiments/reload-vs-recompute/README.md)

## Decode-aware KV reload prototype

A C controller and C++ llama.cpp patch pace actual host-to-device KV restore batches using the latency of a concurrent decoder. The runner also chooses when to rebuild the cached prefix. It compares stock restore, a fixed batch size, and the adaptive policy with a generated-token check. On the H200, adaptive reload raised background p95 first-token latency in all six settings. At 4,096 tokens with a 2 ms target, foreground p95 inter-token latency improved from 4.90 to 4.77 ms while background p95 first-token latency rose from 17.17 to 699.88 ms. Fixed 4 MiB batches tracked stock closely. All 648 requests matched all eight greedy reference tokens. [Results, figure, and raw logs](experiments/decode-aware-reload/h200-results.md) · [Implementation and reproduction](experiments/decode-aware-reload/README.md)

## H200 output mismatch replay

The focused audit revisited five requests from the H100 admission and eviction traces on one H200 with vLLM 0.32.0. All 40 uncached observations matched the cache-disabled output. Twelve of 20 full-prefix hits changed the greedy token, including six under stock LRU. Request 858 returned token 198 on misses and token 84 on hits under both LRU and cost-ranked eviction. The top two reported log probabilities tied in each warm run. The results support sensitivity to near-tied scores when reusing cached KV. The isolated probes leave behavior under the original eviction pressure open. [Results and reproduction](experiments/adaptive-admission/README.md#focused-h200-replay) · [Raw observations and logs](experiments/adaptive-admission/results/h200-output-audit/)

## L4 probe of request 327

The first focused L4 probe replayed the exact token-ID prompt for request 327 from the concurrent eviction trace. Six isolated calls (two cold cache salts and four repeats) all selected token ID 220. In all six, token IDs 220 and 287 had identical top log probabilities (`-5.622137`), supporting a near-tie as a plausible explanation for the historical output variation. No token flip occurred in this L4 run. The response usage did not expose per-request cached-token counts; the vLLM aggregate prefix-cache hit rate was 66.7% after the six calls.

This is a diagnostic lead, not a reproduction of the H100 anomaly: the run used an L4 and vLLM 0.33.0, while the historical eviction trials used H100 and vLLM 0.32.0. See [the focused results and exact hardware record](experiments/adaptive-admission/results/l4-probe-327/README.md) and [the staged probe plan](docs/327-probe-plan.md).

## H100 request-327 controlled-pair probe

The November 15 follow-up used one Runpod H100 SXM with vLLM 0.32.0 and the exact seed-0 request-327 token prompt. The cold request returned token 220 with zero cached tokens; its top two candidates, 220 and 287, were tied at `-5.616711`. The same-prefix request-335 control returned token 8 with 4,096 cached tokens. In six controlled concurrent pairs with trace neighbor 326, request 327 returned token 220 every time, again with a top-two tie. The run therefore confirms the near-tie on the historical H100 runtime but does not reproduce the one historical token-287 result or identify its exact batch cause. It changes no inference algorithm and makes no speedup claim. See [the full method, raw observations, logs, and hardware record](experiments/adaptive-admission/results/h100-probe-327/README.md).

Hardware record: H100 SXM 80GB HBM3 in US-NE-1 Secure Cloud; Intel Xeon Platinum 8470 host, 26 vCPU, 251 GB RAM; driver 595.91.07; CUDA 13.2; Qwen3-4B-Instruct-2507; `vllm/vllm-openai:v0.32.0`. The Pod ran 11m19s and was stopped; estimated cost from displayed rates was $0.83. Full telemetry and the estimate method are in the [probe metadata](experiments/adaptive-admission/results/h100-probe-327/metadata.json) and [hardware inventory](docs/hardware-inventory.md).

The diagram and result README show the cold request, verified warm control, and six concurrent-pair checks. The raw JSONL, server log, and Runpod/vLLM metadata provide the evidence record.

## Output stability and H100 margin-gate kernel

### Decode GEMM backend A/B on H100

We traced the observed `nvjet_sm90_tst_*_splitK` family to cuBLAS split-K small-M decode GEMMs, then tested vLLM 0.32's `linear_backend=auto` versus forced `cutlass` on the same BF16 Qwen3-4B serving setup. The CUTLASS setting did not replace the cuBLAS/NVJet kernels; vLLM 0.32's CUTLASS registry covers quantized linear kernels, while this model's weights were BF16. After excluding the same first-wave startup spike from every arm, CUTLASS showed no gain: combined decode output throughput was 1.60% lower and median request latency 1.94% higher across two blocks per setting. Outputs matched exactly. This is a useful rejection of the generic backend-switch idea for this workload, not evidence that cuBLAS is optimal. See the [full result and limitations](experiments/output-stability/gpu-margin-gate/results/h100-linear-backend-ab-2026-11-17.md), [C request harness](experiments/output-stability/gpu-margin-gate/linear_backend_ab.c), and [raw per-request CSVs](experiments/output-stability/gpu-margin-gate/results/linear-backend-auto-a-2026-11-17.csv). The temporary Pod was terminated and verified absent.

### CUDA-graph serving profile follow-up

A short Nsight Systems capture on a graph-enabled Runpod H100 served 32 concurrent requests successfully. CUDA graphs were active (`FULL_AND_PIECEWISE`). The top three `nvjet_sm90_tst_*` kernel families accounted for 68.4% of aggregate GPU kernel duration, with a FlashAttention forward kernel at 8.3%. This confirms that the graph-enabled serving path is dominated by a small set of GPU kernel families, but the trace did not map them to PyTorch operators; it does **not** independently confirm that the eager profile's 75.35% `aten::mm` share persists. No optimization or speedup is claimed. The full setup, measurements, and limitations are in the [graph-enabled H100 Nsight report](experiments/output-stability/gpu-margin-gate/results/h100-vllm-graph-nsys-profile-2026-11-17.md). Hardware details and Pod cleanup are in the [hardware inventory](docs/hardware-inventory.md).

The next beyond-KV investigation is to measure the throughput/output-stability frontier under different batch sizes, then ask whether a frozen first-token margin threshold can identify a small set of requests for extra verification. This is an evaluation direction, not a new-algorithm claim: batch-invariant inference and margin-triggered verification already have prior art. Request 327 motivates the measurement because its H100 top two tokens tied at zero margin, although the controlled pairs did not reproduce the old output flip.

The throughput/output-stability frontier itself still has only the C11 TSV analyzer and pre-registered workload plan; it does not yet report a controlled vLLM throughput or output-flip comparison. Client-side request concurrency will be reported as a proxy unless actual engine batch membership is recorded. The H100 GPU margin-gate microbenchmark measured 6.4×–7.9× lower latency for hierarchical argmax than a single-CTA CUDA proxy, but a subsequent live vLLM profile measured stock `aten::argmax` at 4.495 µs/call and 0.10% of profiler-reported CUDA time. The same profile attributed 75.35% to aggregate `aten::mm` work, suggesting model matrix operations are a more meaningful profiling target than standalone argmax. The argmax proxy is faster than the deliberately weak single-CTA reference but slower than stock vLLM's operation; no vLLM kernel integration or serving speedup is claimed. All top-two outputs matched the CPU oracle, including a forced exact tie resolved consistently as token 220 over 287. See the [frontier plan and C analyzer](experiments/output-stability/README.md), the [GPU kernel benchmark and serving-path profile](experiments/output-stability/gpu-margin-gate/README.md), and the [exact H100 hardware record](docs/hardware-inventory.md).

## Next optimization plan: deadline-coupled KV value controller

The next experiment should join the repo's separate admission, eviction, restore/recompute, and prefetch work in one C decision core. Score each action with measured critical-path milliseconds, GPU-memory opportunity cost, and the request's remaining SLO slack. The exploratory idea is **slack-priced residency**: value cached blocks by how much latency slack their next reuse can recover, and charge prefetch for queue delay and decode interference.

This is a systems hypothesis, not a uniqueness claim. Agent-aware eviction/prefetch and non-prefix RAG chunk reuse already have active prior art. The first C scorer and toy replay exist, but slack-priced admission failed the pre-GPU gate: its toy objective improved 1.72% against true LRU while modeled deadline misses regressed 6.38%, and it trailed a future-informed oracle comparator. The replay does not use historical traces or measured GPU costs. We will first freeze a historical trace format and validate on held-out traces. No Runpod GPU run is justified until that CPU gate passes. See the [staged plan and corrected replay result](docs/next-optimization-plan.md) · [replay report](foundry/results/cpu-replay-2026-11-15.md).

## H100 prefix-cache cost calibration

A short real-GPU calibration used one Runpod H100 SXM in US-NE-1 with vLLM 0.32.0 and Qwen3-4B-Instruct-2507. The C-only client checked cold and exact-prefix warm requests at 512, 1,024, 2,048, and 4,096 shared tokens. Prefix-cache accounting was correct in all 16 measured requests: cold requests had zero cached tokens and warm requests had full-prefix hits. TTFT was noisy with only two observations per condition; warm mean TTFT improved only at 1,024 and 2,048 tokens, and was slower at 512 and 4,096. Treat this as cache-path and client validation, **not an inference optimization or a speedup claim**. The complete hardware/software record, methodology, results, caveats, and raw CSV are in [`foundry/results/h100-sxm-prefix-calibration.md`](foundry/results/h100-sxm-prefix-calibration.md) and [`foundry/results/h100_sxm_prefix_calibration.csv`](foundry/results/h100_sxm_prefix_calibration.csv). The C client is [`foundry/gpu_calibrate.c`](foundry/gpu_calibrate.c).

## AMD MI350X prefix-cache calibration

A short Runpod AMD MI350X run served the same Qwen3-4B-Instruct-2507 workload using vLLM 0.34.0+rocm100. The existing C11 client verified 8/8 cold misses and 8/8 full-prefix warm hits at 512, 1,024, 2,048, and 4,096 tokens. With only two observations per condition, warm mean TTFT was lower at every size, but this is a calibration result rather than an optimization claim. It is not a direct H100 comparison: the AMD client ran locally over loopback and used a newer vLLM build. See the [hardware record, methodology, caveats, and raw measurements](foundry/results/amd-mi350x-prefix-calibration.md) and [`foundry/results/amd-mi350x-prefix-calibration.csv`](foundry/results/amd-mi350x-prefix-calibration.csv).

## H100 cost-ranked block eviction

A live vLLM block allocator patch calls a C ranking function when a new allocation would reuse cached blocks. It ranks uncached blocks first, then ranks cached blocks by age plus estimated rebuild time per token. Rebuild costs come from cold versus full-hit latency measurements on the earlier H100 run. The policy applies [GreedyDual-Size](https://www.usenix.org/legacy/publications/library/proceedings/usits97/full_papers/cao/cao_html/cao.html) to individual KV blocks.

The live benchmark ran LRU, adaptive admission, and cost-ranked eviction in forward and reverse order. Each trial served the same 512 requests at concurrency four and had 32,800 tokens of reported KV cache capacity.

| Cost-ranked eviction vs. LRU | Forward | Reverse |
| --- | ---: | ---: |
| Uncached prompt tokens | 633,056 → 614,208 | 631,168 → 599,808 |
| Requests per second | 34.54 → 36.43 | 35.28 → 35.92 |
| p95 time to first token | 206.18 → 199.89 ms | 196.55 → 203.14 ms |

Throughput improved in both trials. The p95 result changed direction. Output agreement with the first LRU trial was 507/512 and 506/512 for cost-ranked eviction, and 507/512 for the second LRU trial. The cause of these differences remains unresolved.

The whole-prefix replay separately tests the same cost model at three cache sizes across 20 synthetic traces. It also verifies that the C implementation agrees with the Python reference on every replay decision. [Reproduction steps and all six trials](experiments/adaptive-admission/README.md#concurrent-cost-ranked-block-eviction) · [Live traces and logs](experiments/adaptive-admission/cost-eviction-live-results.tar.gz) · [Replay data](experiments/adaptive-admission/cost-replay.csv)

## H100 adaptive cache admission

When many prompts use a prefix only once, admitting every prefix can evict useful KV blocks. Waiting until a prefix appears twice protects recurring prefixes, but it can also miss the only opportunity for reuse in traffic where each prefix appears exactly twice.

The engine change is in vLLM's KV cache manager. It gates insertion of newly computed blocks into the reusable cache. Two metadata-only shadow caches estimate how many prompt tokens would miss under first-hit and second-hit admission. Every 32 benchmark requests, the patch picks the rule with fewer missed tokens for the next window, keeping the current rule on ties. It uses only prior requests. A 4,096-token miss therefore counts eight times as much as a 512-token miss. vLLM continues to handle GPU block allocation, cache lookup, and LRU eviction.

Adaptive caching and reuse-based admission have precedents. The contribution here is a reproducible vLLM patch that selects between two admission rules using token-weighted misses, together with a GPU replay that shows where it helps and where it costs more. [ARC prior work](https://www.usenix.org/conference/fast-03/arc-self-tuning-low-overhead-replacement-cache) · [vLLM prefix caching design](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/)

The H100 served 1,024 sequential requests per mode, using 32-token blocks and 32,800 tokens of reported KV cache capacity in both runs. The synthetic workload alternates recurring prefixes mixed with one-off traffic and groups of prefixes that appear exactly twice. Each request generates one token.

| H100 metric | Standard admission | Adaptive admission |
| --- | ---: | ---: |
| Uncached prompt tokens | 1,243,936 | 1,134,688 |
| Median time to first token | 36.12 ms | 33.90 ms |
| p95 time to first token | 76.44 ms | 76.64 ms |
| Median time to first token in one-off traffic phases | 36.04 ms | 29.52 ms |
| Median time to first token in paired traffic phases | 36.12 ms | 37.44 ms |

The generated token matched on 1,020 of 1,024 requests. The four differences are unresolved. The run used eager execution, one synthetic trace, a fixed run order, and no request concurrency. The latency figures describe that replay. The separate 20-seed simulation found fewer recomputed tokens at 16,384 and 32,768 tokens of cache capacity and more at 65,536 tokens.

Run `bash experiments/adaptive-admission/run_gpu.sh` on a compatible Linux NVIDIA GPU host with Python 3.12, Bash, and curl. The experiment directory includes the patch, workload generator, runner, simulation, and raw GPU traces with server logs. [Methodology and reproduction](experiments/adaptive-admission/README.md) · [H100 results archive](experiments/adaptive-admission/kv-admission-gpu-results.tar.gz)

## H200 prompt order

Putting a shared manual before the question let vLLM reuse a median of **3,888 prompt tokens** and reduced median time to first token from **72.4 ms to 48.3 ms** (33%) for that prompt layout. The manual-first layout scored **47/51** with caching both off and on. The question-first layout scored **51/51** in both modes.

### Results

| Prompt layout | Prefix cache | Median TTFT | p95 TTFT | Median cached tokens | Exact match |
| --- | --- | ---: | ---: | ---: | ---: |
| Question first | Off | 72.3 ms | 74.0 ms | 0 | 51/51 |
| Manual first | Off | 72.4 ms | 73.3 ms | 0 | 47/51 |
| Question first | On | 73.4 ms | 74.5 ms | 32 | 51/51 |
| Manual first | On | **48.3 ms** | **53.4 ms** | **3,888** | 47/51 |

TTFT measures the time from starting the local HTTP request to receiving the first nonempty streamed text. The latency and cache columns use 50 requests per row after the first workload request. Accuracy uses all 51. The requests were sequential and used one synthetic manual of roughly 3,900 prompt tokens. These measurements describe one run per condition.

With caching on, the manual-first layout was about 34% faster at the median than question-first, with four fewer exact matches. The cache-off results show that the accuracy difference also occurred without prefix reuse. See the [results analysis](docs/results.md) for the individual misses and what the benchmark can establish.

### Reproduce

The recorded run used one NVIDIA H200 SXM on Runpod, Qwen3-4B-Instruct-2507, and vLLM 0.32.0. On a Linux GPU machine with a compatible NVIDIA driver, Python 3.12, Bash, and curl, run:

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
bash run_on_pod.sh
```

The runner installs vLLM, starts a loopback-only server for each cache mode, and writes two JSONL result files plus the server logs. Follow the [reproduction guide](docs/reproduce.md) for deployment settings, output checks, and the install workaround used on Runpod.

### H200 files

- [Benchmark client](benchmark.py) and [GPU runner](run_on_pod.sh)
- [Experimental design and metrics](docs/methodology.md)
- [Reproduction guide](docs/reproduce.md)
- [Results, accuracy misses, and limitations](docs/results.md)
- Raw requests and measurements with caching [off](data/results-off.jsonl) and [on](data/results-on.jsonl)
- [Original results archive](h200-prefix-results.tar.gz) with raw measurements, both vLLM logs, and the runner log

## License

Foundry's original work is available under [Apache 2.0](LICENSE). The llama.cpp patch includes upstream context under the [llama.cpp MIT license](experiments/decode-aware-reload/LICENSE.llama.cpp). Upstream dependencies and downloaded model weights carry their own licenses.
