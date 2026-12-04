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

## M4 — full-cache page parity

On 2026-11-30, seven comparisons spanning 15–33 tokens passed on Qwen3-4B-Instruct-2507 Q4_0 on a Sydney i4i.xlarge. The runner verified the packed GGUF checksum from M3 and used the same AVX2 kernel and four CPU threads. All greedy IDs matched. Resident page payload grew from 4.5 MiB at 16 tokens to 9 MiB at 17 and 13.5 MiB at 33. The local Qwen3-0.6B FP32 check also passed all seven comparisons. These runs establish correctness of paged storage with dense attention. The fixed-budget quality and timing comparison is pending. [4B per-prefix errors and bytes](../cpu-engine/results/sydney-i4i-xlarge/m4-paging-parity.json) · [Local 0.6B results](../cpu-engine/results/local-qwen3-0.6b/paging-parity.json) · [Reproduction and M4 plan](cpu-cache-pressure.md)

## M4 — forced eviction on the 4B CPU decoder

A Sydney i4i.xlarge ran the fixed two-case pilot with the M3 Q4_0 fixture and AVX2 kernel. The six-page control matched contiguous first-answer logits exactly on both prompts. The constrained arms used three page slots and evicted three times on each prompt. Recent evicted pages 0, 1 and 2 in order. Past attention evicted 2, 3 and 4, retaining the opening pages. Physical slots were reused while attention saw surviving tokens in logical order.

| Policy | Early blue fact | Recent green fact | Resident KV | Median subsequent ms/token (early / recent) |
| --- | --- | --- | ---: | ---: |
| Full | blue | green | 27 MiB | 243.4 / 243.5 |
| Recent | The secret color is | I | 13.5 MiB | 235.9 / 237.0 |
| Past attention | blue | blue | 13.5 MiB | 240.1 / 240.4 |

The score uses the first alphabetic word of four greedy tokens. Past attention preserved the early answer and missed the recent one. It gave the same color twice, so these cases cannot distinguish recall from an answer preference. Both constrained arms reduced resident payload by half. Payload, table and score tensors, and peak layer-gather workspace are recorded separately. The byte counts omit Python and allocator overhead. End-to-end timing includes the attention scoring used for eviction.

The first launch terminated before its final record was recovered. A repeat of the same workload and policies produced the complete record with 18 timed trials and six diagnostic runs. Only the repeat contributes to the table. Next, cross both colors with both positions, counterbalance additional values, and compare an arm that always protects the opening instruction page. This would test the role of losing instructions independently of losing the fact. [Raw trial data](../cpu-engine/results/sydney-i4i-xlarge/m4-pressure.json) · [Protocol and reproduction](cpu-cache-pressure.md)

## M4 — crossed colors and protected opening page

On the Sydney i4i.xlarge, opening-page protection with recency answered all four 92-token prompts correctly using three 16-token KV slots (13.5 MiB payload). Full cache answered 4/4 using six slots (27 MiB), plain recency 0/4 and past attention 3/4. The repeat used the same Q4_0 fixture and four-thread AVX2 decoder. Shared prompts and generated IDs for the three original policies reproduced the prior pilot exactly.

| Target | Full | Recent | Past attention | Protected opening + recent |
| --- | --- | --- | --- | --- |
| Early blue | blue | The secret color is | blue | blue |
| Early green | green | The secret color is | green | green |
| Recent blue | blue | I | blue | blue |
| Recent green | green | I | blue | green |

At the answer step, protected recency held logical pages 0, 4 and 5. The early color was on page 0, the recent color on page 4, and the answer-format instruction on page 5. Plain recency held pages 3, 4 and 5. Swapping page 3 for page 0 restored both recent answers even though both policies retained the recent fact. This establishes an opening-page effect on this template. The role marker, filler, and previously computed representations still vary together. Past attention held pages 0, 1 and 5. It tracked both early colors but answered blue on both recent cases after evicting page 4.

The original launch finished the four cases but failed to upload its output (HTTP 400). The reported numbers use one complete frozen repeat, 16 diagnostic runs. No speed comparison was collected. The next discriminating test places facts on middle pages with varied values, with the opening page protected in both recency and past-attention arms. [Raw records](../cpu-engine/results/sydney-i4i-xlarge/m4-crossed.json)
## Middle-page recall after v0.4.0

Full cache answered 6/6. At the same 13.5 MiB page budget, protected recency answered 1/6 and protected past attention answered 2/6. Both evicted the fact on all six prompts. Past attention always answered blue, including its two correct cases. Neither policy demonstrated reliable middle-page recall. The observed one-answer difference provides no evidence that attention scoring located the fact.

The Sydney i4i.xlarge used the pinned 4B Q4_0 fixture, AVX2 kernel and four CPU threads. Each fact appeared entirely on page 2 or 3. The generated table below records resident logical pages immediately before the first answer token. Accuracy uses the first alphabetic word of four generated tokens. [Raw diagnostics](../cpu-engine/results/sydney-i4i-xlarge/m4-middle.json)

| Fact page | Target | Policy | Resident pages | Fact retained | Answer | Correct |
| ---: | --- | --- | --- | --- | --- | --- |
| 2 | blue | full | 0, 1, 2, 3, 4, 5 | True | blue | True |
| 2 | blue | pinned_recent | 0, 4, 5 | False | blue | True |
| 2 | blue | pinned_past | 0, 1, 5 | False | blue | True |
| 2 | green | full | 0, 1, 2, 3, 4, 5 | True | green | True |
| 2 | green | pinned_recent | 0, 4, 5 | False | blue | False |
| 2 | green | pinned_past | 0, 1, 5 | False | blue | False |
| 2 | red | full | 0, 1, 2, 3, 4, 5 | True | red | True |
| 2 | red | pinned_recent | 0, 4, 5 | False | blue | False |
| 2 | red | pinned_past | 0, 1, 5 | False | blue | False |
| 3 | blue | full | 0, 1, 2, 3, 4, 5 | True | blue | True |
| 3 | blue | pinned_recent | 0, 4, 5 | False | The secret color is | False |
| 3 | blue | pinned_past | 0, 1, 5 | False | blue | True |
| 3 | green | full | 0, 1, 2, 3, 4, 5 | True | green | True |
| 3 | green | pinned_recent | 0, 4, 5 | False | The secret color is | False |
| 3 | green | pinned_past | 0, 1, 5 | False | blue | False |
| 3 | red | full | 0, 1, 2, 3, 4, 5 | True | red | True |
| 3 | red | pinned_recent | 0, 4, 5 | False | The secret color is | False |
| 3 | red | pinned_past | 0, 1, 5 | False | blue | False |

## Middle-page budget sweep and known-fact diagnostic

The same six saved 92-token sequences ran on the Sydney i4i.xlarge using the pinned Q4_0 4B fixture. Thirty new diagnostics cover two protected policies at four and five slots plus one deliberately informed three-slot arm per prompt. Retention is measured immediately before the first generated token. Quality uses the first alphabetic word of the four-token output.

| Policy | Slots | Resident KV MiB | Fact retained | Correct |
| --- | ---: | ---: | ---: | ---: |
| Protected recency | 3 | 13.5 | 0/6 | 1/6 |
| Protected past attention | 3 | 13.5 | 0/6 | 2/6 |
| Protected recency | 4 | 18 | 3/6 | 3/6 |
| Protected past attention | 4 | 18 | 3/6 | 4/6 |
| Protected recency | 5 | 22.5 | 6/6 | 6/6 |
| Protected past attention | 5 | 22.5 | 6/6 | 6/6 |
| Known-fact page + opening page | 3 | 13.5 | 6/6 | 6/6 |
| Full cache | 6 | 27 | 6/6 | 6/6 |

At four slots, recency retained facts on page 3 and past attention retained facts on page 2. Both answered every retained fact correctly. The extra correct answer for past attention came from responding blue to all three page-3 cases after eviction. Five was the first tested slot count at which each ordinary policy retained all six facts and answered all six correctly. With the fact location supplied, three slots sufficed: the opening page, the fact page and the current page. This establishes sufficiency on this template and leaves identifying the right page without the label as the policy challenge.

The three-slot ordinary policies and six-slot full cache are prior controls on identical inputs. The sweep collected diagnostic outputs only. [New per-prompt records](../cpu-engine/results/sydney-i4i-xlarge/m4-budget-sweep.json) · [Prior controls](../cpu-engine/results/sydney-i4i-xlarge/m4-middle.json)

## Selecting a middle page from observed token novelty

The three-slot novelty policy retained the target at answer time on 0/6 original prompts and 0/6 distractor variants. It scored 0/6 and 2/6 correct respectively. The full-cache control scored 6/6 in each group. Both correct constrained answers were blue cases after the fact page was evicted. The known-fact three-slot diagnostic from the preceding sweep scored 6/6 on the originals.

On every original prompt, the novelty rule initially kept the fact over ordinary filler. The fact page contained four token occurrences absent from the opening page. Page 4, where the question begins, contained five. At admission of page 5, the cache discarded the fact and finished with pages 0, 4 and 5. On the distractor variants the unrelated metal fact also scored four; ties favored the more recent page. The result identifies a failure of token novelty as a proxy for future need on this template. It does not establish a limit on other causal selection rules.

We verified every logged candidate score from the original token IDs, every victim against the frozen tie rule, and final residency against the eviction logs. The 24 diagnostic runs used the same Sydney i4i.xlarge CPU configuration and M3 GGUF. Reproduction instructions are in the [protocol](cpu-cache-pressure.md#three-slot-selection-from-observed-token-ids). [Raw answers, eligible-page scores and eviction logs](../cpu-engine/results/sydney-i4i-xlarge/m4-novelty.json)

## Question-aware eviction from an observed prefix

On a Sydney CPU-only i4i.xlarge the Q4_0 Qwen3-4B decoder completed eight fresh 92-token prompts per arm. All three arms used identical IDs in each case. With three 16-token slots (13.5 MiB KV payload), the question-aware arm retained the fact through the last eviction and answered correctly on all four shared-word cases. It evicted the fact and missed all four paraphrases. Both page positions and both colors showed the same pattern.

| Wording | Full cache: retained / correct | Three-slot novelty | Three-slot question-aware |
| --- | --- | --- | --- |
| Which shade appears on the parcel label? | 4/4 · 4/4 | 0/4 · 0/4 | 4/4 · 4/4 |
| What hue was assigned to the shipment? | 4/4 · 4/4 | 0/4 · 0/4 | 0/4 · 0/4 |

The arms made identical evictions before the question. At token 80, the observed shared-word prefix matched “parcel” and “label” on the fact page. That page survived alongside pages 0 and 5. The paraphrase had no eligible word match, so the tie rule retained page 4 and the decoder produced “The hue assigned to” in all four cases. The question prefix was located using an explicit delimiter. The experiment establishes a lexical effect on these two phrasings; semantic matching and recognition of an unmarked question remain open.

Run `OMP_NUM_THREADS=4 python question.py` in the prepared cpu-engine/m3 directory. We verified observed prefix IDs against the pre-eviction prompt slice, recomputed word matches and eviction choices, and checked first-word accuracy against the recorded output tokens' decoded text. [Protocol](cpu-cache-pressure.md#causal-question-aware-last-eviction) · [Raw traces and answers](../cpu-engine/results/sydney-i4i-xlarge/m4-question.json)

## Semantic eviction on the same marked question prefix

The semantic three-slot arm retained the fact at the last eviction and returned the correct color on all four paraphrases (amber/violet × page 2/3). Exact-word matching repeated its previous 0/4 retention and 0/4 correct answers. Both arms retained and answered all four shared-word cases. Before token 80 their eviction logs matched. At the final decision the paraphrase prefix was “What hue was assigned to the shipment? Give just”. The scorer received only observed question IDs and resident pre-question evidence.

On the amber prompts, the fact page scored 0.0913 against 0.0588 or 0.0497 for its competitor, depending on position. On violet the fact scored 0.1139. The nearest fact-page word to “shipment” was “parcel”; “hue” matched the color word in the stored text. “Assigned” matched “afternoon”, illustrating that individual nearest-word matches can be noisy even when the page ranking succeeds. The retained pages were 0, the correct middle page, and 5 in every semantic run.

This is a quality result for one paraphrase, two values and two page positions. The competing page contained filler before the question delimiter. A test with a plausible competing shipment fact and new paraphrases would measure discrimination between relevant candidates. Timing and scorer overhead were outside this run.

Reproduce in the prepared M3 directory with `OMP_NUM_THREADS=4 python question.py --semantic`. The run used CPU-only Sydney i4i.xlarge hardware and the same Q4_0 fixture and prompt IDs as the lexical run. We verified the observed prefix slices, candidate words, mean cosine scores, eviction choices, decoded answers and exact lexical-control records. [Raw scores and outputs](../cpu-engine/results/sydney-i4i-xlarge/m4-semantic.json) · [Frozen protocol](cpu-cache-pressure.md#semantic-similarity-with-a-partial-question)

## Two competing shipments at three slots

Both middle fact pages were eligible at token 80 in all eight prompts. One gave the rail shipment's color and the other the air shipment's color. The question prefix differed by exactly one token (train or plane) within each of four matched pairs. We swapped both shipment order and color assignment. The frozen semantic selector retained the requested shipment in 6/8 cases, compared with 4/8 for exact-word matching. Both answered 2/8 correctly. Full cache retained both and answered 4/8.

| Requested shipment | Semantic target retained | Semantic first-word correct | Full-cache first-word correct |
| --- | ---: | ---: | ---: |
| Rail, queried as train | 4/4 | 2/4 | 4/4 |
| Air, queried as plane | 2/4 | 0/4 | 0/4 |

Query reversal selected the other correct page in two of four matched pairs. Both were air-first passages. With rail first the scorer kept page 3 for both cues. No pair yielded both correct answers. Semantic eviction preserved the requested fact but missed the answer in 4/8 cases. Page 4 contained the query prefix as well as the second fact. All six times the semantic policy discarded page 4 its output began “The one word that”. This layout couples loss of a fact with loss of the question cue. The comparison cannot isolate which caused a generation error. Under the frozen four-token, first-word scoring rule the full control also missed all plane questions.

Run `OMP_NUM_THREADS=4 python question.py --shipments` with the M3 fixture. The first setup was terminated after a local token-count check found the draft instruction exceeded the planned decode capacity. We shortened that instruction before evaluation; all reported prompts have 92 tokens. Verification checked both candidate pages, the observed prefix against input positions strictly before 80, absence of query text in candidate evidence, eviction ranking, decoded outputs and the single-token difference in each pair. [Protocol](cpu-cache-pressure.md#competing-shipment-facts) · [Raw results](../cpu-engine/results/sydney-i4i-xlarge/m4-shipments.json)

## Shipment recall with a resident question cue

We repeated the identifying word (train or plane) on the final page and moved the answer instruction to page 0. Before testing eviction, we required full cache to answer all eight prompts correctly under the existing first-word scoring rule. Each wording used the same eight combinations of shipment order, color assignment and queried shipment.

| Full-cache wording | Train | Plane | Total |
| --- | ---: | ---: | ---: |
| Direct color question | 3/4 | 1/4 | 4/8 |
| Completion beginning with “The color is” | 4/4 | 0/4 | 4/8 |

The direct form produced “blue” for three plane questions, although the shipment colors were amber and violet. One train response began with the joined word “amberHuman”, which failed exact first-word scoring. With the completion form, all four plane responses began with “not directly”. Both facts and both mentions of the cue were available throughout generation. Neither wording passed the full-cache gate, so the semantic and known-fact arms were skipped. This run leaves the effect of keeping the cue at three slots unresolved.

Run `OMP_NUM_THREADS=4 python resident_cue.py` in the prepared M3 directory. The raw report includes the prompt IDs, generated IDs and decoded text for all 16 full-cache runs. A follow-up can isolate the vocabulary change by replacing train/plane with rail/air in the questions while preserving page placement and scoring.

[Raw results](../cpu-engine/results/sydney-i4i-xlarge/m4-resident-cue.json)

## Exact shipment words with full cache

Each of the 16 exact-word prompts differed from its recorded paraphrase counterpart at precisely two token positions, one on page 4 and one on page 5. Both changed the question cue from train to rail or plane to air. We verified the model digest, all 92 prompt positions, all six resident pages, zero evictions, and the original first-word scores from decoded outputs.

| Wording | Train → rail | Plane → air | Overall |
| --- | ---: | ---: | ---: |
| Direct | 3/4 → 2/4 | 1/4 → 2/4 | 4/8 → 4/8 |
| Completion (“The color is”) | 4/4 → 4/4 | 0/4 → 4/4 | 4/8 → 8/8 |

Exact wording recovered every missed completion and preserved all four previously correct completions. For direct questions, every violet answer passed and every amber answer began with the joined word “amberHuman”, which fails the existing scoring rule. The unchanged direct total includes one newly correct air answer and one newly incorrect rail answer. The exact-word completion is the first of these resident-cue forms to meet the eight-answer full-cache gate; it provides a baseline for a three-slot eviction comparison.

Run `OMP_NUM_THREADS=4 python resident_cue.py --exact-words` in the prepared M3 directory. [Exact-word records](../cpu-engine/results/sydney-i4i-xlarge/m4-exact-cue.json) · [Paired paraphrase records](../cpu-engine/results/sydney-i4i-xlarge/m4-resident-cue.json)

## Three-slot exact-word shipment recall

On the eight saved exact-word completion prompts, all three arms retained the requested page and produced the correct first color word in 8/8 cases. The full-cache control reproduced the archived prompt IDs and generated IDs. At token 80 the semantic selector saw the first question cue and selected between pages 3 and 4. Reversing the queried shipment reversed its choice in all four matched pairs, across both fact orders and both color assignments. Its final resident pages matched the known-fact control case by case: page 0, the requested fact, and page 5. The three-slot arms used 13.5 MiB of KV payload against 27 MiB for full cache.

Because the identifying question word exactly matched the evidence, a lexical selector could plausibly do as well. The next direct comparison is exact-word overlap on these same IDs. The current result covers this completion template and does not establish paraphrase recall. Two preliminary launches ended before producing complete three-arm data. We corrected a runner assertion to compare live integer page IDs before JSON serialization. Only the completed run contributes scores.

Reproduce in the prepared M3 directory with `OMP_NUM_THREADS=4 python resident_cue.py --exact-three`. [Per-case prompts, eviction scores and generated outputs](../cpu-engine/results/sydney-i4i-xlarge/m4-exact-three.json)

## Exact-word overlap on competing shipments

The lexical selector retained the requested fact page and answered correctly on all eight archived exact-word completion prompts at three slots. At token 80, both eligible pages matched *shipment*. Only the requested page also matched *rail* or *air*, giving it two matching words against one. Reversing the question reversed the retained middle page in all four matched pairs.

A fresh CPU decode reproduced every eviction and all four generated token IDs from the semantic run on each prompt. Both policies used the same 13.5 MiB KV payload. This comparison measures recall for exact-word questions; it does not measure selector runtime. Run `OMP_NUM_THREADS=4 python exact_overlap.py` from the prepared M3 directory with the repository's results directory in place. [Lexical outputs and matches](../cpu-engine/results/sydney-i4i-xlarge/m4-exact-overlap.json) · [Paired semantic records](../cpu-engine/results/sydney-i4i-xlarge/m4-exact-three.json)
