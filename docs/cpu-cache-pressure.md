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

## Frozen two-prompt pilot

The pilot uses a five-word color fact placed early (blue) or immediately before the question (green). Both tokenized chat prompts contain 92 tokens. Score the first alphabetic word of a four-token greedy answer against the designated color. Compare first-answer logits on identical prompt IDs and generate each continuation independently. This is a two-case mechanism check.

The full arm has six physical 16-token pages. Each constrained arm has three. At admission, reuse a free slot or evict one completed page. Recent evicts the oldest. Past attention multiplies existing scores by 0.9 each forward call and adds attention mass from its last query averaged over heads and layers. Eviction uses scores available before the new page arrives. Ties evict the oldest page. The current partially filled page stays resident. All arms process identical page-aligned prefill chunks with absolute rotary positions. Diagnostic runs log evictions and warm the model. Three timed trials rotate policy order and include scoring overhead.

To reproduce from `cpu-engine/m3/`, prepare the Q4_0 model and optimized kernel as in the M3 instructions. Download `tokenizer.json` and `tokenizer_config.json` from the same pinned revision into `model/`. Run `OMP_NUM_THREADS=4 python pressure.py` and then `python summarize_pressure.py pressure.json`. The raw record includes exact prompt and generated IDs, first-answer logit error, evicted logical pages, page payload, page-table and score tensor sizes, largest per-layer KV gather, and all timing trials. Allocation of the fixed cache pool occurs before the timed section. Payload and gather sizes describe distinct allocations. Python bookkeeping, attention activations and allocator overhead are outside these byte counts.

## Crossed-color follow-up

Freeze four cells (blue/green × early/recent) and four policies (full, recent, past, pinned_recent). Reuse the 92-token template, model, kernel, seed-free greedy scoring and three-page cap. Pinned recency always retains logical page zero and uses recency for the remaining two slots. Compare accuracy and logit drift on each identical prompt. Record eviction order and resident payload. Run one deterministic diagnostic per cell and policy. This is a quality experiment. Timing comparisons remain in the original pilot. With an early fact, page zero can contain both the user header and the fact. With a recent fact it contains the header and filler. The answer-format instruction remains near the question in both cases.

Run `OMP_NUM_THREADS=4 python pressure.py --crossed` after the same model/tokenizer setup. Score the first alphabetic word in four generated tokens.

## Middle-page comparison

Freeze six 92-token prompts crossing blue, green and red with logical fact pages 2 and 3. Keep the complete fact within its designated page and the question at the end. Compare full cache with protected recency and protected past attention. Both constrained arms retain page zero, have three slots, admit the current page, and use the previous pilot's scoring schedule. Save all six full-cache answers even if the control fails. For each prompt and policy record the fact page, resident pages at first answer, independently generated text, first-word accuracy and logit drift. This diagnostic has no latency endpoint.

After preparing the M3 model and tokenizer, run python pressure.py --middle from the M3 directory and summarize middle.json with summarize_pressure.py. The full table is in [the experiment record](EXPERIMENT.md#middle-page-recall-after-v040).
## Middle-page budget sweep

Replay the six saved 92-token sequences from the middle-page comparison. Keep both protected policies unchanged and increase each from three 16-token slots to four, then five. The three-slot diagnostic protects page zero and the supplied fact page after admission and uses ordinary recency for the remaining eligible pages. Supply only the page number to the cache. Expected answers are used for scoring. Score four greedy tokens by the first alphabetic word and record logical pages resident at the first answer. The three-slot policy and six-slot full-cache baselines come from the previous run.

From `cpu-engine/m3/`, with the M3 fixture, tokenizer and kernel prepared, run `OMP_NUM_THREADS=4 python pressure.py --sweep ../results/sydney-i4i-xlarge/m4-middle.json`. Run `python summarize_pressure.py sweep.json` for one row per prompt and new arm.

## Three-slot selection from observed token IDs

Freeze the selector before reading outcomes. Always retain page zero and admit the current page. Score a resident page by its count of token occurrences absent from the opening page's token-ID set. At admission, evict the eligible page with the lowest score, breaking ties by oldest page. Update only after processing the incoming tokens. Selector state is bounded by the opening page's 16 distinct IDs and one score per slot. The cache receives no fact index, target color or upcoming question. This heuristic is motivated by the prior template's repeated filler.

Replay all six original prompt-ID sequences, then repeat with the sentence “The secret metal is silver.” replacing an equal number of filler tokens at the start of the other middle page (page 3 for page-2 facts and vice versa). Keep the question, fact, page count, model and greedy scorer fixed. Compare full cache and three-slot novelty on all 12 prompts. Save candidate scores, eviction events, first-answer resident pages and answer text. A correct guess after eviction counts toward accuracy only. Reproduce with `OMP_NUM_THREADS=4 python pressure.py --novelty ../results/sydney-i4i-xlarge/m4-middle.json` in the prepared M3 directory.

## Causal question-aware last eviction

Freeze eight fresh prompts crossing facts on pages 2 and 3, amber and violet parcel labels, and two questions. One asks about the parcel label; the other asks about a shipment using different words. Both contain a public question delimiter before token 80. Compare full cache, three-slot token novelty, and three-slot question-aware eviction on identical inputs. Before any question is observed the new arm uses the prior novelty rule. Once the delimiter has been processed, rank eligible resident pages by distinct shared lowercase words with the observed question suffix (up to 16 tokens, fixed stopword list), then by novelty and recency. Exclude question text from candidate evidence to avoid matching the question to itself. The cache sees neither gold page nor color nor incoming page tokens at admission. Log the actual question prefix and matches at the last eviction, resident pages and four-token greedy output. This experiment measures accuracy and retention only.

## Semantic similarity with a partial question

Freeze the scorer on the same eight prompts before collecting outcomes. Preserve the lexical experiment's marker, stopwords, resident-only evidence, three slots and pre-question novelty decisions. At an eviction with observed question words, embed each distinct lowercase content word by averaging the existing Q4_0 Qwen input rows for its leading-space tokenization and L2-normalizing. For each query word take its maximum cosine against candidate evidence words; use the mean of those maxima, then novelty and recency, to rank candidates. Empty evidence or query gets -1. Exclude question text from page evidence. Save per-word winning matches, cosine scores, exact observed token IDs, final residency and greedy output. Rerun the lexical arm, match the saved prompt IDs and earlier evictions, and score fact retention separately from first-word accuracy. Use the previous full-cache control on matching IDs. This is a quality experiment.

## Competing shipment facts

Freeze the previous Qwen embedding scorer and lexical baseline. Place rail and air shipment facts on pages 3 and 4, swap their order and their amber/violet assignments, and ask separately about the train and the plane for every identical pair of facts. Eight prompts × full cache, three-slot lexical and three-slot semantic. Place the public question marker after the second fact so the identifying cue has arrived by token 80, when the decoder admits page 5. Page 4 contains both evidence and the question; exclude its question tokens from candidate representations. Both constrained arms pin the opening page. Pass neither the target shipment nor the page or color label to the cache. Record whether both facts were eligible, whether the target survived, and first-word accuracy across four greedy tokens. Count paired cases in which changing only train to plane switches the retained page to the other correct shipment. These diagnostics have no latency endpoint.

## Resident question cue and full-cache gate

Reuse the eight shipment, order and color combinations. Put the one-color answer instruction on protected page zero. Ask about train or plane on page 4 before eviction, then repeat the same identifying word on page 5, the current page. The policy can use the first mention at token 80. The second mention is available to the decoder after that decision. Both constrained arms use three slots. First require full cache to answer 8/8 under the existing first-alphabetic-word rule. Try a direct question first and a fixed answer-completion form only if needed. Preserve all attempted control records. On the first passing form run the frozen semantic selector and an informed control that protects the requested fact. Record the chosen pages, exact prefix, generated text, correctness and paired query reversals. This is an exploratory prompt calibration; the two formats and stopping rule are fixed before evaluation.
### Exact shipment words with full cache

Repeat both resident-cue wording controls using rail in place of train and air in place of plane at both question positions. Compare each answer with its previously recorded paraphrase counterpart. Require the same fixture digest and 92 input positions, exactly two substituted token IDs, and all six pages present at the end of decoding. Use the same four-token generation and exact first-word scoring. Report rail and air separately for each wording. Run both forms regardless of the first form's score.

### Three-slot comparison on exact-word completions

Run the eight exact-word completion prompts with the full, semantic and known-fact caches. Require the six-page control to reproduce all eight correct answers before comparing the two three-slot arms. Compare each prompt and its full-cache generated IDs with the saved exact-word control. Score retention at the end of prefill and the first alphabetic word in four generated tokens. At token 80 the semantic scorer may use only the marked question prefix already seen. The known-fact control receives the location of the requested page.
