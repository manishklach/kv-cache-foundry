# v0.5.0 · What survives KV cache eviction?

This release follows a quantized Qwen3-4B CPU decoder through a six-to-three-page budget cut. The measurements track which fact survived the final eviction and which word the decoder actually generated. The exact-word shipment completion now gives the project an 8/8 full-cache baseline for its next three-slot comparison.

### Results since v0.4.0

- **Middle-page capacity.** On six fixed prompts, protected recency and protected past attention first recovered every fact and answer at five slots (22.5 MiB KV). Deliberately retaining the known fact page recovered all six at three slots (13.5 MiB).
- **Selecting a page from the observed prompt.** Token novelty retained 0/12 facts through the final eviction. On fresh single-fact prompts, question-word overlap retained and answered 4/4 shared-word cases and 0/4 paraphrases. Frozen Qwen input embeddings recovered 4/4 on those same paraphrases.
- **Two competing facts.** Across eight rail/air questions, semantic selection retained the requested shipment in 6/8 cases and answered 2/8. Lexical selection retained 4/8 and answered 2/8. Full cache answered 4/8. Losing page 4 could also remove the identifying question cue.
- **Paired wording controls.** Repeating the cue on the final page yielded 4/8 under full cache for both direct and completion paraphrases. Substituting rail/air for train/plane at exactly two token positions raised completion accuracy to 8/8. Direct accuracy stayed at 4/8, with all four amber responses failing the existing first-word rule.

### Reproduction and scope

The runs used a CPU-only Sydney i4i.xlarge, four threads, 16-token pages, and the pinned Q4_0 fixture. The shipment comparisons crossed shipment order, color assignment, and queried shipment. The decoder generated four greedy tokens per prompt. These are controlled recall measurements on short synthetic passages. They do not measure serving throughput or selector overhead.

Prepare the [M3 fixture](https://github.com/manishklach/kv-cache-foundry/tree/v0.5.0/cpu-engine/m3), then run these commands from that directory to reproduce the question-aware and shipment comparisons.

```sh
export OMP_NUM_THREADS=4
python question.py
python question.py --semantic
python question.py --shipments
python resident_cue.py
python resident_cue.py --exact-words
```

### Read the experiments

- [The missing middle page](https://github.com/manishklach/kv-cache-foundry/blob/v0.5.0/docs/blog/missing-middle-page.md) follows the budget sweep and the move from lexical overlap to embeddings.
- [Two shipments, one question, and an unexpected “blue”](https://github.com/manishklach/kv-cache-foundry/blob/v0.5.0/docs/blog/two-shipments.md) follows the paired controls and the strict scoring edge case.
- [Experiment ledger](https://github.com/manishklach/kv-cache-foundry/blob/v0.5.0/docs/EXPERIMENT.md) · [Frozen protocols](https://github.com/manishklach/kv-cache-foundry/blob/v0.5.0/docs/cpu-cache-pressure.md) · [Raw JSON records](https://github.com/manishklach/kv-cache-foundry/tree/v0.5.0/cpu-engine/results/sydney-i4i-xlarge) · [Changes since v0.4.0](https://github.com/manishklach/kv-cache-foundry/compare/v0.4.0...v0.5.0)

The next experiment will reuse the exact-word completion prompts and compare three-slot semantic selection with deliberate retention of the requested fact page.
