# The missing middle page

*Field notes from a CPU decoder · 1 of 2*

A decoder was told the color of a label. After a 92-token prompt, we scored its answer by reading the first word it generated. Across six prompts, the full-cache decoder got all six colors right. Give it half the cache and one policy answered **blue six times**. Two happened to be right. How many times had it kept the page containing the color? Zero.

That difference is easy to miss in an accuracy table. A correct guess looks exactly like successful recall until you inspect what the model could still attend to. [Recorded answers and evictions](../../cpu-engine/results/sydney-i4i-xlarge/m4-middle.json)

## What fits in three slots?

The Q4_0 Qwen3-4B decoder stored keys and values in 16-token pages. Six slots held the entire prompt. Each slot cost 4.5 MiB of KV payload. With three slots, protecting the opening page and admitting the newest one left a single slot for middle context. The diagram shows the deliberate-retention control at the point generation began.

```mermaid
flowchart LR
    A["Opening page"] --> X["Slot 1 · protected"]
    B["Middle page with the color"] --> Y["Slot 2 · deliberately kept"]
    C["Final prompt page"] --> Z["Slot 3 · current"]
    classDef evidence fill:#d4f1e4,color:#123d30,stroke:#31735c
    class B,Y evidence
```

To find out whether the missing page mattered, we ran the same six token sequences two ways. First we increased the budget a page at a time. Then we returned to three slots and gave the cache manager the location of the fact. The decoder itself received the original prompt in every arm.

| Slots | KV payload | Fact retained by protected recency | Correct with protected recency | Correct with protected past attention |
|---:|---:|---:|---:|---:|
| 3 | 13.5 MiB | 0/6 | 1/6 | 2/6 |
| 4 | 18 MiB | 3/6 | 3/6 | 4/6 |
| 5 | 22.5 MiB | 6/6 | 6/6 | 6/6 |

Five slots worked for both policies. But the most informative run cost only 13.5 MiB. When we deliberately kept the fact, all six answers came back at three slots. That establishes sufficiency for these prompts and gives a deployable selector a concrete target. [Budget sweep and informed control](../../cpu-engine/results/sydney-i4i-xlarge/m4-budget-sweep.json)

## Can the decoder find the page on its own?

We tried rewarding pages for unusual tokens. On the original prompts that could keep the fact over filler early, then discard it when the question itself introduced new words. Across twelve original and distractor prompts, no fact page survived to generation. Inspecting only the first eviction would have hidden the failure. [Novelty traces](../../cpu-engine/results/sydney-i4i-xlarge/m4-novelty.json)

The next selector waited for a marked question and used only words already visible at the decision. “Which shade appears on the parcel label?” gave it *parcel* and *label*. It kept the right page and answered 4/4. Change the question to “What hue was assigned to the shipment?” and the word overlap disappeared. Retention and accuracy both fell to 0/4. [Question-prefix traces](../../cpu-engine/results/sydney-i4i-xlarge/m4-question.json)

Frozen input embeddings gave the selector a way to associate *shipment* with *parcel*. For each observed question word it found the closest evidence word by cosine similarity, then averaged those best matches per page. On the same four paraphrase prompts, that change recovered 4/4. One odd match, *assigned* with *afternoon*, hints at the limit of the result. The alternative page contained filler. What happens when both pages describe shipments? [Embedding scores](../../cpu-engine/results/sydney-i4i-xlarge/m4-semantic.json) · [Read part two](two-shipments.md)
