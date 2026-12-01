# Two shipments, one question, and an unexpected “blue”

*Field notes from a CPU decoder · 2 of 2*

Imagine a passage that gives both a rail shipment and an air shipment a label color. You ask about the plane. With room for one middle page, a cache manager has to decide which shipment the question refers to. Even if it chooses correctly, the decoder still has to say the color. Our first eight prompts exposed failures at both steps. [Part one](missing-middle-page.md) · [Paired shipment traces](../../cpu-engine/results/sydney-i4i-xlarge/m4-shipments.json)

## A second plausible answer changes the task

We swapped shipment order, swapped the amber and violet labels, and asked about each shipment. In each matched pair, changing one question token from *train* to *plane* changed which fact was relevant. At token 80, both fact pages were candidates. The semantic selector had access only to the question prefix already seen.

| Cache | Requested page retained | First word correct |
|---|---:|---:|
| Full, six slots | 8/8 | 4/8 |
| Word overlap, three slots | 4/8 | 2/8 |
| Embedding similarity, three slots | 6/8 | 2/8 |

Page 4 carried the second fact **and** the identifying question cue. Every time the semantic policy discarded that page, the answer began “The one word that”. This layout made it hard to tell what the eviction had broken. And even full cache missed every plane question. Before tuning the selector, we needed a prompt the decoder could reliably answer. [Experiment analysis](../EXPERIMENT.md#two-competing-shipments-at-three-slots)

## Move the cue, then change two tokens

We repeated the cue on the final page, which stays resident, and placed the answer instruction on the protected opening page. We screened two response formats under full cache. Both scored 4/8 with the paraphrases. Then we changed just the two occurrences of the question word in each prompt. Every other token kept its position.

```mermaid
flowchart TB
    P3["Page 3 · first shipment fact"] --> P4["Page 4 · second fact + first question cue"]
    P4 --> P5["Page 5 · repeated cue + response format"]
    P5 --> D["Direct question"]
    P5 --> C["Completion · The color is …"]
    D --> DR["Paraphrase 4/8 → exact 4/8"]
    C --> CR["Paraphrase 4/8 → exact 8/8"]
    classDef pass fill:#d4f1e4,color:#123d30,stroke:#31735c
    class CR pass
```

On the completion prompts, all four plane answers had begun “not directly”. Replacing *plane* with *air* recovered the right color in every one. Replacing *train* with *rail* preserved all four correct rail answers. The direct questions tell a different story. Exact wording got every violet case right, while every amber case began with the joined word `amberHuman`. The scorer extracts the first alphabetic word from four greedily generated tokens, so all four failed. One air case improved and one rail case regressed. The overall 4/8 concealed both changes. [Paraphrase outputs](../../cpu-engine/results/sydney-i4i-xlarge/m4-resident-cue.json) · [Exact-word outputs](../../cpu-engine/results/sydney-i4i-xlarge/m4-exact-cue.json)

## The comparison we can now run

The exact-word completion gives us eight prompts with known correct full-cache answers. The next comparison can hold those token IDs fixed, reduce the budget to three pages, and compare semantic selection with deliberately retaining the requested fact. Recording both the final resident pages and the generated text will distinguish an eviction mistake from a generation failure after successful retention. The three-slot outcome on this wording is still open. [Protocol and reproduction](../cpu-cache-pressure.md)
