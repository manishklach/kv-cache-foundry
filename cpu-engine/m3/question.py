"""Causal, marked-question diagnostic. Run from m3 after preparing the M3 fixture."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import gguf
import torch
from transformers import AutoTokenizer, Qwen3Config

from benchmark import Matrix, load_kernel
from budget_cache import BudgetCache
from decoder import forward

STOP = set("the a an to on in of is was were with and what which give just".split())
QUESTIONS = {"shared": "Which shade appears on the parcel label?",
             "paraphrase": "What hue was assigned to the shipment?"}


class QuestionCache(BudgetCache):
    def __init__(self, cfg, tok):
        super().__init__(cfg, 96, 3, "pinned_novelty", [])
        self.tok = tok
        self.marker = tok.encode(" Question:", add_special_tokens=False)
        self.tail = []
        self.query = []
        self.started = False
        self.context = {}
        self.final = {}

    def words(self, ids):
        return set(re.findall("[a-z]+", self.tok.decode(ids).lower())) - STOP

    def overlap(self, slot):
        page = int(self.page_ids[slot])
        return self.words(self.query) & self.words(self.context.get(page, []))

    def eviction_score(self, slot):
        return len(self.overlap(slot)), super().eviction_score(slot)

    def prepare(self, start, end):
        before = len(self.events)
        if self.started and start % 16 == 0:
            self.final = dict(step=start, query_ids=list(self.query), query_text=self.tok.decode(self.query),
                              matches={int(p): sorted(self.overlap(i)) for i,p in enumerate(self.page_ids) if p > 0})
        positions = super().prepare(start, end)
        if len(self.events) > before:
            del self.context[self.events[-1]["evicted"]]
        return positions

    def record_novelty(self, start, ids):
        super().record_novelty(start, ids)
        page = self.context.setdefault(start // 16, [])
        for token in ids.tolist():
            if self.started:
                self.query.append(token)
                self.query = self.query[-16:]
                continue
            self.tail = (self.tail + [token])[-len(self.marker):]
            page.append(token)
            if self.tail == self.marker:
                self.started = True
                # Experiment places the complete public delimiter within one page.
                del page[-len(self.marker):]


class SemanticCache(QuestionCache):
    """Late interaction over frozen Qwen input embeddings for observed content words."""
    def __init__(self, cfg, tok, embeddings):
        super().__init__(cfg, tok)
        self.embeddings = embeddings
        self.semantic_scores = {}

    def word_vectors(self, words):
        vectors = []
        for word in words:
            ids = self.tok.encode(" " + word, add_special_tokens=False)
            vectors.append(self.embeddings[torch.tensor(ids)].mean(0))
        return torch.nn.functional.normalize(torch.stack(vectors), dim=1)

    def prepare(self, start, end):
        self.semantic_scores.clear()
        if self.started and start % self.page_size == 0:
            query = sorted(self.words(self.query))
            q = self.word_vectors(query) if query else None
            for slot, value in enumerate(self.page_ids.tolist()):
                if value <= 0:
                    continue
                evidence = sorted(self.words(self.context[value]))
                details = []
                if q is not None and evidence:
                    scores, indices = (q @ self.word_vectors(evidence).T).max(dim=1)
                    details = [dict(query=word, evidence=evidence[i], cosine=float(score))
                               for word, i, score in zip(query, indices.tolist(), scores)]
                self.semantic_scores[value] = dict(
                    score=sum(d["cosine"] for d in details)/len(details) if details else -1.0,
                    evidence_words=evidence, best_matches=details)
        positions = super().prepare(start, end)
        if self.semantic_scores:
            self.final["semantic_scores"] = self.semantic_scores.copy()
        return positions

    def eviction_score(self, slot):
        page = int(self.page_ids[slot])
        similarity = self.semantic_scores.get(page, {}).get("score", 0.0)
        return similarity, BudgetCache.eviction_score(self, slot)


def make_prompt(tok, page, color, question):
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    header = enc("<|im_start|>user\n")
    filler = enc(" The notebook contains ordinary notes about a quiet afternoon.") * 20
    fact = enc(" The parcel label lists " + color + ".")
    ending = enc(" Question: " + question + " Give just the answer in one word only.<|im_end|>\n<|im_start|>assistant\n")
    ids = header + filler[:16*page-len(header)] + fact
    ids += filler[:92-len(ending)-len(ids)] + ending
    assert len(ids) == 92 and len(fact) <= 16 and 64 <= 92-len(ending) < 78
    return torch.tensor(ids)


def shipment_cases(tok):
    enc = lambda text: tok.encode(text, add_special_tokens=False)
    header = enc("<|im_start|>user\n")
    filler = enc(" The notebook contains ordinary notes about a quiet afternoon.") * 16
    for first in ("rail", "air"):
        second = "air" if first == "rail" else "rail"
        for rail_color, air_color in (("amber", "violet"), ("violet", "amber")):
            colors = {"rail": rail_color, "air": air_color}
            ids = header + filler[:48-len(header)]
            ids += enc(f" The {first} shipment label is {colors[first]}.")
            ids += filler[:64-len(ids)]
            ids += enc(f" The {second} shipment label is {colors[second]}.")
            for shipment, cue in (("rail", "train"), ("air", "plane")):
                suffix = enc(f" Question: For the {cue} consignment, what hue marks it? One word.<|im_end|>\n<|im_start|>assistant\n")
                prompt = ids + suffix
                assert 80 < len(prompt) <= 93 and cue in tok.decode(prompt[64:80])
                page = 3 if shipment == first else 4
                yield dict(first_shipment=first, colors=colors, queried_shipment=shipment,
                           cue=cue, fact_page=page, target=colors[shipment], prompt_ids=prompt)


def load_fixture():
    torch.set_num_threads(4)
    with open("m3.gguf", "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    assert digest == "07a1d4350ded5161233cde7ddd08b0868692e5a3626e4bf9c5529ce6780d297e"
    cfg = Qwen3Config.from_pretrained("model")
    tok = AutoTokenizer.from_pretrained("model")
    reader = gguf.GGUFReader("m3.gguf")
    weights = {t.name: Matrix(t) if t.tensor_type == gguf.GGMLQuantizationType.Q4_0
               else torch.from_numpy(t.data.copy()) for t in reader.tensors}
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    linear = load_kernel("avx2.so")
    return cfg, tok, weights, linear, digest


def decode_case(cache, ids, weights, cfg, linear, tok, color):
    for chunk in ids.split(16):
        logits = forward(chunk, weights, cfg, cache, linear)
    resident = sorted(cache.page_ids.tolist())
    output = [int(logits.argmax())]
    for _ in range(3):
        logits = forward(torch.tensor(output[-1:]), weights, cfg, cache, linear)
        output.append(int(logits.argmax()))
    answer = tok.decode(output, skip_special_tokens=True)
    words = re.findall("[a-z]+", answer.lower())
    detail = dict(resident=resident, evictions=cache.events, ids=output,
                  answer=answer, correct=bool(words and words[0] == color))
    if isinstance(cache, QuestionCache):
        assert cache.final["step"] == 80 and cache.final["query_ids"]
        detail["last_decision"] = cache.final
    return detail


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--shipments", action="store_true", help="Test two competing shipment facts")
    args = parser.parse_args()
    semantic = args.semantic
    cfg, tok, weights, linear, digest = load_fixture()
    rows = []
    if args.shipments:
        cases = shipment_cases(tok)
        arms = ("full", "question", "semantic")
    else:
        cases = (dict(fact_page=page, target=color, wording=wording,
                      prompt_ids=make_prompt(tok, page, color, question).tolist())
                 for page in (2, 3) for color in ("amber", "violet")
                 for wording, question in QUESTIONS.items())
        arms = ("semantic", "question") if semantic else ("full", "novelty", "question")
    for row in cases:
        ids = torch.tensor(row["prompt_ids"])
        color = row["target"]
        row["arms"] = {}
        for arm in arms:
            if arm == "semantic":
                cache = SemanticCache(cfg, tok, weights["model.embed_tokens.weight"])
            elif arm == "question":
                cache = QuestionCache(cfg, tok)
            else:
                cache = BudgetCache(cfg, 96, 6 if arm=="full" else 3,
                                    "full" if arm=="full" else "pinned_novelty", [])
            detail = decode_case(cache, ids, weights, cfg, linear, tok, color)
            row["arms"][arm] = detail
        rows.append(row)
        print("Completed", len(rows), flush=True)
    Path("shipments.json" if args.shipments else "semantic.json" if semantic else "question.json").write_text(json.dumps(dict(gguf_sha256=digest,cases=rows)))


if __name__ == "__main__":
    main()
