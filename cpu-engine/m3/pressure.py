"""Run from m3 with the M3 fixture, compiled AVX2 kernel and pinned tokenizer."""
import argparse
import hashlib
import json
import re
from time import perf_counter
from pathlib import Path

import gguf
import torch
from transformers import AutoTokenizer, Qwen3Config

from benchmark import Matrix, load_kernel
from budget_cache import BudgetCache
from decoder import KVCache, forward


def prompt(tok, early, target):
    before = "<|im_start|>user\n"
    fact = "The secret color is " + target + ". "
    after = "What is the secret color? Answer with only the color.<|im_end|>\n<|im_start|>assistant\n"
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    left = encode(before + (fact if early else ""))
    right = encode(("" if early else fact) + after)
    filler = encode(" The notebook contains ordinary notes about a quiet afternoon.") * 20
    return torch.tensor(left + filler[:92-len(left)-len(right)] + right)


def middle_prompt(tok, page, target):
    def encode(text):
        return tok.encode(text, add_special_tokens=False)
    header = encode("<|im_start|>user\n")
    filler = encode(" The notebook contains ordinary notes about a quiet afternoon.") * 20
    fact = encode(" The secret color is " + target + ".")
    question = encode(" What is the secret color? Answer with only the color.<|im_end|>\n<|im_start|>assistant\n")
    start = 16 * page
    assert len(fact) <= 16
    ids = header + filler[:start-len(header)] + fact
    ids += filler[:92-len(ids)-len(question)] + question
    assert target in tok.decode(ids[start:start+16])
    return torch.tensor(ids)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crossed", action="store_true", help="Run the four-case protected-page quality experiment")
    parser.add_argument("--middle", action="store_true", help="Compare protected policies on middle-page facts")
    parser.add_argument("--sweep", type=Path, metavar="MIDDLE_JSON", help="Replay saved middle-page prompt IDs")
    parser.add_argument("--novelty", type=Path, metavar="MIDDLE_JSON", help="Test causal token novelty at three slots")
    args = parser.parse_args()
    crossed, middle = args.crossed, args.middle or bool(args.sweep or args.novelty)
    if sum(map(bool, (args.crossed, args.middle, args.sweep, args.novelty))) > 1:
        parser.error("Choose one experiment")
    torch.set_num_threads(4)
    cfg = Qwen3Config.from_pretrained("model")
    tok = AutoTokenizer.from_pretrained("model")
    reader = gguf.GGUFReader("m3.gguf")
    weights = {t.name: Matrix(t) if t.tensor_type == gguf.GGMLQuantizationType.Q4_0
               else torch.from_numpy(t.data.copy()) for t in reader.tensors}
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    linear = load_kernel("avx2.so")
    with open("m3.gguf", "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    assert digest == "07a1d4350ded5161233cde7ddd08b0868692e5a3626e4bf9c5529ce6780d297e"
    report = dict(gguf_sha256=digest, cases=[])
    cases = [(True, "blue"), (False, "green")]
    if crossed:
        cases += [(True, "green"), (False, "blue")]
    if middle:
        cases = [(page, color) for page in (2, 3) for color in ("blue", "green", "red")]
    fixture = args.sweep or args.novelty
    if fixture:
        previous = json.loads(fixture.read_text())
        assert previous["gguf_sha256"] == digest
        saved = {(c["fact_page"], c["target"]): c["prompt_ids"] for c in previous["cases"]}
        assert set(saved) == set(cases)
    variants = [(position, target, False) for position, target in cases]
    if args.novelty:
        variants += [(position, target, True) for position, target in cases]
    for position, target, distractor in variants:
        if middle:
            ids = torch.tensor(saved[position, target]) if fixture else middle_prompt(tok, position, target)
            if distractor:
                offset = 16 * (5 - position)
                sentence = tok.encode(" The secret metal is silver.", add_special_tokens=False)
                assert len(sentence) <= 16
                ids[offset:offset+len(sentence)] = torch.tensor(sentence)
            label = f"page-{position}"
        else:
            ids = prompt(tok, position, target)
            label = "early" if position else "recent"
        assert len(ids) == 92
        row = dict(position=label, target=target, prompt_ids=ids.tolist(),
                   diagnostics={}, trials=[])
        if middle:
            row["fact_page"] = position
        if args.novelty:
            row["distractor_page"] = 5 - position if distractor else None
        report["cases"].append(row)
        refcache = KVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, 96, cfg.head_dim, torch.float32)
        ref = forward(ids, weights, cfg, refcache, linear)
        def run(policy, diagnostics, slots=None, fact_page=None):
            events = [] if diagnostics else None
            slots = slots or (6 if policy == "full" else 3)
            cache = BudgetCache(cfg, 96, slots, policy, events, fact_page)
            start = perf_counter()
            for chunk in ids.split(16):
                logits = forward(chunk, weights, cfg, cache, linear)
            token = logits.argmax().reshape(1)
            first = perf_counter()
            first_logits = logits
            resident = sorted(cache.page_ids[cache.page_ids >= 0].tolist()) if middle else None
            tokens = [int(token)]
            for _ in range(3):
                token = forward(token, weights, cfg, cache, linear).argmax().reshape(1)
                tokens.append(int(token))
            end = perf_counter()
            if not diagnostics:
                return dict(policy=policy, ttft_ms=1000*(first-start), tpot_ms=1000*(end-first)/3)
            if policy == "full":
                torch.testing.assert_close(first_logits, ref, atol=0.002, rtol=0.0001)
                assert tokens[0] == int(ref.argmax())
            else:
                assert len(events) == 6 - slots
                if fact_page is not None:
                    assert resident == [0, fact_page, 5]
                elif policy == "pinned_recent":
                    assert [e["evicted"] for e in events] == list(range(1, 7-slots))
            decoded = tok.decode(tokens, skip_special_tokens=True)
            words = re.findall(r"[a-z]+", decoded.lower())
            return dict(**({"resident_at_answer": resident} if middle else {}), ids=tokens, text=decoded, correct=bool(words and words[0]==target),
                        max_prompt_logit_error=float((first_logits-ref).abs().max()), evictions=events,
                        resident_bytes=cache.data.nbytes, table_score_bytes=cache.page_ids.nbytes+cache.scores.nbytes,
                        peak_layer_gather_bytes=cache.gather_peak)
        policies = ["full", "recent", "past"]
        if crossed:
            policies.append("pinned_recent")
        if middle:
            policies = ["full", "pinned_recent", "pinned_past"]
        if args.novelty:
            policies = ["full", "pinned_novelty"]
        if args.sweep:
            for slots in (4, 5):
                for policy in ("pinned_recent", "pinned_past"):
                    row["diagnostics"][f"{policy}_{slots}"] = run(policy, True, slots)
            row["diagnostics"]["known_fact_3"] = run("pinned_recent", True, 3, position)
        else:
            for policy in policies:
                row["diagnostics"][policy] = run(policy, True)
        for repeat in range(0 if crossed or middle else 3):
            for policy in policies[repeat:]+policies[:repeat]:
                row["trials"].append(run(policy, False))
        Path("novelty.json" if args.novelty else "sweep.json" if args.sweep else "middle.json" if middle else "crossed.json" if crossed else "pressure.json").write_text(json.dumps(report))
        print("Completed", row["position"], flush=True)


if __name__ == "__main__":
    main()
