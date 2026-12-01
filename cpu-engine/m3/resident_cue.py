"""Shipment recall with the identifying cue repeated on the final resident page."""
import argparse
import json
from pathlib import Path

import torch

from question import BudgetCache, SemanticCache, decode_case, load_fixture


def cases(tok, format_name, exact_words=False):
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    header = enc("<|im_start|>user\nAnswer with one color word.")
    filler = enc(" The notebook contains ordinary notes about a quiet afternoon.") * 16
    for first, second in (("rail", "air"), ("air", "rail")):
        for rail_color, air_color in (("amber", "violet"), ("violet", "amber")):
            colors = dict(rail=rail_color, air=air_color)
            evidence = header + filler[:48-len(header)]
            evidence += enc(f" The {first} shipment label is {colors[first]}.")
            evidence += filler[:64-len(evidence)]
            evidence += enc(f" The {second} shipment label is {colors[second]}.")
            for shipment, cue in (("rail", "train"), ("air", "plane")):
                if exact_words:
                    cue = shipment
                question = enc(f" Question: For the {cue} shipment,")
                padding = 80-len(evidence)-len(question)
                assert padding >= 0
                ids = evidence + filler[:padding] + question
                if format_name == "direct":
                    ending = f" what color is the {cue} label?<|im_end|>\n<|im_start|>assistant\n"
                else:
                    ending = f" {cue} label color?<|im_end|>\n<|im_start|>assistant\nThe color is"
                ids += enc(ending)
                assert 80 < len(ids) <= 93
                assert all(cue in tok.decode(ids[a:b]) for a,b in ((64,80),(80,96)))
                yield dict(first_shipment=first, colors=colors, queried_shipment=shipment, cue=cue,
                           fact_page=3 if shipment==first else 4, target=colors[shipment],
                           prompt_ids=ids, arms={})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--exact-words", action="store_true", help="Run both full-cache wording controls with rail/air questions.")
    modes.add_argument("--exact-three", action="store_true", help="Compare three-slot policies on exact-word completions.")
    args = parser.parse_args()
    exact_words = args.exact_words or args.exact_three
    cfg, tok, weights, linear, digest = load_fixture()
    report = dict(gguf_sha256=digest, screens=[], cases=[])
    path = Path("exact-cue.json" if exact_words else "resident-cue.json")
    if args.exact_three:
        path = Path("exact-three.json")
    forms = ("completion",) if args.exact_three else ("direct", "completion")
    for form in forms:
        rows = list(cases(tok, form, exact_words))
        for row in rows:
            cache = BudgetCache(cfg, 96, 6, "full", [])
            row["arms"]["full"] = decode_case(cache, torch.tensor(row["prompt_ids"]), weights,
                                              cfg, linear, tok, row["target"])
        passed = sum(row["arms"]["full"]["correct"] for row in rows)
        report["screens"].append(dict(form=form, correct=passed, cases=[
            {**row, "arms": dict(row["arms"])} for row in rows]))
        print("Full control", form, passed, flush=True)
        if passed == 8 and not args.exact_words:
            report["selected_form"] = form
            report["cases"] = rows
            break
    path.write_text(json.dumps(report))
    for index,row in enumerate(report["cases"]):
        arms = {"semantic": SemanticCache(cfg, tok, weights["model.embed_tokens.weight"]),
                "known_fact": BudgetCache(cfg, 96, 3, "pinned_recent", [], row["fact_page"])}
        for name,cache in arms.items():
            detail = decode_case(cache, torch.tensor(row["prompt_ids"]), weights,
                                 cfg, linear, tok, row["target"])
            assert 5 in detail["resident"]
            if name == "semantic":
                assert set(detail["evictions"][-1]["eligible_scores"]) == {3, 4}
            else:
                assert row["fact_page"] in detail["resident"]
            row["arms"][name] = detail
        print("Completed",index+1,flush=True)
    path.write_text(json.dumps(report))


if __name__ == "__main__":
    main()
