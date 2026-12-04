"""Run lexical eviction on the archived eight exact-word shipment completions."""
import json
from pathlib import Path

import torch

from question import QuestionCache, decode_case, load_fixture


@torch.inference_mode()
def main():
    cfg, tok, weights, linear, digest = load_fixture()
    source = Path("../results/sydney-i4i-xlarge/m4-exact-three.json")
    baseline = json.loads(source.read_text())
    assert digest == baseline["gguf_sha256"] and len(baseline["cases"]) == 8
    rows = []
    for case in baseline["cases"]:
        ids = torch.tensor(case["prompt_ids"])
        cache = QuestionCache(cfg, tok)
        detail = decode_case(cache, ids, weights, cfg, linear, tok, case["target"])
        rows.append({**case, "arms": {"overlap": detail}})
        print(case["queried_shipment"], detail["resident"], detail["answer"], flush=True)
    Path("exact-overlap.json").write_text(json.dumps(dict(gguf_sha256=digest, cases=rows)))


if __name__ == "__main__":
    main()
