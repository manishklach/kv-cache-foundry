"""Usage: python check_m1.py CHECKPOINT_DIRECTORY"""
import hashlib
import json
from pathlib import Path
import sys

import torch
import transformers
from transformers import Qwen3ForCausalLM

from decoder import forward


@torch.inference_mode()
def main():
    folder = Path(sys.argv[1])
    here = Path(__file__).resolve().parent
    ids = torch.tensor([785, 6864, 315, 9822, 374])
    atol, rtol = 2e-4, 1e-5
    torch.set_num_threads(4)
    with (folder / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b":
        raise ValueError("Checkpoint SHA-256 differs from the pinned revision")
    ref = Qwen3ForCausalLM.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager").eval()
    expected = ref(ids[None], use_cache=False).logits[0, -1]
    actual = forward(ids, ref.state_dict(), ref.config)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    assert expected.argmax() == actual.argmax()
    import numpy as np
    np.save(here / "reference-logits.npy", expected.numpy())
    report = dict(model="Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca",
                  weights_sha256=digest, torch=torch.__version__, transformers=transformers.__version__,
                  input_ids=ids.tolist(), dtype="float32", atol=atol, rtol=rtol,
                  logits=expected.numel(), greedy_id=int(actual.argmax()),
                  max_absolute_error=float((actual-expected).abs().max()))
    print(json.dumps(report, indent=2))
    (here / "m1-result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
