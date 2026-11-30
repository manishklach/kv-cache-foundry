"""Run from m3/ after preparing the pinned M3 fixture and avx2.so."""
import hashlib
import json

import gguf
import torch
from transformers import Qwen3Config

from benchmark import Matrix, load_kernel
from check_paging import check

if __name__ == "__main__":
    torch.set_num_threads(4)
    with open("m3.gguf", "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "07a1d4350ded5161233cde7ddd08b0868692e5a3626e4bf9c5529ce6780d297e":
        raise ValueError("M3 fixture hash mismatch")
    reader = gguf.GGUFReader("m3.gguf")
    weights = {t.name: Matrix(t) if t.tensor_type == gguf.GGMLQuantizationType.Q4_0
               else torch.from_numpy(t.data.copy()) for t in reader.tensors}
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    rows = check(Qwen3Config.from_pretrained("model"), weights, load_kernel("avx2.so"))
    print(json.dumps(dict(gguf_sha256=digest, checks=rows)))
