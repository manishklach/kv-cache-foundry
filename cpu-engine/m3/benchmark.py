"""Profile and check batch-one CPU decode on an M3-format GGUF."""
import argparse
import ctypes
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import gguf
import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decoder import KVCache, forward

PROMPT = [785, 6864, 315, 9822, 374]
ATOL, RTOL = 0.002, 0.0001


class Matrix:
    def __init__(self, tensor):
        self.name = tensor.name
        self.data = tensor.data
        self.cols, self.rows = map(int, tensor.shape)

    def unpack(self, data):
        return torch.from_numpy(gguf.dequantize(data, gguf.GGMLQuantizationType.Q4_0))

    def __getitem__(self, ids):
        return self.unpack(self.data[ids.numpy()])


def load_kernel(path):
    func = ctypes.CDLL(str(Path(path).resolve())).q4_linear
    func.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
    func.restype = None
    def linear(x, matrix):
        x = x.contiguous()
        y = torch.empty((*x.shape[:-1], matrix.rows), dtype=torch.float32)
        func(matrix.data.ctypes.data, x.data_ptr(), y.data_ptr(), x.numel() // matrix.cols,
             matrix.rows, matrix.cols)
        return y
    return linear


def reference(cfg, weights):
    # Separate implementation: library dequantization and Transformers eager FP32.
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).eval()
    for name, parameter in model.named_parameters():
        src = weights[name]
        if isinstance(src, Matrix):
            for i in range(0, src.rows, 512):
                parameter[i:i+512].copy_(src.unpack(src.data[i:i+512]))
        else:
            parameter.copy_(src)
    return model


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("kernels", nargs="+")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    cfg = Qwen3Config.from_pretrained("model")
    reader = gguf.GGUFReader("m3.gguf")
    weights = {t.name: Matrix(t) if t.tensor_type == gguf.GGMLQuantizationType.Q4_0
               else torch.from_numpy(t.data.copy()) for t in reader.tensors}
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    ids = torch.tensor(PROMPT)
    model = reference(cfg, weights)
    expected = []
    for _ in range(4):
        logits = model(ids[None], use_cache=False).logits[0, -1].clone()
        expected.append(logits)
        ids = torch.cat((ids, logits.argmax().view(1)))
    del model
    kernels = {path: load_kernel(path) for path in args.kernels}
    def execute(linear, check=False, profile=False):
        cache = KVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, len(ids), cfg.head_dim, torch.float32)
        elapsed = defaultdict(float)
        def timed(x, matrix):
            start = perf_counter()
            y = linear(x, matrix)
            elapsed[matrix.name] += perf_counter() - start
            return y
        x = torch.tensor(PROMPT)
        times, errors = [], []
        for step, ref in enumerate(expected):
            start = perf_counter()
            logits = forward(x, weights, cfg, cache, timed if profile and step == 1 else linear)
            token = logits.argmax().view(1)
            times.append(perf_counter() - start)
            if check:
                torch.testing.assert_close(logits, ref, atol=ATOL, rtol=RTOL)
                assert token.item() == ref.argmax().item()
                errors.append(float((logits-ref).abs().max()))
            x = token
        return dict(seconds=times, max_errors=errors, profile_seconds=dict(elapsed))

    with open("m3.gguf", "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(gguf_sha256=digest, revision="cdbee75f17c01a7cc42f958dc650907174af0554",
                  atol=ATOL, rtol=RTOL, prompt=PROMPT, greedy=[int(r.argmax()) for r in expected],
                  validation={}, trials=[])
    for name, kernel in kernels.items():
        report["validation"][name] = execute(kernel, check=True, profile=True)
    order = list(kernels)
    for repeat in range(3):
        for name in (order if repeat % 2 == 0 else reversed(order)):
            report["trials"].append(dict(kernel=name, **execute(kernels[name])))
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
