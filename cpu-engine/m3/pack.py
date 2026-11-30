"""Pack Qwen source tensors in checkpoint order, retaining HF names and head layout."""
import sys
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open


def convert(folder, output):
    writer = gguf.GGUFWriter(output, "qwen3", use_temp_file=True)
    for shard in sorted(folder.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as source:
            for name in source.keys():
                tensor = source.get_tensor(name)
                if tensor.ndim == 1:
                    writer.add_tensor(name, tensor.float().numpy())
                    continue
                rows, cols = tensor.shape
                packed = np.empty((rows, cols // 32 * 18), np.uint8)
                for start in range(0, rows, 512):
                    values = tensor[start:start + 512].float().numpy()
                    packed[start:start + len(values)] = gguf.quantize(values, gguf.GGMLQuantizationType.Q4_0)
                writer.add_tensor(name, packed, raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    convert(Path(sys.argv[1]), sys.argv[2])
