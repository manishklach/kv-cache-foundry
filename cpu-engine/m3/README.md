# M3 — Qwen3-4B-Instruct-2507 on CPU

Run on Linux x86-64 with GCC, F16C, AVX2, FMA, OpenMP, CPU PyTorch 2.9.1, Transformers 4.57.6 and gguf 0.17.1. Keep four threads for each run. From this directory:

```sh
hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --include 'config.json' '*.safetensors' --local-dir model
(cd model && sha256sum -c ../source.sha256)
export OMP_NUM_THREADS=4
python pack.py model m3.gguf
gcc -shared -fPIC -O3 -march=native -ffp-contract=off -fopenmp q4.c -o base.so
python benchmark.py base.so --out baseline.json
```

The GGUF is a private weight fixture using HF tensor names and Q/K layout. All matrices use 32-value Q4_0 blocks with an FP16 scale. Norms use FP32. Input and output share the embedding matrix. Architecture parameters come from the pinned config. The native transform consumes the packed bytes directly. Transformers uses FP32 parameters independently unpacked with the gguf library. Both execute the same five-token prompt and three subsequent greedy steps. Check every logit and greedy ID at each step. The preset tolerances are 0.002 absolute and 0.0001 relative.

One cached step is instrumented with wall-clock timings for each linear operation. Uninstrumented trials time full forward passes through greedy selection, excluding loading, reference construction, validation and cache allocation. Decode throughput counts only the three subsequent steps.

## Reproduce the optimized comparison

Build the second kernel from the same file with explicit AVX2 and FMA intrinsics, keeping compiler options and OpenMP scheduling identical:

```sh
gcc -shared -fPIC -O3 -march=native -ffp-contract=off -fopenmp -DUSE_AVX2 q4.c -o avx2.so
OMP_NUM_THREADS=4 python benchmark.py base.so avx2.so --out comparison.json
```

The profile map uses the checkpoint tensor name. The embedding entry in the map times the tied output projection. Lookups at the input gather only the requested rows. Each trial records prefill in the first seconds entry and incremental decoding in the remaining entries. For each trial divide three by the sum of its incremental times, then take the median throughput across trials for each kernel.
