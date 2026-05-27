# gemma-test

A Google-Benchmark-driven C++ harness that runs Google's Gemma 3 4B
(multimodal) on CPU via [llama.cpp](https://github.com/ggml-org/llama.cpp),
feeds it a synthesized solid-blue 224×224 RGB image, and asks
"Is this image blue?". Used as a sanity-check + performance baseline for
Gemma's vision pathway.

## Setup on a new machine

Linux x86_64 with gcc/g++ (C++17), cmake ≥ 3.20, git, curl. ~4 GB free disk.

```bash
git clone --recurse-submodules <repo-url> gemma-test
cd gemma-test
./setup.sh                          # builds llama.cpp libs + downloads ~3.2 GB of GGUFs
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/gemma_blue_benchmark
```

`setup.sh` is idempotent — rerunning it skips work that's already done.

## Running the benchmark

The binary is a standard Google Benchmark executable. Useful flags:

```bash
./build/gemma_blue_benchmark                          # run all 3 benchmarks with defaults
./build/gemma_blue_benchmark --benchmark_list_tests   # list benchmarks
./build/gemma_blue_benchmark --benchmark_filter=BM_EndToEnd
./build/gemma_blue_benchmark --benchmark_format=json --benchmark_out=results.json
./build/gemma_blue_benchmark --benchmark_repetitions=5  # more samples, mean/median/stddev
```

Override model paths via env vars:

```bash
GEMMA_MODEL=models/other.gguf GEMMA_MMPROJ=models/other-mmproj.gguf ./build/gemma_blue_benchmark
```

### What gets measured

| Benchmark | Phase | Typical (8C Zen 3, CPU-only) |
|---|---|---|
| `BM_ImageEncode` | SigLIP forward pass on the blue image (no LM involvement) | ~10 s |
| `BM_GenerateOnly` | 16 greedy tokens, prefill excluded via `PauseTiming()` | ~5 s, ~3 tok/s |
| `BM_EndToEnd` | tokenize + encode + decode + generate | ~15 s |

The benchmarks also verify the generated answer contains "yes" and "blue";
if it doesn't, the benchmark fails via `state.SkipWithError()`.

## Layout

```
gemma_blue_benchmark.cpp   the benchmark (uses libllama + libmtmd + benchmark::)
CMakeLists.txt             builds against the in-tree llama.cpp + benchmark submodules
setup.sh                   bootstraps submodule init, llama.cpp build, GGUF downloads
llama.cpp/                 submodule, pinned to commit 0d18aaa9d
third_party/benchmark/     submodule, pinned to v1.9.5
models/                    downloaded GGUFs (gitignored, fetched by setup.sh)
build/                     CMake build dir for this project (gitignored)
```

## Updating llama.cpp

The submodule is pinned because libmtmd's C API is marked experimental and
breaking changes happen often. To move to a newer upstream:

```bash
cd llama.cpp
git fetch
git checkout <new-sha>
cd ..
rm -rf llama.cpp/build build       # force a clean rebuild
./setup.sh
```

If the build or the benchmark break after the bump, the API shape in
`tools/mtmd/mtmd.h` has likely shifted; cross-check `gemma_blue_benchmark.cpp`
against the latest `tools/mtmd/mtmd-cli.cpp`.
