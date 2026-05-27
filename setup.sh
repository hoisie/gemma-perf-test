#!/usr/bin/env bash
# One-shot bootstrap: build the llama.cpp libraries and fetch the Gemma 3 4B
# (Q4_K_M language model + f16 mmproj) GGUF files this project needs.
#
# Idempotent: rerunning skips work that's already done.
# Requires: git, cmake (>=3.20), g++ with C++17, curl, ~4 GB free disk.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="$ROOT/llama.cpp"
LLAMA_BUILD="$LLAMA_DIR/build"
MODELS_DIR="$ROOT/models"
JOBS="${JOBS:-$(nproc)}"

LM_URL="https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf?download=true"
LM_FILE="$MODELS_DIR/gemma-3-4b-it-Q4_K_M.gguf"

MMPROJ_URL="https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/main/mmproj-model-f16.gguf?download=true"
MMPROJ_FILE="$MODELS_DIR/mmproj-gemma-3-4b-it-f16.gguf"

# ---- 1. Make sure the llama.cpp submodule is checked out ----
if [ ! -f "$LLAMA_DIR/CMakeLists.txt" ] || [ ! -f "$ROOT/third_party/benchmark/CMakeLists.txt" ]; then
    echo "[setup] initializing submodules (llama.cpp + google/benchmark)..."
    git -C "$ROOT" submodule update --init --recursive
fi

# ---- 2. Build libllama + libmtmd if not already built ----
if [ ! -f "$LLAMA_BUILD/bin/libmtmd.so" ] || [ ! -f "$LLAMA_BUILD/bin/libllama.so" ]; then
    echo "[setup] building llama.cpp (this takes ~2 minutes on 16 threads)..."
    cmake -S "$LLAMA_DIR" -B "$LLAMA_BUILD" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=ON \
        -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=ON
    cmake --build "$LLAMA_BUILD" -j "$JOBS" --target llama mtmd
else
    echo "[setup] llama.cpp libs already built, skipping."
fi

# ---- 3. Download the GGUF model files if missing ----
mkdir -p "$MODELS_DIR"

download() {
    local url="$1" out="$2" label="$3"
    if [ -s "$out" ]; then
        echo "[setup] $label already present ($(du -h "$out" | cut -f1)), skipping."
    else
        echo "[setup] downloading $label..."
        curl -L --fail --progress-bar -o "$out" "$url"
    fi
}

download "$LM_URL"     "$LM_FILE"     "Gemma 3 4B Q4_K_M language model (~2.5 GB)"
download "$MMPROJ_URL" "$MMPROJ_FILE" "Gemma 3 4B f16 vision projector (~812 MB)"

echo
echo "[setup] done. Next steps:"
echo "  cmake -B build -DCMAKE_BUILD_TYPE=Release"
echo "  cmake --build build -j $JOBS"
echo "  ./build/gemma_blue_benchmark"
