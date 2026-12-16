#!/bin/bash
# One-time setup on the Intel Mac (no Homebrew there): CMake, a CPU-only llama.cpp build, the models, FLORES-200.
# Safe to re-run: every step skips what is already done.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
mkdir -p tools models data logs results
log() { echo "$(date '+%F %T') $*"; }

if [ ! -x tools/cmake/CMake.app/Contents/bin/cmake ]; then
  log "downloading CMake"
  curl -L --fail -s -o tools/cmake.tgz "$CMAKE_URL"
  mkdir -p tools/cmake && tar -xzf tools/cmake.tgz -C tools/cmake --strip-components 1 && rm tools/cmake.tgz
fi
CMAKE="$PWD/tools/cmake/CMake.app/Contents/bin/cmake"

if [ ! -x tools/llama.cpp/build/bin/llama-perplexity ] || [ ! -x tools/llama.cpp/build/bin/llama-quantize ]; then
  [ -d tools/llama.cpp ] || { log "cloning llama.cpp $LLAMA_TAG"; git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp tools/llama.cpp; }
  log "building llama.cpp (CPU only)"
  "$CMAKE" -S tools/llama.cpp -B tools/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF \
    -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > logs/build.log 2>&1
  "$CMAKE" --build tools/llama.cpp/build --config Release -j 4 --target llama-perplexity llama-quantize >> logs/build.log 2>&1
  log "build done"
fi

for m in "${MODELS[@]}"; do
  name=${m%%|*}; url=${m#*|}
  if [ ! -s "models/$name.base.gguf" ]; then
    log "downloading $name"
    curl -L --fail -s -C - -o "models/$name.base.gguf.part" "$url" && mv "models/$name.base.gguf.part" "models/$name.base.gguf"
  fi
done

if [ ! -s data/eng_Latn.txt ]; then
  log "downloading FLORES-200"
  curl -L --fail -s -o data/flores.tgz "$FLORES_URL"
  tar -xzf data/flores.tgz -C data
  for g in "${LANG_GROUPS[@]}"; do for l in $g; do
    cat data/flores200_dataset/dev/$l.dev data/flores200_dataset/devtest/$l.devtest > data/$l.txt
  done; done
  rm -rf data/flores.tgz data/flores200_dataset
fi
log "setup complete"
