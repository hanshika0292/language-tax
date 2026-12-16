# Shared settings for the overnight measurement (sourced by the other scripts).
LLAMA_TAG=b13335                 # llama.cpp release, pinned so results are reproducible
CMAKE_URL=https://github.com/Kitware/CMake/releases/download/v4.5.1/cmake-4.5.1-macos-universal.tar.gz
FLORES_URL=https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz   # FLORES-200, CC BY-SA 4.0
# name | download URL of the full-precision GGUF (the baseline)
MODELS=(
  "llama-3.2-1b|https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-F16.gguf"
  "gemma-3-1b|https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-BF16.gguf"
  "qwen3-1.7b|https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-BF16.gguf"
)
QUANTS=(Q8_0 Q4_K_M Q3_K_M)      # light to heavy; Q4_K_M is the common default in phone apps
# English is the control. Hindi first, then the other languages as time allows (run in this order).
LANG_GROUPS=("eng_Latn hin_Deva" "ben_Beng tam_Taml" "mar_Deva tel_Telu kan_Knda")
CTX=512; CHUNKS=32               # 32 chunks x 512 tokens = 16,384 tokens per run, the same for every language
THREADS=2                        # physical cores on the 2017 dual-core i5
