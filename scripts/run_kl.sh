#!/bin/bash
# The measurement: for each model, language and quantization level, how far the shrunk model's predictions drift
# from the full-precision model's on the same text (KL divergence and top-token agreement, llama.cpp's
# llama-perplexity). The language tax is that drift in an Indian language divided by the drift in English.
# Resumable: a finished run (its log has the KL summary) is skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
BIN=tools/llama.cpp/build/bin
mkdir -p logs logits results
log() { echo "$(date '+%F %T') $*"; }
done_ok() { [ -s "$1" ] && grep -q "Mean    KLD" "$1"; }

for m in "${MODELS[@]}"; do              # quantize every model first (a few minutes each)
  name=${m%%|*}
  for q in "${QUANTS[@]}"; do
    [ -s "models/$name.$q.gguf" ] || { log "quantize $name $q"; $BIN/llama-quantize "models/$name.base.gguf" "models/$name.$q.gguf" $q $THREADS > "logs/quantize.$name.$q.log" 2>&1; }
  done
done

for g in "${LANG_GROUPS[@]}"; do
  for m in "${MODELS[@]}"; do
    name=${m%%|*}
    for l in $g; do
      todo=0; for q in "${QUANTS[@]}"; do done_ok "logs/kl.$name.$l.$q.log" || todo=1; done
      [ $todo = 1 ] || continue
      base="logits/$name.$l.bin"
      if [ ! -s "$base" ] || ! grep -q "Final estimate" "logs/base.$name.$l.log" 2>/dev/null; then
        log "base  $name $l"
        $BIN/llama-perplexity -m "models/$name.base.gguf" -f "data/$l.txt" -c $CTX --chunks $CHUNKS -t $THREADS \
          --kl-divergence-base "$base" > "logs/base.$name.$l.log" 2>&1
      fi
      for q in "${QUANTS[@]}"; do
        done_ok "logs/kl.$name.$l.$q.log" && continue
        log "kl    $name $l $q"
        $BIN/llama-perplexity -m "models/$name.$q.gguf" -c $CTX --chunks $CHUNKS -t $THREADS \
          --kl-divergence-base "$base" --kl-divergence > "logs/kl.$name.$l.$q.log" 2>&1
      done
      rm -f "$base"                        # several GB each; only needed for this language
      /usr/bin/python3 scripts/summarize.py > /dev/null 2>&1 || true
    done
  done
  log "group done: $g"
done
/usr/bin/python3 scripts/summarize.py
log "all done"
