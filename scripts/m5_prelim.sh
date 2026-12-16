#!/bin/bash
# Quick preliminary analysis on an Apple-silicon Mac (Metal, Homebrew llama.cpp), next to the slow run on the 2017 Intel Mac:
#  1. tokens per sentence for each model and language (FLORES-200 dev, 997 parallel sentences)
#  2. the KL measurement for English and Hindi, replicated on different hardware and a different llama.cpp build
#  3. does shrinking with Hindi reference text (an importance matrix) instead of English lower the Hindi tax?
#     Reference text = FLORES devtest; the measurement uses dev, so the two never overlap.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
BIN=/opt/homebrew/bin; W=work
mkdir -p $W/models $W/data $W/logs $W/logits $W/imatrix results/m5
log() { echo "$(date '+%F %T') $*"; }
done_ok() { [ -s "$1" ] && grep -q "Mean    KLD" "$1"; }

for g in "${LANG_GROUPS[@]}"; do for l in $g; do
  [ -s $W/data/$l.dev.txt ] && continue
  if [ ! -d $W/data/flores200_dataset ]; then
    log "downloading FLORES-200"; curl -L --fail -s -o $W/data/flores.tgz "$FLORES_URL" && tar -xzf $W/data/flores.tgz -C $W/data && rm $W/data/flores.tgz
  fi
  cat $W/data/flores200_dataset/dev/$l.dev $W/data/flores200_dataset/devtest/$l.devtest > $W/data/$l.txt
  head -n 997 $W/data/$l.txt > $W/data/$l.dev.txt; tail -n +998 $W/data/$l.txt > $W/data/$l.devtest.txt
done; done

for m in "${MODELS[@]}"; do
  name=${m%%|*}; url=${m#*|}
  [ -s $W/models/$name.base.gguf ] || { log "download $name"; curl -L --fail -s -o $W/models/$name.base.gguf.part "$url" && mv $W/models/$name.base.gguf.part $W/models/$name.base.gguf; }
done

echo "model,lang,sentences,tokens,tokens_per_sentence" > results/m5/tokens.csv
for m in "${MODELS[@]}"; do name=${m%%|*}
  for g in "${LANG_GROUPS[@]}"; do for l in $g; do
    n=$($BIN/llama-tokenize -m $W/models/$name.base.gguf -f $W/data/$l.dev.txt --show-count --ids --log-disable 2>/dev/null | grep -oE "Total number of tokens: [0-9]+" | grep -oE "[0-9]+$")
    echo "$name,$l,997,$n,$(python3 -I -c "print(round($n/997,1))")" >> results/m5/tokens.csv
  done; done
done
log "token counts done"

for m in "${MODELS[@]}"; do name=${m%%|*}
  base=$W/models/$name.base.gguf
  for q in "${QUANTS[@]}"; do [ -s $W/models/$name.$q.gguf ] || $BIN/llama-quantize $base $W/models/$name.$q.gguf $q 8 > $W/logs/quantize.$name.$q.log 2>&1; done
  for c in eng_Latn hin_Deva; do
    tag=$([ $c = eng_Latn ] && echo iEN || echo iHI)
    [ -s $W/imatrix/$name.$tag.gguf ] || { log "imatrix $name $tag"; $BIN/llama-imatrix -m $base -f $W/data/$c.devtest.txt -o $W/imatrix/$name.$tag.gguf -c 512 -ngl 99 --no-ppl > $W/logs/imatrix.$name.$tag.log 2>&1; }
    for q in Q4_K_M Q3_K_M; do
      [ -s $W/models/$name.${q}_$tag.gguf ] || $BIN/llama-quantize --imatrix $W/imatrix/$name.$tag.gguf $base $W/models/$name.${q}_$tag.gguf $q 8 > $W/logs/quantize.$name.${q}_$tag.log 2>&1
    done
  done
  for l in eng_Latn hin_Deva; do
    lg=$W/logits/$name.$l.bin
    log "base $name $l"
    $BIN/llama-perplexity -m $base -f $W/data/$l.dev.txt -c $CTX --chunks $CHUNKS -ngl 99 --kl-divergence-base $lg > $W/logs/base.$name.$l.log 2>&1
    for q in "${QUANTS[@]}" Q4_K_M_iEN Q4_K_M_iHI Q3_K_M_iEN Q3_K_M_iHI; do
      done_ok $W/logs/kl.$name.$l.$q.log && continue
      $BIN/llama-perplexity -m $W/models/$name.$q.gguf -c $CTX --chunks $CHUNKS -ngl 99 --kl-divergence-base $lg --kl-divergence > $W/logs/kl.$name.$l.$q.log 2>&1
    done
    rm -f $lg
    log "kl done $name $l"
  done
done
python3 -I scripts/summarize.py $W/logs results/m5
log "all done"
