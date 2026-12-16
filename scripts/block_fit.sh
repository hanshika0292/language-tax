#!/bin/bash
# How much text fits. Splits FLORES-200 dev into 99 blocks of ten sentences (sentences 1-990, the same
# sentences in every language), counts each block's tokens with each model's own tokenizer, and reports how
# many blocks fit inside 1,024, 2,048 and 4,096 tokens. Exact counting, no model inference.
# Needs llama-tokenize (llama.cpp) and the base GGUF files; see scripts/intel_setup.sh or scripts/m5_prelim.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
BIN=${BIN:-/opt/homebrew/bin}; MODELS_DIR=${MODELS_DIR:-work/models}; DATA_DIR=${DATA_DIR:-work/data}; OUT=${OUT:-results/block-fit}
TMP=$(mktemp -d); mkdir -p $OUT
echo "model,lang,block,first_sentence,last_sentence,tokens" > $OUT/block_tokens.csv
for m in "${MODELS[@]}"; do name=${m%%|*}
  for g in "${LANG_GROUPS[@]}"; do for l in $g; do
    head -n 997 $DATA_DIR/$l.txt > $TMP/dev.txt        # data/<lang>.txt is dev (997 lines) then devtest
    for b in $(seq 1 99); do
      first=$(( (b-1)*10 + 1 )); last=$(( b*10 ))
      sed -n "${first},${last}p" $TMP/dev.txt > $TMP/block.txt
      n=$($BIN/llama-tokenize -m $MODELS_DIR/$name.base.gguf -f $TMP/block.txt --show-count --ids --log-disable 2>/dev/null | grep -oE "Total number of tokens: [0-9]+" | grep -oE "[0-9]+$")
      echo "$name,$l,$b,$first,$last,$n" >> $OUT/block_tokens.csv
    done
    echo "$(date '+%T') $name $l done"
  done; done
done
rm -rf $TMP
/usr/bin/python3 scripts/block_fit.py $OUT
