#!/bin/bash
# Corrected measurements, after the 16 Dec review of the first pass.
#  A. Equal content: the same first N sentences of FLORES-200 dev in every language (the first pass scored an
#     equal number of tokens, which is 630 English sentences but only about 70 Kannada ones on some tokenizers).
#     llama-perplexity scores the second half of each 512-token chunk and drops a last partial chunk, so the
#     passage is the same in every language but the scored tokens are not sentence-for-sentence identical.
#  B. Calibration language at an equal token budget: importance matrices from English and from Hindi text, each
#     from CAL_CHUNKS x 512 tokens, twice, from two disjoint halves of the unused sentences. Evaluated on the same
#     N sentences as part A. (The first pass gave Hindi two to four times as many calibration tokens.)
# Resumable: a finished run (its log has the KL summary) is skipped. Settings can be overridden from the environment.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
BIN=${BIN:-tools/llama.cpp/build/bin}
MODELS_DIR=${MODELS_DIR:-models}; DATA_DIR=${DATA_DIR:-data}; OUT=${OUT:-eq}
N=${N:-150}; CAL_CHUNKS=${CAL_CHUNKS:-40}; EXTRA=${EXTRA:-}
MODEL_LIST=${MODEL_LIST:-"gemma-3-1b llama-3.2-1b qwen3-1.7b"}        # fastest first
LANGS=${LANGS:-"eng_Latn hin_Deva ben_Beng kan_Knda tam_Taml mar_Deva tel_Telu"}
LEVELS=${LEVELS:-"Q4_K_M Q3_K_M"}
mkdir -p $OUT/data $OUT/logs $OUT/logits $OUT/imatrix $OUT/models $OUT/results
log() { echo "$(date '+%F %T') $*"; }
done_ok() { [ -s "$1" ] && grep -q "Mean    KLD" "$1"; }

# data/<lang>.txt holds FLORES dev (lines 1-997) then devtest (998-2009), the same sentences in every language
HALF=$(( (2009 - N) / 2 ))
for l in $LANGS; do
  head -n $N $DATA_DIR/$l.txt > $OUT/data/$l.eval.txt
  sed -n "$((N+1)),$((N+HALF))p" $DATA_DIR/$l.txt > $OUT/data/$l.cala.txt
  sed -n "$((N+HALF+1)),2009p" $DATA_DIR/$l.txt > $OUT/data/$l.calb.txt
done

base_logits() {   # model lang -> writes $OUT/logits/model.lang.bin unless it is already complete
  local lg=$OUT/logits/$1.$2.bin
  if [ ! -s "$lg" ] || ! grep -q "Final estimate" "$OUT/logs/base.$1.$2.log" 2>/dev/null; then
    log "base  $1 $2"
    $BIN/llama-perplexity -m $MODELS_DIR/$1.base.gguf -f $OUT/data/$2.eval.txt -c $CTX -t $THREADS $EXTRA \
      --kl-divergence-base "$lg" > "$OUT/logs/base.$1.$2.log" 2>&1
  fi
}
kl_run() {        # model lang tag model-file
  done_ok "$OUT/logs/kl.$1.$2.$3.log" && return
  log "kl    $1 $2 $3"
  $BIN/llama-perplexity -m "$4" -c $CTX -t $THREADS $EXTRA --kl-divergence-base $OUT/logits/$1.$2.bin \
    --kl-divergence > "$OUT/logs/kl.$1.$2.$3.log" 2>&1
}

log "PART A: equal content, first $N sentences"
for name in $MODEL_LIST; do
  for l in $LANGS; do
    todo=0; for q in $LEVELS; do done_ok "$OUT/logs/kl.$name.$l.$q.log" || todo=1; done
    if [ $todo = 1 ]; then
      base_logits $name $l
      for q in $LEVELS; do kl_run $name $l $q $MODELS_DIR/$name.$q.gguf; done
    fi
    case $l in eng_Latn|hin_Deva) ;; *) rm -f $OUT/logits/$name.$l.bin ;; esac   # English and Hindi are reused in part B
    /usr/bin/python3 scripts/summarize.py $OUT/logs $OUT/results > /dev/null 2>&1 || true
  done
  log "part A done: $name"
done

log "PART B: calibration language at an equal token budget ($CAL_CHUNKS chunks, two samples)"
if [ ! -x $BIN/llama-imatrix ]; then
  log "building llama-imatrix"
  tools/cmake/CMake.app/Contents/bin/cmake --build tools/llama.cpp/build --config Release -j 4 --target llama-imatrix > $OUT/logs/build-imatrix.log 2>&1
fi
if [ ! -x $BIN/llama-imatrix ]; then log "llama-imatrix not available; part B skipped"; else
  for name in $MODEL_LIST; do
    for s in a b; do for c in eng_Latn hin_Deva; do
      tag=$([ $c = eng_Latn ] && echo iEN$s || echo iHI$s)
      done_ok "$OUT/logs/kl.$name.eng_Latn.Q4_K_M_$tag.log" && done_ok "$OUT/logs/kl.$name.hin_Deva.Q4_K_M_$tag.log" && continue
      log "imatrix $name $tag"
      $BIN/llama-imatrix -m $MODELS_DIR/$name.base.gguf -f $OUT/data/$c.cal$s.txt -o $OUT/imatrix/$name.$tag.gguf \
        -c $CTX --chunks $CAL_CHUNKS -t $THREADS $EXTRA --no-ppl > "$OUT/logs/imatrix.$name.$tag.log" 2>&1
      $BIN/llama-quantize --imatrix $OUT/imatrix/$name.$tag.gguf $MODELS_DIR/$name.base.gguf \
        $OUT/models/$name.Q4_K_M_$tag.gguf Q4_K_M $THREADS > "$OUT/logs/quantize.$name.$tag.log" 2>&1
      for l in eng_Latn hin_Deva; do base_logits $name $l; kl_run $name $l Q4_K_M_$tag $OUT/models/$name.Q4_K_M_$tag.gguf; done
      rm -f $OUT/models/$name.Q4_K_M_$tag.gguf
      /usr/bin/python3 scripts/summarize.py $OUT/logs $OUT/results > /dev/null 2>&1 || true
    done; done
    rm -f $OUT/logits/$name.eng_Latn.bin $OUT/logits/$name.hin_Deva.bin
    log "part B done: $name"
  done
fi
/usr/bin/python3 scripts/summarize.py $OUT/logs $OUT/results
log "all done"
