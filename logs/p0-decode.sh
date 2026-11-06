#!/usr/bin/env bash
# P0 decode measurement: TG profiles + knob A/Bs + row vs tensor, run in sequence.
# Usage: logs/p0-decode.sh [--no-build] [--push-results] [--from STEP]
#   steps: prof prof-moe fa-select oppoll fa-split split analyze
# Each step writes logs/p0-<ts>/<step>/; a failed step is logged and the next one runs.
set -u
cd "$(dirname "$0")/.."
H=./logs/llama.cpp-build-and-test.sh
BUILD=1; PUSH=; FROM=prof
while [ $# -gt 0 ]; do
  case "$1" in
    --no-build) BUILD=0 ;;
    --push-results) PUSH=--push-results ;;
    --from) FROM=$2; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac; shift
done

export ADB_SERIAL=${ADB_SERIAL:-1b531bdd} CORES=${CORES:-1,2,4} UBATCH=${UBATCH:-1024}
export PP_TOKENS=${PP_TOKENS:-1024} DEPTHS=${DEPTHS:-0,15360}   # TG at d1k and d16k
ROOT=$(realpath -m "${P0_ROOT:-logs/p0-$(date +%Y%m%d-%H%M%S)}")
mkdir -p "$ROOT"
DENSE="llama-3.2-3b-instruct-q4_0 Qwen3-4B-Instruct_Q4 Phi-3.5-mini-instruct-Q4_0 Qwen3.5-4B-Q4 gemma-4-E2B_q4_0-it gemma-4-E4B_q4_0-it gemma-4-26B_q4_0-it"
MOE="Qwen3.5-35B-A3B-UD-Q4_K_M"
AB_MODELS="llama-3.2-3b-instruct-q4_0 Qwen3-4B-Instruct_Q4 Phi-3.5-mini-instruct-Q4_0 gemma-4-E2B_q4_0-it gemma-4-E4B_q4_0-it"
STEPS="prof prof-moe fa-select oppoll fa-split split analyze"

run() {  # run <step> <env...> -- <harness args...>
  local step=$1; shift
  local envs=()
  while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  local nb=--no-build
  [ "$BUILD" = 1 ] && nb= && BUILD=0
  echo "=== [$step] $(date +%T) ${envs[*]} $* $nb" | tee -a "$ROOT/steps.log"
  env OUTDIR="$ROOT/$step" "${envs[@]}" $H $nb --only-perf $PUSH "$@"
  local rc=$?
  echo "=== [$step] rc=$rc $(date +%T)" | tee -a "$ROOT/steps.log"
}

analyze() {
  local out="$ROOT/decode-analysis.txt" f g
  : > "$out"
  for d in "$ROOT/prof" "$ROOT/prof-moe"; do
    [ -d "$d/profile" ] || continue
    for f in $(ls "$d"/profile/bench_*_1c_*-tg.log.gz* 2>/dev/null | sed 's/\.part[0-9]*$//' | sort -u); do
      g=("$f")
      for c in 2 3 4; do
        for x in ${f/_1c_single_/_${c}c_row_}*; do [ -e "$x" ] && g+=("${x%.part*}"); break; done
      done
      python3 scripts/snapdragon/mdev-profile-analyze.py --select decode --top 15 "${g[@]}" >> "$out" 2>&1
      echo >> "$out"
    done
  done
  echo "analysis -> $out"
}

go=0
for s in $STEPS; do
  [ "$s" = "$FROM" ] && go=1
  [ $go = 1 ] || continue
  case $s in
    prof)      run prof      REPS=1 MODELS="$DENSE" -- --split row --hex-profile-tg 3 ;;
    prof-moe)  run prof-moe  REPS=1 MODELS="$MOE"   -- --split row --hex-profile-tg 1 ;;
    fa-select) run fa-select REPS=5 MODELS="$AB_MODELS" AB_VAR=GGML_HEXAGON_FA_SELECT AB=2,1 -- --split row ;;
    oppoll)    run oppoll    REPS=5 MODELS="$AB_MODELS" AB_VAR=GGML_HEXAGON_OPPOLL    AB=0,1 -- --split row ;;
    fa-split)  run fa-split  REPS=5 MODELS="$AB_MODELS" AB_VAR=GGML_HEXAGON_FA_SPLIT  AB=1,0 -- --split row ;;
    split)     run split     REPS=5 MODELS="Phi-3.5-mini-instruct-Q4_0 Qwen3-4B-Instruct_Q4" -- --split row,tensor ;;
    analyze)   analyze ;;
  esac
done
echo "done: $ROOT (steps.log, */results.tsv, decode-analysis.txt)"
