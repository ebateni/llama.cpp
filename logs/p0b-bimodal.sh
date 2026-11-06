#!/usr/bin/env bash
# P0b: repeat TG in separate processes to characterise the cross-process TG bimodality.
# Usage: logs/p0b-bimodal.sh [N=6]
set -u
cd "$(dirname "$0")/.."
N=${1:-6}
export ADB_SERIAL=${ADB_SERIAL:-1b531bdd} CORES=${CORES:-1,2,4} UBATCH=${UBATCH:-1024}
export PP_TOKENS=${PP_TOKENS:-1024} DEPTHS=${DEPTHS:-0,15360} REPS=${REPS:-3}
export MODELS=${MODELS:-"Phi-3.5-mini-instruct-Q4_0 Qwen3-4B-Instruct_Q4 llama-3.2-3b-instruct-q4_0"}
ROOT=$(realpath -m "${P0_ROOT:-logs/p0b-$(date +%Y%m%d-%H%M%S)}")
mkdir -p "$ROOT"
for i in $(seq 1 "$N"); do
  echo "=== [rep$i] $(date +%T)" | tee -a "$ROOT/steps.log"
  OUTDIR="$ROOT/rep$i" ./logs/llama.cpp-build-and-test.sh --no-build --only-perf --split row
  echo "=== [rep$i] rc=$? $(date +%T)" | tee -a "$ROOT/steps.log"
done
for f in "$ROOT"/rep*/results.tsv; do
  awk -F'\t' -v r="$(basename "$(dirname "$f")")" 'NR>1 && $1!="" {print $1"\t"$2"c\td"$12"\t"r"\tPP "$7"\tTG "$8}' "$f"
done | sort -k1,1 -k2,2 -k3,3 -k4,4V > "$ROOT/tg-by-process.tsv"
column -t -s$'\t' "$ROOT/tg-by-process.tsv"
