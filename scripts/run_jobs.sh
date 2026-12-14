#!/usr/bin/env bash
# Run a list of train.py ranking configs sequentially on ONE GPU, so a freed GPU can
# auto-chew through a partition of the ranking queue without babysitting each run.
#
# Usage: bash scripts/run_jobs.sh <gpu_id> <config1.yaml> [config2.yaml ...]
# Each run: train.py --config <cfg> --cuda <gpu_id> (expandable_segments reduces fragmentation on
# the shared card). Logs to out/logs/<name>.run.log.
#
# MEM_FRACTION overrides train.py's default cap of 0.30 of the card's memory. A run that exceeds the
# cap goes out of memory even when the card has room, so set it per queue when a dataset needs more
# (ogbg-ppa, for example).
#
# PY overrides the interpreter, which is the active environment's `python` by default. A relative
# path is resolved from the repo root.
set -u
MEM_FRACTION=${MEM_FRACTION:-}
PY=${PY:-python}
EV=out/logs/_ranking_events.log
gpu=$1; shift
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
mkdir -p out/logs
for cfg in "$@"; do
  name=$(basename "$cfg" .yaml)
  echo "[run_jobs gpu$gpu] START $name $(date -u +%H:%M:%S)" | tee -a "$EV"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY" -u train.py --config "$cfg" --cuda "$gpu" \
      ${MEM_FRACTION:+--mem_fraction "$MEM_FRACTION"} > "out/logs/${name}.run.log" 2>&1
  echo "[run_jobs gpu$gpu] DONE $name exit=$? $(date -u +%H:%M:%S)" | tee -a "$EV"
done
echo "[run_jobs gpu$gpu] QUEUE DONE ($# configs)" | tee -a "$EV"
