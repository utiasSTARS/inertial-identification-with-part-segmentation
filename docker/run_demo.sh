#!/bin/bash
# Segmentation (with and without initial clustering), identification with the
# stored and with the new segmentations, comparison with Tables I, II and IV.
# Only HPS uses the parts, so OLS and GEO are not run again with the new segmentations.
# SEEDS: number of random seeds (default 1). OUT_DIR: where the results go.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${OUT_DIR:-$(mktemp -d)}"
seeds="${SEEDS:-1}"
export PYTHONUNBUFFERED=1

run() {  # run <log file> <command...>: show the end of the log if the command fails
  local log="$1"
  shift
  if ! "$@" > "$log" 2>&1; then
    tail -n 20 "$log"
    echo "[demo] RESULT: FAIL ($log)"
    exit 1
  fi
}

echo "[demo] results in $out"
echo "[demo] segmentation of the 20 objects with initial clustering"
run "$out/segment_warm.log" python "$here/demo/segment.py" --output "$out/segmentation"
echo "[demo] segmentation of the 20 objects with HTC alone"
run "$out/segment_plain.log" python "$here/demo/segment.py" --no-initial-clustering --output "$out/segmentation_htc"
stored=() rerun=()
for ((seed = 0; seed < seeds; seed++)); do
  echo "[demo] identification, seed $seed"
  run "$out/stored_$seed.log" python "$here/demo/identify.py" --seed "$seed" --output "$out/stored_$seed.pkl"
  run "$out/rerun_$seed.log" python "$here/demo/identify.py" --seed "$seed" --algorithms HPS --segmentations "$out/segmentation" --output "$out/rerun_$seed.pkl"
  stored+=("$out/stored_$seed.pkl")
  rerun+=("$out/rerun_$seed.pkl")
done
python "$here/demo/evaluate.py" --stored "${stored[@]}" --rerun "${rerun[@]}" \
  --segmentations "$out/segmentation" --log-warm "$out/segment_warm.log" --log-plain "$out/segment_plain.log"
