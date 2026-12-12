#!/bin/bash
# Run this in Ubuntu (WSL) once. It copies your helper scripts and test logs into this repository folder.
# Usage:  bash collect_from_wsl.sh /path/to/this/repo/folder
DEST=${1:-.}
mkdir -p "$DEST/scripts_from_wsl" "$DEST/results/logs"
for f in ~/make_noisy_hq.py ~/run_hq.sh ~/run_scale.sh ~/run_tiny_scale.sh ~/train_v2.sh ~/run_all_v2.sh ~/run_v3_all.sh ~/show_v3.sh; do
  [ -f "$f" ] && cp "$f" "$DEST/scripts_from_wsl/" && echo "copied $f" || echo "not found: $f"
done
for d in ~/hq_logs ~/tiny_logs ~/v2_logs ~/v3_logs; do
  [ -d "$d" ] && mkdir -p "$DEST/results/logs/$(basename $d)" && cp "$d"/*.log "$d"/*.csv "$d"/*.txt "$d"/*.json "$DEST/results/logs/$(basename $d)/" 2>/dev/null && echo "copied $d"
done
# training logs of the finished runs (text only, no checkpoints)
for r in arcface_tinyface_aligned arcface_v2 arcface_v3; do
  [ -f ~/PETALface/runs/$r/training.log ] && mkdir -p "$DEST/results/logs/train_$r" && cp ~/PETALface/runs/$r/training.log "$DEST/results/logs/train_$r/" && echo "copied training log $r"
done
sed -i 's/\r$//' "$DEST"/scripts_from_wsl/* 2>/dev/null
echo "done"
