#!/bin/bash
L=~/v3_logs
echo "### files"; ls $L | wc -l; ls $L
for f in $L/*.log; do
  n=$(basename $f .log)
  case $n in
    *IJB*|*tinyface*) continue;;
  esac
  echo; echo "=== $n"
  tail -n 14 $f | cut -c1-200
done
for f in $L/*tinyface.csv; do echo; echo "=== $(basename $f)"; head -n 6 $f; done
for f in $L/*IJB*.txt; do echo; echo "=== $(basename $f)"; cat $f | cut -c1-200; done
