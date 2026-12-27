#!/bin/bash
# The three fixed configurations on the remaining ASQA questions 300-947, four shards of 162 questions at a time,
# in priority order: (b) fixed, both fixed, (a) fixed. No new configuration starts after the cut-off time.
WORK=${WORK:-$HOME/selfrag-repro}; HERE=$(cd "$(dirname "$0")" && pwd)
O=$WORK/out_longform; I=$WORK/lf_inputs
CUTOFF=${CUTOFF:-0237}
for cfg in "fixb 0 1" "fixab 1 1" "fixa 1 0"; do
  set -- $cfg
  if [ $(date -u +%H%M) -gt $CUTOFF ]; then echo "ext3 $1 not started (cut-off) $(date -u +%H:%M:%S)" >> $O/status.txt; continue; fi
  for s in 300_461 462_623 624_785 786_947; do
    LF_MEM_MIB=16500 "$HERE/lf_run.sh" asqa_$1_$s $2 $3 $I/asqa_$s.json &
    sleep 2
  done
  wait
  echo "ext3 $1 done $(date -u +%H:%M:%S)" >> $O/status.txt
done
