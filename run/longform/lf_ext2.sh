#!/bin/bash
# Baseline (released behaviour) on the remaining ASQA questions 300-947, in two shards, started only when memory
# is free for them. (A first version also reserved memory for the two queued 300-question runs; that was
# unnecessary because each queued run takes over the memory of the larger run before it, so it was replaced
# before it had started anything and is not included.)
WORK=${WORK:-$HOME/selfrag-repro}; HERE=$(cd "$(dirname "$0")" && pwd)
O=$WORK/out_longform
launch() { name=$1; inp=$2
  while true; do
    pend=0; for j in asqa300_base asqa300_fixa; do grep -q "^$j start" $O/status.txt || pend=$((pend+1)); done
    LF_MEM_MIB=16500 LF_RESERVE_MIB=0 "$HERE/lf_run2.sh" $name 0 0 $inp; rc=$?
    [ $rc -ne 99 ] && break; sleep 10
  done; }
launch asqa_base_300_623 $WORK/lf_inputs/asqa_300_623.json &
sleep 3
launch asqa_base_624_947 $WORK/lf_inputs/asqa_624_947.json &
wait
echo "ext done $(date -u +%H:%M:%S)" >> $O/status.txt
