#!/bin/bash
# Two lanes, two processes at a time (the GPU is shared with two TriviaQA shards, about 31 GB).
# Lane 1: defect (b) fixed, then the baseline. Lane 2: both fixed, then defect (a) fixed. Same 300 questions each.
# ("defect (a)": the utility loop, LF_FIX_UT; "defect (b)": special tokens stripped from the text, LF_KEEP_SPECIAL.)
WORK=${WORK:-$HOME/selfrag-repro}; HERE=$(cd "$(dirname "$0")" && pwd)
IN=$WORK/lf_inputs/asqa_first300.json
( LF_MEM_MIB=19400 "$HERE/lf_run.sh" asqa300_fixb 0 1 $IN; LF_MEM_MIB=16500 "$HERE/lf_run.sh" asqa300_base 0 0 $IN ) &
sleep 5
( LF_MEM_MIB=19400 "$HERE/lf_run.sh" asqa300_fixab 1 1 $IN; LF_MEM_MIB=16500 "$HERE/lf_run.sh" asqa300_fixa 1 0 $IN ) &
wait
echo "queue done $(date -u +%H:%M:%S)" >> $WORK/out_longform/status.txt
