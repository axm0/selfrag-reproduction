#!/bin/bash
# Runs on the GPU machine. One worker per GPU, all taking jobs from $QUEUES/queue.txt until it is empty or $STATE/STOP exists.
# usage: nohup bash $TOOLS/chain_c3.sh <gpu count> > $STATE/chain.log 2>&1 &
# Variables: BL, TOOLS, QUEUES and STATE as in ../run_one.sh. On the run machine these were fixed folders under the root
#   account; they are written as variables here, and the scripts were not run again in this form.
: "${BL:?}" "${TOOLS:?}" "${QUEUES:?}" "${STATE:?}"
n=$1; Q=$QUEUES/queue.txt; mkdir -p $BL/out
echo "chain start $(date -u +%FT%TZ) gpus=$n" >> $STATE/chain.txt
worker() {
  gpu=$1
  while [ ! -f $STATE/STOP ]; do
    job=$(flock $STATE/queue.lock bash -c "j=\$(head -1 $Q); [ -n \"\$j\" ] && sed -i 1d $Q; echo \"\$j\"")
    [ -z "$job" ] && break
    IFS=$'\t' read -r name model inp rows args <<< "$job"
    echo "gpu$gpu start $name $(date -u +%H:%M:%S)" >> $STATE/chain.txt
    bash $TOOLS/run_one_c3.sh "$name" $gpu "$model" "$BL/data/eval_data/$inp" "$rows" $args > $BL/out/job_$name.out 2>&1
    echo "gpu$gpu end $name rc=$? $(date -u +%H:%M:%S)" >> $STATE/chain.txt
  done
}
for g in $(seq 0 $((n-1))); do worker $g & sleep 2; done
wait
echo "chain end $(date -u +%FT%TZ)" >> $STATE/chain.txt; echo CHAIN-DONE >> $STATE/chain.txt
