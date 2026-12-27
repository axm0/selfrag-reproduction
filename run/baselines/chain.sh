#!/bin/bash
# Runs on the GPU machine. Per GPU: queue1 alone, then two workers sharing the GPU on queue2 (launcher runs at memory share 0.45), then
# queue3 alone. usage: nohup bash $TOOLS/chain.sh <gpu count> > $STATE/chain.log 2>&1 &
# Variables: BL (working folder), TOOLS (folder holding these scripts, bl_launcher.py, the package list
#   env/pip_freeze_rented_gpu.txt and a git bundle of the repository), QUEUES (folder holding queues/*.txt), STATE (folder
#   for the lock, stop and progress files). On the run machine these were fixed folders under the root account; they are
#   written as variables here, and the scripts were not run again in this form.
: "${BL:?}" "${TOOLS:?}"
n=$1; mkdir -p $BL/out
echo "chain start $(date -u +%FT%TZ) gpus=$n" >> $STATE/chain.txt
for g in $(seq 0 $((n-1))); do
  ( bash $TOOLS/worker.sh $g $QUEUES/queue1.txt
    bash $TOOLS/worker.sh $g $QUEUES/queue2.txt & w1=$!
    sleep 20; bash $TOOLS/worker.sh $g $QUEUES/queue2.txt & w2=$!
    wait $w1 $w2
    bash $TOOLS/worker.sh $g $QUEUES/queue3.txt ) &
  sleep 2
done
wait
echo "chain end $(date -u +%FT%TZ)" >> $STATE/chain.txt
echo CHAIN-DONE >> $STATE/chain.txt
