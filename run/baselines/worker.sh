#!/bin/bash
# Runs on the GPU machine. Takes jobs one at a time from a queue file (tab-separated: name, seed, util, model, input, rows, args) and runs
# each on the given GPU. Stops when the queue is empty or $STATE/STOP exists. usage: worker.sh <gpu> <queue file>
# Variables: BL (working folder), TOOLS (folder holding these scripts, bl_launcher.py, the package list
#   env/pip_freeze_rented_gpu.txt and a git bundle of the repository), QUEUES (folder holding queues/*.txt), STATE (folder
#   for the lock, stop and progress files). On the run machine these were fixed folders under the root account; they are
#   written as variables here, and the scripts were not run again in this form.
: "${BL:?}" "${TOOLS:?}"
gpu=$1; Q=$2
while [ ! -f $STATE/STOP ]; do
  job=$(flock $QUEUESueue.lock bash -c "j=\$(head -1 $Q); [ -n \"\$j\" ] && sed -i 1d $Q; echo \"\$j\"")
  [ -z "$job" ] && break
  IFS=$'\t' read -r name seed util model inp rows args <<< "$job"
  echo "gpu$gpu start $name $(date -u +%H:%M:%S)" >> $STATE/chain.txt
  bash $TOOLS/run_one.sh "$name" $gpu "$seed" "$util" "$model" "$BL/data/eval_data/$inp" "$rows" $args > $BL/out/job_$name.out 2>&1
  echo "gpu$gpu end $name rc=$? $(date -u +%H:%M:%S)" >> $STATE/chain.txt
done
echo "gpu$gpu worker done $(basename $Q) $(date -u +%H:%M:%S)" >> $STATE/chain.txt
