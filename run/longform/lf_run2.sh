#!/bin/bash
# Long-form (ASQA) Self-RAG run on the rented H100, README command plus the recorded deviations.
# Same as lf_run.sh plus a free-memory check, used for the baseline shards on questions 300 to 947.
# usage: lf_run2.sh <name> <fix_ut 0|1> <keep_special 0|1> <input json (absolute)>
set -uo pipefail
WORK=${WORK:-$HOME/selfrag-repro}
cd "$WORK" && . .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
name=$1; export LF_FIX_UT=$2 LF_KEEP_SPECIAL=$3; inp=$4
O=$WORK/out_longform; mkdir -p $O
# vLLM 0.2.6 sizes its cache from device-wide memory: fraction = (in use now + 7B weights + about 3 GB) / total
# LF_MEM_MIB (default 16500) = MiB this process may take; 16500 gave 248 cache blocks, 19400 gives about 590.
# A lock keeps two launches from reading the same "in use" figure; it is released once the cache is allocated.
exec 9>$WORK/lf_launch.lock; flock 9
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
# lf_run2.sh only: give up (exit 99) unless enough memory is free for this process plus LF_RESERVE_MIB
if [ $((81559-used)) -lt $(( ${LF_MEM_MIB:-16500} + ${LF_RESERVE_MIB:-0} + 500 )) ]; then flock -u 9; exit 99; fi
export VLLM_GPU_UTIL=$(python -c "print(round(($used+${LF_MEM_MIB:-16500})/81559,3))")
echo "$name start $(date -u +%H:%M:%S) used_before=${used}MiB util=$VLLM_GPU_UTIL fix_ut=$LF_FIX_UT keep_special=$LF_KEEP_SPECIAL input=$inp" >> $O/status.txt
cd self-rag/retrieval_lm
python run_long_form_logged.py \
  --model_name selfrag/selfrag_llama2_7b \
  --ndocs 5 --max_new_tokens 300 --threshold 0.2 \
  --use_grounding --use_utility --use_seqscore \
  --task asqa --input_file $inp \
  --output_file $O/$name.json --max_depth 7 --mode always_retrieve > $O/$name.log 2>&1 9>&- &
pid=$!
for t in $(seq 1 120); do grep -q -E "GPU blocks|Traceback" $O/$name.log 2>/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 2; done
sleep 3; flock -u 9
wait $pid
echo "$name exit=$? $(date -u +%H:%M:%S) $(grep -o '# GPU blocks: [0-9]*' $O/$name.log)" >> $O/status.txt
