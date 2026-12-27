#!/bin/bash
# Runs on the GPU machine. One run of the released baseline script, alone on one GPU (or sharing it when a memory share is given).
# usage: run_one.sh <name> <gpu index> <seed: plain|N> <util: default|fraction> <model repo> <input file> <rows> <script args ...>
#   seed "plain": exactly `python run_baseline_lm.py ...` (vLLM's default engine seed 0, nothing wrapped)
#   seed N:       the same script file through $TOOLS/bl_launcher.py with engine seed N
# Variables: BL (working folder), TOOLS (folder holding these scripts, bl_launcher.py, the package list
#   env/pip_freeze_rented_gpu.txt and a git bundle of the repository), QUEUES (folder holding queues/*.txt), STATE (folder
#   for the lock, stop and progress files). On the run machine these were fixed folders under the root account; they are
#   written as variables here, and the scripts were not run again in this form.
: "${BL:?}" "${TOOLS:?}"
set -uo pipefail
B=$BL; . $B/.venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
name=$1; gpu=$2; seed=$3; util=$4; model=$5; inp=$6; rows=$7; shift 7
[ -n "$name" ] || exit 9
export CUDA_VISIBLE_DEVICES=$gpu
O=$BL/out; mkdir -p $BL/out; cd $BL/self-rag/retrieval_lm
raw=$BL/out/$name.raw.jsonl
[ -e "$BL/out/${name:?}.raw.jsonl" ] && mv "$BL/out/${name:?}.raw.jsonl" "$BL/out/${name:?}.raw.jsonl.old.$(date +%s)"
[ -e "$BL/out/${name:?}.gen.jsonl" ] && mv "$BL/out/${name:?}.gen.jsonl" "$BL/out/${name:?}.gen.jsonl.old.$(date +%s)"
if [ "$seed" = plain ]; then
  cmd="python run_baseline_lm.py --model_name $model --input_file $inp --result_fp $raw $*"; extra="none (plain command; vLLM default engine seed 0, default gpu_memory_utilization 0.9)"
else
  export BL_SEED=$seed BL_GEN_LOG=$O/$name.gen.jsonl; extra="BL_SEED=$seed BL_GEN_LOG=$BL_GEN_LOG"
  if [ "$util" != default ]; then export BL_GPU_UTIL=$util; extra="$extra BL_GPU_UTIL=$util"; fi
  cmd="python $TOOLS/bl_launcher.py --model_name $model --input_file $inp --result_fp $raw $*"
fi
[ -f $O/status.txt ] && sed -i "/^$name exit=/d" $O/status.txt
rev=$(cat ~/.cache/huggingface/hub/models--$(echo $model | sed 's#/#--#')/refs/main 2>/dev/null)
start=$(date -u +%FT%TZ)
{ echo "name: $name"; echo "command: $cmd"; echo "cwd: $(pwd)"
  echo "seed: $([ "$seed" = plain ] && echo '0 (vLLM default; the script sets none)' || echo "$seed (set by bl_launcher.py)")"
  echo "env: CUDA_VISIBLE_DEVICES=$gpu HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false"
  echo "launcher_env: $extra"
  echo "gpu (index, name, uuid, memory.total, driver, memory.used before): $(nvidia-smi -i $gpu --query-gpu=index,name,uuid,memory.total,driver_version,memory.used --format=csv,noheader | tr '\n' ';')"
  echo "model: $model"; echo "model_revision: $rev"
  echo "input_file: $inp"; echo "input_sha256: $(sha256sum $inp | cut -d' ' -f1)"; echo "expected_rows: $rows"
  echo "script_sha256: $(sha256sum run_baseline_lm.py | cut -d' ' -f1)"; echo "utils_sha256: $(sha256sum utils.py | cut -d' ' -f1)"; echo "metrics_sha256: $(sha256sum metrics.py | cut -d' ' -f1)"
  echo "launcher_sha256: $([ "$seed" = plain ] && echo 'not used' || sha256sum $TOOLS/bl_launcher.py | cut -d' ' -f1)"
  echo "repo_commit: $(git rev-parse HEAD)"; echo "start_utc: $start"; } > $O/$name.info.txt
timeout ${RUN_TIMEOUT:-7200} $cmd > $O/$name.log 2>&1; rc=$?
end=$(date -u +%FT%TZ); blocks=$(grep -a -o '# GPU blocks: [0-9]*, # CPU blocks: [0-9]*' $O/$name.log | tail -1)
res=$(grep -a 'overall result' $O/$name.log | tail -1)
slim="not attempted"
if [ $rc = 0 ] && [ -f $raw ]; then
  slim=$(python $TOOLS/slim.py $raw $inp $O/$name.slim.jsonl.gz $rows 2>&1 | tail -1)
  # the script's own file repeats every passage of the input; once the reduced copy is verified it is replaced by an empty marker
  case "$slim" in *SLIM-OK) : > "$BL/out/${name:?}.raw.jsonl";; esac
fi
[ -f $O/$name.gen.jsonl ] && gzip -f $O/$name.gen.jsonl
{ echo "end_utc: $end"; echo "exit_code: $rc"; echo "cache_blocks: ${blocks:-none reported}"; echo "script_printed: $res"; echo "result_file: $slim"
  echo "tracebacks_in_log: $(grep -a -c Traceback $O/$name.log)"; } >> $O/$name.info.txt
echo "$name exit=$rc start=$start end=$end gpu=$gpu seed=$seed util=$util | $res | ${blocks:-no block line} | $slim" >> $O/status.txt
exit $rc
