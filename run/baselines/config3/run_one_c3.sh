#!/bin/bash
# Runs on the GPU machine. One greedy run of the patched script, alone on one GPU.
# usage: run_one_c3.sh <name> <gpu index> <model repo> <input file> <rows> <script args ...>
# Variables: BL (working folder) and TOOLS (folder holding these scripts), as in ../run_one.sh; written as variables here,
#   and the script was not run again in this form.
# The token A,B,C,D in the args stands for the one argument "A B C D" (--choices is space-separated).
set -uo pipefail
: "${BL:?}" "${TOOLS:?}"
B=$BL; . $B/.venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
name=$1; gpu=$2; model=$3; inp=$4; rows=$5; shift 5
[ -n "$name" ] || exit 9
export CUDA_VISIBLE_DEVICES=$gpu
O=$BL/out; mkdir -p $O; cd $B/self-rag/retrieval_lm
raw=$O/$name.raw.jsonl
[ -e "$O/$name.info.txt" ] && { mkdir -p $O/old; mv $O/$name.* $O/old/; }
args=(); for t in "$@"; do [ "$t" = "A,B,C,D" ] && t="A B C D"; args+=("$t"); done
export BL_GEN_LOG=$O/$name.gen.jsonl
cmd=(python $TOOLS/bl_launcher_c3.py --model_name "$model" --input_file "$inp" --result_fp "$raw" "${args[@]}")
rev=$(cat ~/.cache/huggingface/hub/models--$(echo $model | sed 's#/#--#')/refs/main 2>/dev/null)
start=$(date -u +%FT%TZ)
{ echo "name: $name"; echo "command: $(printf '%q ' "${cmd[@]}")"; echo "cwd: $(pwd)"
  echo "decoding: greedy (temperature 0, top_p 1, set in run_baseline_lm_config3.py); no engine seed passed"
  echo "env: CUDA_VISIBLE_DEVICES=$gpu HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false BL_GEN_LOG=$BL_GEN_LOG"
  echo "gpu (index, name, uuid, memory.total, driver, memory.used before): $(nvidia-smi -i $gpu --query-gpu=index,name,uuid,memory.total,driver_version,memory.used --format=csv,noheader | tr '\n' ';')"
  echo "model: $model"; echo "model_revision: $rev"
  echo "input_file: $inp"; echo "input_sha256: $(sha256sum $inp | cut -d' ' -f1)"; echo "expected_rows: $rows"
  echo "script_sha256: $(sha256sum run_baseline_lm_config3.py | cut -d' ' -f1)"; echo "original_script_sha256: $(sha256sum run_baseline_lm.py | cut -d' ' -f1)"
  echo "utils_sha256: $(sha256sum utils.py | cut -d' ' -f1)"; echo "metrics_sha256: $(sha256sum metrics.py | cut -d' ' -f1)"; echo "launcher_sha256: $(sha256sum $TOOLS/bl_launcher_c3.py | cut -d' ' -f1)"
  echo "repo_commit: $(git rev-parse HEAD)"; echo "start_utc: $start"; } > $O/$name.info.txt
timeout 7200 "${cmd[@]}" > $O/$name.log 2>&1; rc=$?
end=$(date -u +%FT%TZ); blocks=$(grep -a -o '# GPU blocks: [0-9]*, # CPU blocks: [0-9]*' $O/$name.log | tail -1)
res=$(grep -a 'overall result' $O/$name.log | tail -1); slim="not attempted"
if [ $rc = 0 ] && [ -f $raw ]; then
  slim=$(python $TOOLS/slim.py $raw $inp $O/$name.slim.jsonl.gz $rows 2>&1 | tail -1)
  case "$slim" in *SLIM-OK) : > "$raw";; esac
fi
[ -f $O/$name.gen.jsonl ] && gzip -f $O/$name.gen.jsonl
{ echo "end_utc: $end"; echo "exit_code: $rc"; echo "cache_blocks: ${blocks:-none reported}"; echo "script_printed: $res"; echo "result_file: $slim"
  echo "tracebacks_in_log: $(grep -a -c Traceback $O/$name.log)"; } >> $O/$name.info.txt
echo "$name exit=$rc start=$start end=$end gpu=$gpu | $res | ${blocks:-no block line} | $slim" >> $O/status.txt
exit $rc
