#!/usr/bin/env bash
# Short-form Self-RAG runs with the original stack (first queue; unlogged script). README commands, unchanged except:
#   - HF offline mode (the checkpoint was copied from another machine's Hugging Face cache, snapshot 190261383b07)
#   - numpy pinned to 1.26.4 (torch 2.1.2 does not load with numpy 2.x)
# Needs run/apply_patches.sh to have been applied to $WORK/self-rag. Variable: WORK (default $HOME/selfrag-repro).
# usage: pc_selfrag_run.sh smoke | full
set -uo pipefail
cd "${WORK:-$HOME/selfrag-repro}" && . .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_GPU_UTIL=0.97
mkdir -p out; cd self-rag/retrieval_lm
run() { python run_short_form.py --model_name selfrag/selfrag_llama2_7b --threshold 0.2 --metric match \
          --use_groundness --use_utility --use_seqscore "$@"; }
if [ "${1:-smoke}" = smoke ]; then
  head -20 ../../eval_data/popqa_longtail_w_gs.jsonl > ../../out/popqa_smoke.jsonl
  /usr/bin/time -v -o ../../out/smoke.time bash -c "$(declare -f run); run --input_file ../../out/popqa_smoke.jsonl --mode adaptive_retrieval --max_new_tokens 100 --ndocs 10 --output_file ../../out/popqa_smoke.json" > ../../out/popqa_smoke.log 2>&1
  echo "smoke exit=$?"; tail -5 ../../out/popqa_smoke.log; grep -E "Elapsed|Maximum resident" ../../out/smoke.time; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
else
  date > ../../out/full_started.txt
  run --input_file ../../eval_data/popqa_longtail_w_gs.jsonl --mode adaptive_retrieval --max_new_tokens 100 --ndocs 10 --output_file ../../out/popqa_adaptive.json > ../../out/popqa_adaptive.log 2>&1; echo "popqa exit=$?" >> ../../out/full_status.txt
  run --input_file ../../eval_data/arc_challenge_processed.jsonl --max_new_tokens 50 --ndocs 5 --task arc_c --output_file ../../out/arc_c.json > ../../out/arc_c.log 2>&1; echo "arc_c exit=$?" >> ../../out/full_status.txt
  run --input_file ../../eval_data/health_claims_processed.jsonl --max_new_tokens 50 --ndocs 5 --task fever --output_file ../../out/pubhealth.json > ../../out/pubhealth.log 2>&1; echo "pubhealth exit=$?" >> ../../out/full_status.txt
  run --input_file ../../eval_data/triviaqa_test_w_gs.jsonl --mode adaptive_retrieval --max_new_tokens 100 --ndocs 10 --output_file ../../out/triviaqa_adaptive.json > ../../out/triviaqa_adaptive.log 2>&1; echo "triviaqa exit=$?" >> ../../out/full_status.txt
  date > ../../out/full_finished.txt
fi
