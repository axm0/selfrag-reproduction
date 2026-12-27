#!/usr/bin/env bash
# Second queue: same README commands, run with run_short_form_logged.py, which is the patched official
# script plus per-passage logging of the three critique scores (no change to generation, scoring or selection).
# Order: PopQA (to verify the logged script reproduces the unlogged run), ARC-Challenge, PubHealth, PopQA without
# retrieval, PopQA again (run-to-run spread), TriviaQA, then the two closed-set tasks without retrieval.
set -uo pipefail
cd "${WORK:-$HOME/selfrag-repro}" && . .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_GPU_UTIL=0.97
mkdir -p out2; [ -f self-rag/retrieval_lm/run_short_form_logged.py ] || { echo "run run/apply_patches.sh on $PWD/self-rag first"; exit 1; }
cd self-rag/retrieval_lm; O=../../out2; D=../../eval_data
run() { python run_short_form_logged.py --model_name selfrag/selfrag_llama2_7b --threshold 0.2 --metric match \
          --use_groundness --use_utility --use_seqscore "$@"; }
step() { name=$1; shift; [ -f $O/$name.json ] && { echo "$name already done" >> $O/status.txt; return; }
         run "$@" --output_file $O/$name.json > $O/$name.log 2>&1; echo "$name exit=$? $(date +%H:%M:%S) $(grep 'Final result' $O/$name.log | tail -1)" >> $O/status.txt; }
date > $O/started.txt
step popqa_adaptive   --input_file $D/popqa_longtail_w_gs.jsonl --mode adaptive_retrieval --max_new_tokens 100 --ndocs 10
step arc_c            --input_file $D/arc_challenge_processed.jsonl --max_new_tokens 50 --ndocs 5 --task arc_c
step pubhealth        --input_file $D/health_claims_processed.jsonl --max_new_tokens 50 --ndocs 5 --task fever
step popqa_noret      --input_file $D/popqa_longtail_w_gs.jsonl --mode no_retrieval --max_new_tokens 100 --ndocs 10
step popqa_adaptive_r2 --input_file $D/popqa_longtail_w_gs.jsonl --mode adaptive_retrieval --max_new_tokens 100 --ndocs 10
step triviaqa_adaptive --input_file $D/triviaqa_test_w_gs.jsonl --mode adaptive_retrieval --max_new_tokens 100 --ndocs 10
step arc_c_noret      --input_file $D/arc_challenge_processed.jsonl --mode no_retrieval --max_new_tokens 50 --ndocs 5 --task arc_c
step pubhealth_noret  --input_file $D/health_claims_processed.jsonl --mode no_retrieval --max_new_tokens 50 --ndocs 5 --task fever
date > $O/finished.txt
