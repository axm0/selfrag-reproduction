#!/bin/bash
# Merge one configuration's pieces into the 948-question file, then ALCE metrics (no model), ALCE eval.py. NLI is run separately (nli_run.sh) when the GPU has room.
# usage: finish_cfg.sh <fixa|fixb|fixab>      (the baseline pieces are merged by analysis/longform/merge_base.py)
cfg=$1
WORK=${WORK:-$HOME/selfrag-repro}; ALCE_HOME=${ALCE_HOME:-$HOME/alce}; LF_EVAL=${LF_EVAL:-$HOME/lf_eval}
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
O=$WORK/out_longform
export ASQA_FILE=${ASQA_FILE:-$WORK/eval_data/asqa_eval_gtr_top100.json}
. $ALCE_HOME/venv/bin/activate
cd $LF_EVAL && python $REPO/analysis/longform/merge_runs.py $O $cfg || exit 1
n=asqa948_$cfg; cp $O/$n.json eval/; cp $O/$n.json $O/$n.json_log.jsonl out/
python $REPO/analysis/longform/alce_items.py $ALCE_HOME/ALCE eval/$n.json 2>&1 | grep -v -i warn | tail -1
(cd $ALCE_HOME/ALCE && python eval.py --f $LF_EVAL/eval/$n.json 2>&1 | tail -1)
