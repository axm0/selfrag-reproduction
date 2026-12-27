#!/bin/bash
# Citation recall / precision with ALCE's NLI model, one run file after another. usage: nli_run.sh <name> [...]
# ALCE_HOME holds the scoring environment (venv/), the ALCE clone at commit 246c476 (ALCE/) and the model cache (hf/);
# LF_EVAL holds eval/<name>.json, the files to score. REPO is this repository.
ALCE_HOME=${ALCE_HOME:-$HOME/alce}; LF_EVAL=${LF_EVAL:-$HOME/lf_eval}
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
. $ALCE_HOME/venv/bin/activate
export HF_HOME=$ALCE_HOME/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $LF_EVAL
files=""; for n in "$@"; do files="$files eval/$n.json"; done
python $REPO/analysis/longform/alce_nli_items.py $ALCE_HOME/ALCE $files
echo "nli done $(date -u +%H:%M:%S) $*"
