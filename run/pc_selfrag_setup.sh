#!/usr/bin/env bash
# Environment setup for the original stack, as run inside WSL2 Ubuntu 24.04 on the 16 GB machine (2026-12-24).
# Variables: WORK (working folder, default $HOME/selfrag-repro); EVAL_ZIP (path of eval_data.zip, see run/fetch_eval_archive.sh).
# The evaluation archive is copied from EVAL_ZIP; its SHA-256 is printed and must equal data/EVAL_FILES.sha256.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
WORK=${WORK:-$HOME/selfrag-repro}; mkdir -p "$WORK"; cd "$WORK"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ -d .venv ] || uv venv --python 3.10 .venv
. .venv/bin/activate
uv pip install "vllm==0.2.6" "transformers==4.36.2" "tokenizers==0.15.0" "accelerate==0.25.0" "datasets==2.15.0" \
  "peft==0.7.1" "einops==0.7.0" "sacrebleu==2.4.0" "rouge_score==0.1.2" "evaluate==0.4.1" \
  tqdm spacy scikit-learn jsonlines filelock nltk sentencepiece huggingface_hub 2>&1 | tail -3
python -c "import torch, vllm, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'vllm', vllm.__version__, 'transformers', transformers.__version__)"
uv pip freeze > "$WORK/pip_freeze.txt"
[ -d self-rag ] || git clone -q https://github.com/AkariAsai/self-rag.git
git -C self-rag rev-parse HEAD | tee commit.txt
mkdir -p eval_mirror; cp -n "${EVAL_ZIP:?set EVAL_ZIP to the path of eval_data.zip}" eval_mirror/ 2>/dev/null || true
sha256sum eval_mirror/eval_data.zip | tee eval_data.sha256
[ -d eval_data ] || unzip -q -o eval_mirror/eval_data.zip -d .
ls eval_data | head -20; wc -l eval_data/*.jsonl | tail -8
python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("selfrag/selfrag_llama2_7b"))
PY
echo SETUP-DONE
