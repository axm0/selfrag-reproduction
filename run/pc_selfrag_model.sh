#!/usr/bin/env bash
# Unpack a checkpoint copied from another machine into the Hugging Face cache layout, and pin numpy.
# Variables: MODEL_TAR (tar of the models--selfrag--selfrag_llama2_7b cache folder, snapshot 190261383b07);
#            WHEEL_DIR (folder holding a numpy 1.26.4 wheel; the run machine installed it offline); WORK as in pc_selfrag_setup.sh.
# With network access, `hf download selfrag/selfrag_llama2_7b --revision 190261383b0779ff66d2f95a73c7ad267d94b820`
# (older versions of huggingface_hub name the program `huggingface-cli`) and
# `uv pip install numpy==1.26.4` do the same.
set -euo pipefail
D=~/.cache/huggingface/hub/models--selfrag--selfrag_llama2_7b
rm -rf "$D"; mkdir -p "$D"; tar -C "$D" -xf "${MODEL_TAR:?set MODEL_TAR to the checkpoint tar}"
ls -la "$D/snapshots"/*/ | head -16; cat "$D/refs/main"; echo; du -sh "$D"
cd "${WORK:-$HOME/selfrag-repro}" && . .venv/bin/activate
export PATH="$HOME/.local/bin:$PATH"
uv pip install --no-index --find-links "${WHEEL_DIR:?set WHEEL_DIR to the folder with the numpy wheel}" "numpy==1.26.4" 2>&1 | tail -2
python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, torch.cuda.is_available())" 2>&1 | tail -1
uv pip freeze > pip_freeze.txt; sha256sum "$D"/snapshots/*/pytorch_model-0000*.bin | tee model.sha256
