#!/bin/bash
# Runs on the GPU machine. Pinned Self-RAG stack (+ backoff, which run_baseline_lm.py imports), the repository at the pinned commit from a
# git bundle, and the evaluation archive from the Hugging Face mirror. No token is used or needed here.
# Variables: BL (working folder), TOOLS (folder holding these scripts, bl_launcher.py, the package list
#   env/pip_freeze_rented_gpu.txt and a git bundle of the repository), QUEUES (folder holding queues/*.txt), STATE (folder
#   for the lock, stop and progress files). On the run machine these were fixed folders under the root account; they are
#   written as variables here, and the scripts were not run again in this form.
: "${BL:?}" "${TOOLS:?}"
export BL   # read by the Python block below
set -euo pipefail
mkdir -p "$BL" && cd "$BL"
echo "setup start $(date -u +%FT%TZ)"
nvidia-smi > nvidia_smi.txt; nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv,noheader | tee nvidia_smi_query.txt
(nproc; free -g | head -2; df -h "$BL" | tail -1; uname -r; head -2 /etc/os-release) > machine.txt 2>&1 || true
command -v uv >/dev/null || pip install -q uv 2>&1 | tail -1
export PATH="$HOME/.local/bin:$PATH"; uv --version
[ -d .venv ] || uv venv -q --python 3.10 .venv
. .venv/bin/activate
uv pip install -q -r $TOOLS/pip_freeze_rented_gpu.txt 2>&1 | tail -3
uv pip freeze > pip_freeze_pinned_only.txt
diff <(sort $TOOLS/pip_freeze_rented_gpu.txt) <(sort pip_freeze_pinned_only.txt) > freeze_diff.txt && echo "package list identical to the pinned list of the earlier runs" || { echo "package differences:"; head -10 freeze_diff.txt; }
echo "import of backoff before installing it:"; python -c "import backoff" 2>&1 | tail -1 || true
uv pip install -q backoff 2>&1 | tail -2
uv pip freeze > pip_freeze.txt
echo "packages added to the pinned list:"; diff <(sort pip_freeze_pinned_only.txt) <(sort pip_freeze.txt) | grep '^[<>]' || true
python -c "import sys, torch, vllm, transformers, numpy, backoff, openai, jsonlines; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'vllm', vllm.__version__, 'transformers', transformers.__version__, 'numpy', numpy.__version__, 'openai', openai.__version__)"
# repository from the bundle (a git clone from github.com had failed on an earlier rented machine). To make the bundle:
#   git clone https://github.com/AkariAsai/self-rag && git -C self-rag bundle create "$TOOLS/selfrag_1fcdc42.bundle" --all
sha256sum $TOOLS/selfrag_1fcdc42.bundle
[ -d self-rag ] || git clone -q $TOOLS/selfrag_1fcdc42.bundle self-rag
git -C self-rag checkout -q 1fcdc420e48f50a7d7ab1ece5494221b93252e99; git -C self-rag rev-parse HEAD
sha256sum self-rag/retrieval_lm/run_baseline_lm.py self-rag/retrieval_lm/utils.py self-rag/retrieval_lm/metrics.py | tee repo_files.sha256
grep -q "^d2a911ca7666186ef8cdf6838791cc3a81a56b9587ffcaa781ba453939db0e9d " repo_files.sha256 || { echo "BASELINE SCRIPT HASH MISMATCH"; exit 1; }
echo "git status of the checkout (expected: empty):"; git -C self-rag status --porcelain
# evaluation archive from the mirror (public dataset, no token)
python - <<'PY'
import hashlib, json, os, urllib.request, zipfile
BL = os.environ["BL"]
from huggingface_hub import hf_hub_download
p = hf_hub_download("JIM-Zhangxw/eval_self_rag", "eval_data.zip", repo_type="dataset")
h = hashlib.sha256()
with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
info = json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/JIM-Zhangxw/eval_self_rag"))
open(BL + "/eval_archive.txt", "w").write("path %s\nsha256 %s\ndataset_revision %s\nlastModified %s\n" % (p, h.hexdigest(), info.get("sha"), info.get("lastModified")))
print(open(BL + "/eval_archive.txt").read())
assert h.hexdigest() == "66c5e031ba8a53503b7b0af638c9fcbf26d648f0f6ad3c4ffe526b3b0e2ff226", "ARCHIVE HASH MISMATCH"
print("archive SHA-256 OK")
zipfile.ZipFile(p).extractall(BL + "/data")
PY
(cd data && sha256sum eval_data/*.jsonl) | tee data.sha256
wc -l data/eval_data/popqa_longtail_w_gs.jsonl data/eval_data/triviaqa_test_w_gs.jsonl data/eval_data/triviaqa_test.jsonl data/eval_data/health_claims_processed.jsonl data/eval_data/arc_challenge_processed.jsonl
mkdir -p ~/.cache/huggingface/hub out
ln -sfn ~/.cache/huggingface/hub self-rag/retrieval_lm/.cache
echo "setup end $(date -u +%FT%TZ)"
echo SETUP-DONE
