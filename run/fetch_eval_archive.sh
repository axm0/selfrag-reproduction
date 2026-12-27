#!/usr/bin/env bash
# Download the evaluation archive used in every run of this study and check its SHA-256.
# The copy used is a THIRD-PARTY mirror on Hugging Face (dataset repository JIM-Zhangxw/eval_self_rag,
# revision 6c6824acd43dadd76f8d63f5d087960a3d6534fe), not the authors' own link. The official link in the
# Self-RAG README is Google Drive file id 1TLKhWjez63H4uBtgCxyoyJsZi-IMgnDb; on 2026-12-24 it could not be
# fetched, so the two have not been compared. The archive has no stated licence: do not redistribute it.
# The dataset is public: no access token is needed. The download leaves a .cache folder beside the archive.
# usage: run/fetch_eval_archive.sh [DEST]     (DEST defaults to $DATA_DIR/selfrag_eval_mirror, DATA_DIR to ./data)
set -euo pipefail
DEST=${1:-${DATA_DIR:-data}/selfrag_eval_mirror}; mkdir -p "$DEST"
python - "$DEST" <<'PY'
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download("JIM-Zhangxw/eval_self_rag", "eval_data.zip", repo_type="dataset",
                      revision="6c6824acd43dadd76f8d63f5d087960a3d6534fe", local_dir=sys.argv[1]))
PY
sum() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
[ "$(sum "$DEST/eval_data.zip")" = 66c5e031ba8a53503b7b0af638c9fcbf26d648f0f6ad3c4ffe526b3b0e2ff226 ] || { echo "SHA-256 mismatch"; exit 1; }
(cd "$DEST" && unzip -q -o eval_data.zip)
echo "eval_data.zip verified and unpacked under $DEST/eval_data"
