#!/usr/bin/env bash
# Apply the patches to a checkout of AkariAsai/self-rag at commit
# 1fcdc420e48f50a7d7ab1ece5494221b93252e99 and check the results.
# usage: run/apply_patches.sh /path/to/self-rag        (run from the repository root)
# Produces retrieval_lm/run_short_form.py (patched), run_short_form_logged.py and run_long_form_logged.py.
set -euo pipefail
SRC=${1:?usage: run/apply_patches.sh /path/to/self-rag}
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$SRC"
[ "$(git rev-parse HEAD)" = 1fcdc420e48f50a7d7ab1ece5494221b93252e99 ] || echo "WARNING: checkout is not at the recorded commit"
sum() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
[ "$(sum retrieval_lm/run_short_form.py)" = 39bc137ec99c736b513e8da7eb16653a815088a6c89feb463ebd32adcefb51da ] \
  || { echo "run_short_form.py is not the official file (already patched?)"; exit 1; }
cp retrieval_lm/run_short_form.py retrieval_lm/run_short_form_logged.py
patch -s retrieval_lm/run_short_form_logged.py < "$HERE/patches/run_short_form_logged.diff"
patch -s -p1 < "$HERE/patches/patch_local.diff"
[ "$(sum retrieval_lm/run_short_form.py)" = 46d1dbfba4bb72cef3e70c1fb1db3fd9b89cf0712d202cfc386e5456d1dd7ad6 ] || { echo "patched script differs"; exit 1; }
[ "$(sum retrieval_lm/run_short_form_logged.py)" = 42e6d5ece8b53de2a079d7141eb5ad04fe30e64cc306f5f5d55a63da4114d9ac ] || { echo "logging copy differs"; exit 1; }
[ "$(sum retrieval_lm/run_long_form_static.py)" = 3bdaecd4dfc92b40b8541ade08ed1c053e22e965738e14ac5069ced851cc3acc ] \
  || { echo "run_long_form_static.py is not the file the long-form diff was made from"; exit 1; }
cp retrieval_lm/run_long_form_static.py retrieval_lm/run_long_form_logged.py
patch -s retrieval_lm/run_long_form_logged.py < "$HERE/patches/run_long_form_logged.diff"
[ "$(sum retrieval_lm/run_long_form_logged.py)" = 048950428e5ddc19ee048034ab5f59caa7451b6ef85ea4d84107fe98f0012cf9 ] || { echo "long-form logging copy differs"; exit 1; }
echo "patches applied; the three files match patches/SHA256SUMS"
