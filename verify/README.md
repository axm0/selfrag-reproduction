# Checking the paper's numbers

`verify_paper.py` recomputes the paper's numbers from the saved outputs, prints each next to the value in the paper, and exits with
status 1 if any check fails. It needs only numpy.

```
python verify/verify_paper.py --headline         # only prints the main results table, checks nothing, a few seconds
python verify/verify_paper.py                    # 1,253 checks from the saved outputs, about a minute
DATA_DIR=data python verify/verify_paper.py      # all 1,317 checks, three to five minutes
```

The last command also needs the evaluation files (`bash run/fetch_eval_archive.sh`). One of its checks needs three more public files;
[docs/reproducing.md](../docs/reproducing.md) says where they come from. Checks whose files are missing are printed as SKIPPED.

The script shares no code with `analysis/`, apart from the list of patterns for removed answers. It also checks every file in `outputs/`, `fixes/` and `data/` against `MANIFEST.sha256`;
after changing one on purpose, run `python verify/make_manifest.py`.

What it can't tell you:

- **Whether the GPU runs were right.** It starts from their saved outputs.
- **Whether the ASQA scores of single questions are right.** Those came from the ALCE toolkit on a GPU. The script recomputes the
  averages and intervals from them.
- **Whether the evaluation files are the authors' own.** It only checks that they are the copy we used.
- **What the official code does, or what other papers report.** Those are typed in or were read by hand.

The script and the analysis come from the same project, so their agreement is not an independent replication.
