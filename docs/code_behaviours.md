# Further behaviours of the released Self-RAG code (commit 1fcdc42)

This list belongs to Appendix G of the paper. It holds 36 behaviours of the official repository
`AkariAsai/self-rag` at commit `1fcdc420e48f50a7d7ab1ece5494221b93252e99` that **the runs of the paper do not
exercise or that change no number in the paper**. The seven behaviours that the paper measures are in its
Table G1, with the date each entered the code.

Read it with these limits in mind.

- **It is a list of code readings, not of errors in the published results.** Most rows are paths that fail for
  some inputs, arguments that are accepted and not used, and differences between README commands and the paper's
  settings. Research code that is refactored for release often has such rows. Nothing here says how the published
  numbers were produced.
- **How each row was established.** Each was shown on 2026-12-24 by executing the official lines against a stub
  model (a fake inference engine that returns chosen token ids, texts and log-probabilities), except rows marked †,
  which rest on reading fixed text. A stub shows what the lines do for a given output. It does not show how often
  a model produces that output. The stub harness runs lines of the official code and needs a checkout of it; it is
  not part of this repository, so the rows are to be checked by reading the code at the commit.
- **The baseline rows (BL).** Six rows concern `run_baseline_lm.py`. The paper ran this script, unedited, with
  three Llama-2 models (Section 8 and Appendix L of the paper; `outputs/per_question/baselines/`), so these rows
  are now measured: Tables L1 to L3. A third configuration (Tables L10 to L15) runs a patched copy of the
  script and measures the effect of its cut at the first blank line. It is not known whether the published baseline numbers were produced
  with this script or with its defaults, and these rows say nothing about how they were produced.
- **"Reported"** refers to the official repository's issues, comments and pull requests, searched in full text
  (94 issues, 222 comments, 12 pull requests on 2026-12-25). "None" means none there.

SF, LF, BL: the short-form script (`run_short_form.py`), the long-form script (`run_long_form_static.py`) and the
baseline script (`run_baseline_lm.py`).

| Where | Behaviour | Reported |
|---|---|---|
| SF | A missing retrieval-token id would raise an error; this does not occur on the pinned stack | None |
| SF | Adaptive mode without a threshold reads a variable before assignment and stops (Section 7.2 and Appendix E of the paper estimate what the test would do with the one-word correction that issue proposes) | Issue 40 |
| SF | A test on the number of results, used to mean "no retrieval", misfires for always-retrieve with one passage and for adaptive mode with zero passages | Issue 50 (the error; passage count not stated) |
| SF | An empty selected answer raises an error | None |
| SF | The sequence term is the geometric mean of the probabilities of all sampled tokens, reflection tokens included | None |
| SF | Support and utility are 0 unless the model generated the corresponding token | None |
| SF | Closed-set aggregation keys on the generated string; differently written forms of one answer count as different answers | None |
| SF | The PubHealth and ARC-Challenge instructions lack a sentence of the paper's prompt table; the paper says instructions were adjusted per model | None |
| SF | The open-domain retrieval path returns the raw passage answer while other paths remove newlines; three arguments are never read | None |
| SF | The printed retrieval frequency divides by the number of keys in the results dictionary: it printed 2.5 when 20 of 20 questions retrieved (checked on three released logs by `verify/verify_paper.py`) | None |
| SF | Two fields of the saved output are never filled | None |
| LF | With reflection tokens absent from the text, the search runs one step and adaptive mode never retrieves (measured on ASQA; Appendix E of the paper) | Symptom in issue 79; the analogous short-form symptom in issue 40 |
| LF | The sequence-score flag is accepted and not passed on; on all 4,740 ASQA passage answers the score is relevance + support + 0.5 × utility (checked by `verify/verify_paper.py`) | None |
| LF | The three weight arguments are ignored; fixed values are passed | None |
| LF | A relevance token missing from the returned log-probabilities is given the value −100 as a probability | None |
| LF | The no-retrieval mode returns an unassigned variable | Not as such: a comment on issue 79 says that mode also fails |
| LF | The README's FactScore command, which gives no mode, raises an error whenever the adaptive test does not retrieve | Issues 76, 79, 101 |
| LF | The adaptive test reads decoded text; with the token present, a ratio of probabilities decides | Issue 79 (symptom) |
| LF | The beam search stores a sibling's segment in the next prompt; dormant when no node is expanded | None |
| LF | The beam search offers the same passages at every step, where the paper's algorithm retrieves again; it multiplies segment scores along a path and returns only the deepest hypotheses, which the paper leaves open | Issue 90 asks how the beam search works |
| LF | Citation numbers and saved documents go out of step after an empty or repeated segment | None for this cause |
| LF | The last character of each segment is removed; the continuation token becomes a fixed citation mark `[1]` | None |
| LF | The re-mapping of `[No Retrieval]` uses a formula other than the one in the paper's appendix | None |
| README† | Long-form settings differ from the paper: ASQA threshold 0.2 with forced retrieval against 0; 300 new tokens for FactScore against 200 | None |
| Metric | A reference given as a string, not a list, is matched character by character; latent in the four short-form files | None |
| Metric | The substring test is case-sensitive and counts a match inside a longer word (Section 5 of the paper) | Case: a comment on issue 44. Inside words: none |
| Metric | The accuracy function is called per example and compares characters | Issue 72 |
| README† | PubHealth and ARC-Challenge are scored with the substring metric | None |
| BL† | Baselines run through vLLM are sampled at temperature 0.8 with top-p 0.95, while every Self-RAG call uses temperature 0 | None |
| BL | Closed-set post-processing of baseline outputs is overwritten for every full batch | Symptoms in comments on issue 44 |
| BL | The baseline ARC-Challenge prompt does not include the answer choices | Comment on issue 44 |
| BL† | Baselines use one passage by default | None |
| BL | Baseline accuracy is a case-sensitive substring test against the first reference only | Symptoms in issues 44 and 61 |
| BL | The README names a baseline file that is not in the repository; three inputs crash the script | Issues 61 and 43, in part |
| README | Several other README commands cannot run as written | Issue 87, for one of them |
| Requirements† | Two imported packages are missing; the README asks for the latest vLLM while the file pins a version | Symptoms in issues 82 and 62 |

One note on the first BL row. Open-RAG (Islam et al., 2024, Appendix B.1) states that it used nucleus sampling with
temperature 0.8 and p = 0.95 for its open baseline models and greedy decoding for Open-RAG and Self-RAG. Sampling
baselines at those values is therefore a setting that at least one later paper adopted on purpose.

## History of the seven measured behaviours (Table G1 of the paper)

Read from the repository with `git log` and `git show` on 2026-12-25.

| Commit | Date (author time) | Title | What it did |
|---|---|---|---|
| `1e50917` | 2023-10-18 16:50 −0700 | add training, inference and data creation script | The first commit with code (the repository's first commit, `1b0865a` of 2023-10-10, holds a licence and a one-line README). `run_short_form.py` forms the retrieval ratio from log-probabilities (`score_dict[tok] = float(prob)`), passes `w_use=0.5` in the call (the command-line default is already 1.0), relabels ARC-Challenge choices and keeps the answer key. `run_long_form_static.py` fills the utility scores in a loop over the support tokens. No script sets `skip_special_tokens`; the README's quick-start example does |
| `f109462` | 2023-11-08 11:15 −0800 | fix a typo | Long-form script: `do_retrieve = True` becomes `False` where the first prediction has no `[Retrieval]` in its text. This is the bug of issue 16 and the one the first author mentions in issue 4 the same day; it does not concern citations |
| `6947748` | 2023-11-17 16:56 −0800 | remove unused parameters | Short-form script: removes `beam_width` and `max_depth` from the function signature and leaves both in the call; replaces `w_use=0.5` in the call by `w_use=args.w_use` (default 1.0) |
| `efe6da7`, merged as `2c20ff1` | 2023-12-21 | update requirements..txt and environment.yml for conda env (pull request 32) | Pins `vllm==0.2.6`, `transformers==4.36.2`, `tokenizers==0.15.0`; before it the file listed `vllm` without a version |
| `ed22968` | 2023-12-22 11:16 −0800 | update short form script | Removes `beam_width` from the call (issue 28). `max_depth` stays, which is the error of issue 39 at the pinned commit |
