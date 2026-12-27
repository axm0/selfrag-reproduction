Baseline: asqa948_13b_base. Questions: 948. Intervals: 95% percentile bootstrap, 10000 resamples of questions, seed 0; differences are paired (run minus baseline).

### ALCE aggregates from ALCE's functions on the whole file

| Run | n | length | str_em | str_hit | rougeLsum | citation_rec | citation_prec |
|---|---|---|---|---|---|---|---|
| asqa948_13b_base | 948 | 26.96 | 31.65 | 8.44 | 35.93 | 58.56 | 68.67 |
| asqa948_13b_fixb | 948 | 27.14 | 31.78 | 8.54 | 35.98 | 70.43 | 71.31 |

### Per-run means with bootstrap intervals

| Metric | asqa948_13b_base | asqa948_13b_fixb |
|---|---|---|
| Answer length, words (ALCE) | 26.96 [25.57, 28.44] | 27.14 [25.69, 28.63] |
| Answer length, characters | 162.6 [153.4, 173.2] | 165.1 [155.7, 175.6] |
| str_em | 31.65 [29.73, 33.65] | 31.78 [29.79, 33.73] |
| str_hit | 8.44 [6.75, 10.34] | 8.54 [6.86, 10.34] |
| ROUGE-L (rougeLsum F1) | 35.94 [34.94, 36.96] | 35.99 [34.96, 37.01] |
| Citation marks per answer | 1.000 [1.000, 1.000] | 1.393 [1.340, 1.446] |
| Passages in the answer's docs list | 1.000 [1.000, 1.000] | 1.003 [1.000, 1.007] |
| Segments (tree nodes on chosen path) | 1.000 [1.000, 1.000] | 1.003 [1.000, 1.007] |
| Sentence groups in the chosen candidate | 1.392 [1.341, 1.445] | 1.400 [1.348, 1.454] |
| Tokens generated for the chosen candidate | 47.0 [44.8, 49.3] | 47.2 [45.1, 49.4] |
| Chosen candidate cut at 300 tokens (share) | 0.003 [0.000, 0.007] | 0.003 [0.000, 0.007] |
| Rank of chosen passage (0 = top retrieved) | 1.293 [1.210, 1.379] | 1.291 [1.206, 1.377] |
| Utility score of chosen candidate | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| Answers containing reflection-token text (share) | 0.000 [0.000, 0.000] | 0.006 [0.002, 0.012] |
| Citation recall (ALCE NLI) | 58.56 [55.69, 61.36] | 70.43 [67.72, 73.13] |
| Citation precision (ALCE NLI) | 68.67 [65.72, 71.62] | 71.31 [68.55, 74.07] |

### Paired differences from the baseline (run minus baseline)

| Metric | asqa948_13b_fixb |
|---|---|
| Answer length, words (ALCE) | +0.18 [+0.03, +0.42] |
| Answer length, characters | +2.6 [+1.6, +4.0] |
| str_em | +0.12 [+0.00, +0.33] |
| str_hit | +0.11 [+0.00, +0.32] |
| ROUGE-L (rougeLsum F1) | +0.05 [+0.00, +0.12] |
| Citation marks per answer | +0.393 [+0.342, +0.448] |
| Passages in the answer's docs list | +0.003 [+0.000, +0.007] |
| Segments (tree nodes on chosen path) | +0.003 [+0.000, +0.007] |
| Sentence groups in the chosen candidate | +0.007 [+0.000, +0.019] |
| Tokens generated for the chosen candidate | +0.2 [+0.0, +0.6] |
| Chosen candidate cut at 300 tokens (share) | +0.000 [+0.000, +0.000] |
| Rank of chosen passage (0 = top retrieved) | -0.002 [-0.005, +0.000] |
| Utility score of chosen candidate | +0.0000 [+0.0000, +0.0000] |
| Answers containing reflection-token text (share) | +0.006 [+0.002, +0.012] |
| Citation recall (ALCE NLI) | +11.87 [+10.40, +13.33] |
| Citation precision (ALCE NLI) | +2.64 [+1.70, +3.59] |

### Counts against the baseline

| Count (of 948 questions) | asqa948_13b_fixb |
|---|---|
| Final output differs at all | 238 |
| Final output differs after removing citation marks (ALCE remove_citations) | 29 |
| Chosen passage differs | 2 |
| Number of citation marks differs | 238 |
| str_em differs | 2 |
| ROUGE-L differs | 18 |
| Any candidate's reflection-token id sequence (with positions) differs | 3 |
| Any candidate's text differs after deleting special-token strings | 3 |
| Any candidate's relevance+support part of the score differs by more than 1e-6 | 0 |

### Retrieval and tree search, per run

| Quantity | asqa948_13b_base | asqa948_13b_fixb |
|---|---|---|
| Questions | 948 | 948 |
| Candidate generations (questions x passages) | 4740 | 4755 |
| Candidates whose TEXT contains any reflection token | 0 | 4755 |
| `[Retrieval]` tokens generated (token ids, all candidates) | 0 | 0 |
| `[No Retrieval]` tokens generated (token ids, all candidates) | 4 | 4 |
| Candidates entering the `[No Retrieval]` text branch (line 106) | 0 | 4 |
| Nodes expanded below the root (a second retrieval step) | 0 | 3 |
| Questions with tree depth above 1 | 0 | 3 |
| Segments in final answers (tree nodes on the chosen path) | 948 | 951 |
| Share of those segments produced by a retrieval step | 100% | 100% |
| Sentence groups in chosen candidates (1 + continuation tokens) | 1320 | 1327 |
| of which follow `[Continue to Use Evidence]` (no new retrieval) | 371 (28.1%) | 376 (28.3%) |
| Share of sentence groups that start from a retrieval step | 71.8% | 71.4% |
| Candidates with a utility token generated (share) | 0.9983 | 0.9983 |
| Mean number of keys in the utility dictionary | 2.995 | 2.995 |
| Mean utility score over all candidates | 0.0000 | 0.0000 |
| Std of utility score across a question's candidates (mean over questions) | 0.0000 | 0.0000 |
| Chosen-passage rank (rank: count) | 0: 365, 1: 231, 2: 149, 3: 115, 4: 88 | 0: 367, 1: 229, 2: 149, 3: 115, 4: 88 |
