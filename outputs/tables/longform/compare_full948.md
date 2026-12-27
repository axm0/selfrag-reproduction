Baseline: asqa948_base. Questions: 948. Intervals: 95% percentile bootstrap, 10000 resamples of questions, seed 0; differences are paired (run minus baseline).

### ALCE aggregates from ALCE's functions on the whole file

| Run | n | length | str_em | str_hit | rougeLsum | citation_rec | citation_prec |
|---|---|---|---|---|---|---|---|
| asqa948_base | 948 | 29.96 | 30.09 | 8.76 | 35.77 | 50.24 | 64.03 |
| asqa948_fixa | 948 | 30.15 | 30.41 | 8.97 | 35.83 | 49.80 | 63.61 |
| asqa948_fixb | 948 | 30.01 | 30.09 | 8.76 | 35.78 | 66.88 | 67.84 |
| asqa948_fixab | 948 | 30.20 | 30.41 | 8.97 | 35.84 | 66.49 | 67.43 |

### Per-run means with bootstrap intervals

| Metric | asqa948_base | asqa948_fixa | asqa948_fixb | asqa948_fixab |
|---|---|---|---|---|
| Answer length, words (ALCE) | 29.96 [28.62, 31.30] | 30.15 [28.83, 31.50] | 30.01 [28.67, 31.37] | 30.20 [28.87, 31.54] |
| Answer length, characters | 179.0 [170.9, 187.3] | 180.3 [172.0, 188.8] | 181.3 [173.2, 189.8] | 182.6 [174.3, 191.0] |
| str_em | 30.09 [28.12, 32.08] | 30.41 [28.45, 32.44] | 30.09 [28.12, 32.12] | 30.41 [28.44, 32.38] |
| str_hit | 8.76 [6.96, 10.65] | 8.97 [7.17, 10.76] | 8.76 [6.96, 10.55] | 8.97 [7.17, 10.86] |
| ROUGE-L (rougeLsum F1) | 35.76 [34.81, 36.71] | 35.82 [34.85, 36.80] | 35.77 [34.83, 36.75] | 35.83 [34.89, 36.82] |
| Citation marks per answer | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.522 [1.469, 1.578] | 1.531 [1.478, 1.585] |
| Passages in the answer's docs list | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Segments (tree nodes on chosen path) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Sentence groups in the chosen candidate | 1.531 [1.477, 1.586] | 1.539 [1.485, 1.594] | 1.531 [1.476, 1.585] | 1.539 [1.486, 1.595] |
| Tokens generated for the chosen candidate | 52.0 [50.0, 54.1] | 52.4 [50.3, 54.5] | 52.0 [50.0, 54.1] | 52.4 [50.4, 54.5] |
| Chosen candidate cut at 300 tokens (share) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Rank of chosen passage (0 = top retrieved) | 1.478 [1.392, 1.564] | 1.487 [1.399, 1.574] | 1.478 [1.392, 1.565] | 1.487 [1.401, 1.577] |
| Utility score of chosen candidate | 0.0000 [0.0000, 0.0000] | 0.9948 [0.9944, 0.9952] | 0.0000 [0.0000, 0.0000] | 0.9948 [0.9944, 0.9952] |
| Answers containing reflection-token text (share) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.008 [0.003, 0.015] | 0.008 [0.003, 0.015] |
| Citation recall (ALCE NLI) | 50.24 [47.41, 53.03] | 49.80 [46.99, 52.53] | 66.88 [64.00, 69.68] | 66.49 [63.68, 69.25] |
| Citation precision (ALCE NLI) | 64.03 [60.97, 66.98] | 63.61 [60.55, 66.56] | 67.84 [65.06, 70.53] | 67.43 [64.61, 70.24] |

### Paired differences from the baseline (run minus baseline)

| Metric | asqa948_fixa | asqa948_fixb | asqa948_fixab |
|---|---|---|---|
| Answer length, words (ALCE) | +0.19 [-0.13, +0.53] | +0.05 [+0.03, +0.07] | +0.24 [-0.07, +0.60] |
| Answer length, characters | +1.2 [-0.8, +3.5] | +2.3 [+2.1, +2.6] | +3.6 [+1.6, +6.0] |
| str_em | +0.32 [+0.00, +0.69] | +0.00 [+0.00, +0.00] | +0.32 [+0.02, +0.69] |
| str_hit | +0.21 [+0.00, +0.53] | +0.00 [+0.00, +0.00] | +0.21 [+0.00, +0.53] |
| ROUGE-L (rougeLsum F1) | +0.06 [-0.09, +0.22] | +0.01 [-0.02, +0.04] | +0.07 [-0.07, +0.23] |
| Citation marks per answer | +0.000 [+0.000, +0.000] | +0.522 [+0.469, +0.576] | +0.531 [+0.477, +0.585] |
| Passages in the answer's docs list | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Segments (tree nodes on chosen path) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Sentence groups in the chosen candidate | +0.008 [-0.002, +0.020] | +0.000 [+0.000, +0.000] | +0.008 [-0.002, +0.020] |
| Tokens generated for the chosen candidate | +0.4 [-0.2, +0.9] | +0.0 [+0.0, +0.0] | +0.4 [-0.2, +0.9] |
| Chosen candidate cut at 300 tokens (share) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Rank of chosen passage (0 = top retrieved) | +0.009 [-0.014, +0.033] | +0.000 [+0.000, +0.000] | +0.009 [-0.014, +0.034] |
| Utility score of chosen candidate | +0.9948 [+0.9944, +0.9952] | +0.0000 [+0.0000, +0.0000] | +0.9948 [+0.9944, +0.9952] |
| Answers containing reflection-token text (share) | +0.000 [+0.000, +0.000] | +0.008 [+0.003, +0.015] | +0.008 [+0.003, +0.015] |
| Citation recall (ALCE NLI) | -0.44 [-1.05, +0.14] | +16.64 [+15.00, +18.27] | +16.25 [+14.51, +17.98] |
| Citation precision (ALCE NLI) | -0.42 [-1.05, +0.21] | +3.81 [+2.77, +4.87] | +3.40 [+2.24, +4.57] |

### Counts against the baseline

| Count (of 948 questions) | asqa948_fixa | asqa948_fixb | asqa948_fixab |
|---|---|---|---|
| Final output differs at all | 24 | 337 | 349 |
| Final output differs after removing citation marks (ALCE remove_citations) | 24 | 26 | 50 |
| Chosen passage differs | 25 | 0 | 25 |
| Number of citation marks differs | 0 | 333 | 336 |
| str_em differs | 9 | 0 | 9 |
| ROUGE-L differs | 24 | 19 | 43 |
| Any candidate's reflection-token id sequence (with positions) differs | 0 | 0 | 0 |
| Any candidate's text differs after deleting special-token strings | 0 | 0 | 0 |
| Any candidate's relevance+support part of the score differs by more than 1e-6 | 0 | 0 | 0 |

### Retrieval and tree search, per run

| Quantity | asqa948_base | asqa948_fixa | asqa948_fixb | asqa948_fixab |
|---|---|---|---|---|
| Questions | 948 | 948 | 948 | 948 |
| Candidate generations (questions x passages) | 4740 | 4740 | 4740 | 4740 |
| Candidates whose TEXT contains any reflection token | 0 | 0 | 4740 | 4740 |
| `[Retrieval]` tokens generated (token ids, all candidates) | 0 | 0 | 0 | 0 |
| `[No Retrieval]` tokens generated (token ids, all candidates) | 2 | 2 | 2 | 2 |
| Candidates entering the `[No Retrieval]` text branch (line 106) | 0 | 0 | 1 | 1 |
| Nodes expanded below the root (a second retrieval step) | 0 | 0 | 0 | 0 |
| Questions with tree depth above 1 | 0 | 0 | 0 | 0 |
| Segments in final answers (tree nodes on the chosen path) | 948 | 948 | 948 | 948 |
| Share of those segments produced by a retrieval step | 100% | 100% | 100% | 100% |
| Sentence groups in chosen candidates (1 + continuation tokens) | 1451 | 1459 | 1451 | 1459 |
| of which follow `[Continue to Use Evidence]` (no new retrieval) | 503 (34.7%) | 511 (35.0%) | 503 (34.7%) | 511 (35.0%) |
| Share of sentence groups that start from a retrieval step | 65.3% | 65.0% | 65.3% | 65.0% |
| Candidates with a utility token generated (share) | 0.9996 | 0.9996 | 0.9996 | 0.9996 |
| Mean number of keys in the utility dictionary | 2.999 | 4.998 | 2.999 | 4.998 |
| Mean utility score over all candidates | 0.0000 | 0.9907 | 0.0000 | 0.9907 |
| Std of utility score across a question's candidates (mean over questions) | 0.0000 | 0.0074 | 0.0000 | 0.0074 |
| Chosen-passage rank (rank: count) | 0: 312, 1: 217, 2: 173, 3: 146, 4: 100 | 0: 309, 1: 217, 2: 175, 3: 145, 4: 102 | 0: 312, 1: 217, 2: 173, 3: 146, 4: 100 | 0: 309, 1: 217, 2: 175, 3: 145, 4: 102 |
