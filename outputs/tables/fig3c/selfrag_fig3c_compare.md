# Original Figure 3c against the two retrieval rules

Written by `selfrag_fig3c_compare.py`. Published values: `selfrag_fig3c_published.json` (read from the vector drawing in the arXiv PDF by `selfrag_fig3c_read.py`).

## Share of questions that retrieve (%)

| Dataset | Source | 0 | 0.1 | 0.5 | 0.7 |
|---|---|---|---|---|---|
| PubHealth | Published figure | 100.0 | 100.0 | 16.0 | 0.0 |
| PubHealth | code rule, released 7B | 100.0 | 100.0 | 9.2 | 0.0 |
| PubHealth | paper rule, released 7B | 100.0 | 99.2 | 90.8 | 82.4 |
| PubHealth | code rule, released 13B | 100.0 | 100.0 | 7.3 | 0.0 |
| PubHealth | paper rule, released 13B | 100.0 | 99.6 | 92.4 | 85.4 |
| PubHealth | code rule, other checkpoint (Llama-3 8B) | 100.0 | 29.6 | 11.7 | 8.0 |
| PubHealth | paper rule, other checkpoint (Llama-3 8B) | 100.0 | 98.4 | 88.3 | 82.1 |
| PopQA | Published figure | 100.0 | 100.0 | 60.0 | 20.0 |
| PopQA | code rule, released 7B | 100.0 | 100.0 | 23.7 | 0.0 |
| PopQA | paper rule, released 7B | 100.0 | 94.3 | 76.3 | 62.5 |
| PopQA | code rule, released 13B | 100.0 | 100.0 | 18.1 | 0.0 |
| PopQA | paper rule, released 13B | 100.0 | 99.6 | 81.8 | 66.2 |
| PopQA | code rule, other checkpoint (Llama-3 8B) | 100.0 | 73.3 | 45.2 | 33.1 |
| PopQA | paper rule, other checkpoint (Llama-3 8B) | 100.0 | 86.9 | 54.5 | 39.3 |

## Accuracy relative to threshold 0 (estimate; see the script's docstring)

| Dataset | Source | 0 | 0.1 | 0.5 | 0.7 |
|---|---|---|---|---|---|
| PubHealth | Published figure (step 0.005) | 1.000 | 1.000 | 0.985 | 0.991 |
| PubHealth | Published figure (step 0.00667) | 1.000 | 1.000 | 0.980 | 0.987 |
| PubHealth | code rule, released 7B | 1.000 | 1.000 | 0.980 | 0.975 |
| PubHealth | paper rule, released 7B | 1.000 | 0.996 | 0.994 | 0.979 |
| PubHealth | code rule, released 13B | 1.000 | 1.000 | 0.959 | 0.947 |
| PubHealth | paper rule, released 13B | 1.000 | 1.000 | 0.985 | 0.977 |
| PopQA | Published figure (as printed) | 1.000 | 0.890 | 0.752 | 0.444 |
| PopQA | code rule, released 7B | 1.000 | 1.000 | 0.587 | 0.521 |
| PopQA | paper rule, released 7B | 1.000 | 0.992 | 0.934 | 0.866 |
| PopQA | code rule, released 13B | 1.000 | 1.000 | 0.540 | 0.450 |
| PopQA | paper rule, released 13B | 1.000 | 0.999 | 0.909 | 0.820 |

The other checkpoint does not retrieve for every question at 0.2, so its saved run has no answer with retrieval for the rest and no accuracy estimate is made for it.
