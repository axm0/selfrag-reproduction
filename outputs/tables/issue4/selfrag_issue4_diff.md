# The public files of official issue 4 beside our ASQA runs (7B, 948 questions)

Written by `selfrag_issue4_diff.py`. The "author" and "reproduction" sides are the two sides of the public page
`https://www.diffchecker.com/HLAGTddk/` (title "author_vs_reproduction"), a third party's upload; the first reporter's file is the
attachment of the issue's opening post.

| File | Items | length | str_em | str_hit | Items whose saved passage answer holds reflection-token text | Citation marks per answer | Answers with exactly one mark |
|---|---|---|---|---|---|---|---|
| Posted by the maintainers, 2023-11-08 | | 29.829114 | 29.957806 | 8.544304 | | | |
| author_side | 948 | 29.829114 | 29.957806 | 8.544304 | 948 | 1.516 | 619 |
| reproduction_side | 948 | 30.287975 | 30.151195 | 8.860759 | 0 | 1.000 | 948 |
| first_reporter | 948 | 29.815401 | 30.050985 | 8.755274 | 0 | 1.000 | 948 |
| ours: released behaviour | 948 | not computed | not computed | not computed | 0 | 1.000 | 948 |
| ours: special tokens kept | 948 | not computed | not computed | not computed | 948 | 1.522 | 615 |
| ours: utility loop corrected | 948 | not computed | not computed | not computed | 0 | 1.000 | 948 |
| ours: both | 948 | not computed | not computed | not computed | 948 | 1.531 | 612 |

| Comparison | Same output string | Same intermediate text | Same output once citation marks are removed | Same number of marks | One output is the other with a leading fragment |
|---|---|---|---|---|---|
| ours (released behaviour) vs author_side | 594 of 948 | 0 | 897 | 619 | 0 |
| ours (released behaviour) vs reproduction_side | 736 of 948 | 736 | 736 | 948 | 0 |
| ours (released behaviour) vs first_reporter | 0 of 948 | 0 | 0 | 948 | 926 |
| ours (special tokens kept) vs author_side | 922 of 948 | 922 | 922 | 941 | 0 |
| ours (special tokens kept) vs reproduction_side | 481 of 948 | 0 | 719 | 615 | 0 |
| ours (special tokens kept) vs first_reporter | 0 of 948 | 0 | 0 | 615 | 597 |
| ours (utility loop corrected) vs author_side | 582 of 948 | 0 | 873 | 619 | 0 |
| ours (utility loop corrected) vs reproduction_side | 721 of 948 | 721 | 721 | 948 | 0 |
| ours (utility loop corrected) vs first_reporter | 0 of 948 | 0 | 0 | 948 | 906 |
| ours (both) vs author_side | 898 of 948 | 898 | 898 | 928 | 0 |
| ours (both) vs reproduction_side | 472 of 948 | 0 | 704 | 612 | 0 |
| ours (both) vs first_reporter | 0 of 948 | 0 | 0 | 612 | 589 |
| author_side vs reproduction_side | 484 of 948 | 0 | 721 | 619 | 0 |
| first_reporter vs reproduction_side | 0 of 948 | 0 | 0 | 948 | 736 |
| first_reporter vs author_side | 0 of 948 | 0 | 0 | 619 | 596 |

Our run with special tokens kept differs from the "author" side on 26 questions: on 8 the other side's passage answer is another of our candidates (a different passage was chosen), on 18 it is none of them (the generated text differs).
