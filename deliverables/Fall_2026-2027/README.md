# Fall 2026–2027 VIP deliverables

**Wassim Shams · American University of Beirut · VIPP 202A, AI in Neuroradiology**

The project compares baseline and follow-up FLAIR MRI scans to detect newly appearing multiple sclerosis lesions. The final comparison used 40 test cases at a probability threshold of 0.25.

| Model | Mean patient lesion F1 | Pooled lesion F1 | Mean voxel Dice | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| v001 | 0.4474 | 0.4531 | 0.3170 | 58 | 14 | 126 |
| v002 | 0.5396 | 0.5255 | 0.3818 | 72 | 18 | 112 |
| v003b | 0.4751 | 0.4820 | 0.3942 | 67 | 27 | 117 |

v002 achieved the highest lesion F1. v003b achieved the highest mean voxel Dice. Reducing false negatives on small lesions is a priority for future work.

- [Semester report](Semester_Report_Public.pdf) — complete written report, including appendices. Case labels match the comparison workbook. Individual MRI panels are available in the course submission.
- [Presentation excerpt](Presentation_Public.pdf) — repository copy with individual MRI example slides omitted.
- [Model comparison workbook](../../results/tables/MS_Three_Model_Comparison.xlsx) — case IDs replaced with Case-01 through Case-40.
- [Figures](../../results/figures/) and [result tables](../../results/tables/) — experiment results.
- [Code and reproducibility notes](../../README.md) — repository overview.

The original semester report, full presentation, recording, and research notebook are available in the course submission folder.
