# New MS Lesion Detection on Longitudinal MRI

**Wassim Shams — American University of Beirut | VIP (AI in Neuroradiology), Fall 2026–2027**

## Project overview

This semester project investigates whether a paired-input 3D neural network can detect newly appearing multiple sclerosis (MS) lesions by comparing baseline and follow-up FLAIR MRI. The work started from a Krüger et al. (2020)-inspired shared-weight encoder and progressed through hyperparameter tuning, a fixed-cohort baseline, lesion-centered patch sampling, and a multiscale dilated decoder.

## Where to start

| Stage | Folder | What to review |
|---|---|---|
| 1 | [Model reproduction](code/01_reproduction/) | Initial paired-input network |
| 2 | [Initial training and speed](code/02_initial_training/) | Pilot training and runtime diagnostics |
| 3 | [Hyperparameter tuning](code/03_hyperparameter_tuning/) | Grid search and adaptive Bayesian/Optuna search |
| 4 | [v001 baseline](code/04_baseline_v001/) | Fixed 50/10/40 split, baseline model and strict checkpoint audit |
| 5 | [v002 sampling](code/05_sampling_v002/) | Patch diagnostics, lesion-centered sampling grid, 70% TEST |
| 6 | [v003 decoder](code/06_decoder_v003/) | Multiscale dilated decoder and controlled validation comparison |
| 7 | [v003b combined model](code/07_combined_v003b/) | Executed 70% sampling + dilated decoder |
| 8 | [Visualization](code/08_visualization/) | Export MRI comparison slices |
| 9 | [Detailed Model Comparison Workbook](results/tables/MS_Three_Model_Comparison.xlsx)
| Results | [Tables](results/tables/) · [Figures](results/figures/) | Verified aggregate evidence and plots |
| Documentation | [Source manifest](docs/source_manifest.csv) · [Running the code](docs/RUNNING.md) | Provenance and execution limitations |

## Model versions

| Model | Sampling | Decoder |
|---|---|---|
| v001 | Uniform | Original |
| v002 | Lesion-centered with tested probabilities 10%, 25%, 50%, 70% | Original |
| v003 | 25% lesion-centered | Parallel dilations 1, 2, 3 and residual fusion |
| v003b | 70% lesion-centered | Same multiscale decoder as v003 |

The pilot used 13 cases (8 TRAIN / 2 VAL / 3 TEST). The final dataset has 50 TRAIN, 10 VAL and 40 TEST cases. The common comparison uses epoch 200 with a probability threshold of 0.25.

## Main results

| Model | Mean lesion F1 | Mean voxel Dice | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| v001 | 0.4474 | 0.3170 | 58 | 14 | 126 |
| v002 (70%) | **0.5396** | 0.3818 | 72 | 18 | 112 |
| v003b (70%) | 0.4751 | **0.3942** | 67 | 27 | 117 |

![Comparison of lesion F1 and Dice](results/figures/01_test_model_performance.png)

v002 achieved the strongest lesion-level F1 and v003b the highest voxel Dice. Original v003 was evaluated separately at threshold 0.20 (F1 0.4701, Dice 0.3621); it is not directly ranked in the common-threshold table. The baseline validation audit recommended epoch 190, but completed TEST runs used epoch 200.

A manual evaluation of three selected cases found agreement for all 27 TP/FP/FN counts. One earlier tuning-validation subject appears in the final TEST cohort; the 39-case sensitivity analysis excluding that subject preserves the main model rankings. These are internal research results, not clinical validation.

## Data access and reproducibility

This repository contains privacy-cleaned archival copies of the research code and aggregate results. MRI scans, patient identifiers, private manifests, training checkpoints, and saved notebook outputs are not distributed. Some archived notebooks contain redacted patient-specific configuration placeholders and original Colab paths; they require an authorized dataset and local configuration before execution. No claim is made that these public copies can reproduce the experiment without those inputs.

See [Running the code](docs/RUNNING.md).

## Reference

Krüger et al. (2020). NeuroImage: Clinical, 28, 102445. [Original article](https://doi.org/10.1016/j.nicl.2020.102445).
