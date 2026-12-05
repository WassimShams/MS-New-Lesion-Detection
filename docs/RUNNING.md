# Running the archived code

These notebooks are historical research artifacts, not a newly refactored end-to-end package. The original Colab workflow mounted Google Drive and expected authorized MRI volumes, masks, case manifests, and run-specific folders. Some paths point to an original checkpoint or cached preprocessing directory. Review each first configuration cell before running anything; training, evaluation and export modes can write results to those paths.

1. Open the appropriate notebook in Google Colab with GPU support. Install the core dependencies from requirements.txt; Google Colab already supplies its Drive integration. Exact dependency versions are not fully documented.
2. With an authorized private copy of the cohort, configure the baseline/follow-up FLAIR and GT triplets. The data manifest uses case_id, subject_id, baseline_flair, followup_flair, lesion_mask and split. Set the private Drive root, cache and output locations.
3. Where the code contains PRIVATE_CASE_* or PRIVATE_SCAN_DATE placeholders, restore the correct private configuration locally using the original authorized manifest/split. Never commit that configuration. The archival hard-coded split and embedded pilot manifest have been redacted; do not execute them with placeholders.
4. Use the chronological folders to inspect or replicate stages. Start with reproduction, then grid/Optuna tuning, baseline v001, sampling v002, decoder v003, and combined v003b. Many notebooks depend on prior saved training, checkpoint or probability outputs. Select the desired mode in the configuration cell.
5. For visualizations, use only authorized images and approved output locations.

Notebook execution outputs, unneeded notebook metadata, patient identifiers and scan dates were removed from public copies; the source manifest records original and public SHA-256 digests. The scientific source and hyperparameter logic are otherwise retained. The cleaned copies have not been rerun on the private MRI dataset. Check all data-sharing permissions before distributing research artifacts.

Aggregate tables and PNG plots in results/ were assembled from recovered research records; they are not new training runs. See the README for the comparison protocol and limitations.
