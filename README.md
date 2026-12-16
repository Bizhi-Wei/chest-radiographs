# Radiograph priority lists under paired resizing

This archive has two uses. The summary audit runs from the aggregate files alone. The research scripts show how paired images, scores and resamples were processed and require access to the underlying study inputs. No radiographs, participant identifiers, per-image labels or scores, model weights or private review records are included.

## Recalculate the aggregate results

Extract the ZIP without editing files. In its root run

    python reproduce_summaries.py

The script needs only the Python standard library (Python 3.10 or later). It checks the SHA-256 manifest and reconstructs checkpoint choices from five validation epochs, cutoff consistency across cohorts and input grids, counts entering and leaving, paired differences, architecture means, error ranges and the centers of the Figure 2 contrasts. It writes three CSVs under rebuilt. No network or GPU is needed. It checks the supplied aggregate counts for internal consistency. Recomputing AUROCs, optimal cutoffs and unit-level intervals from individual scores requires the restricted inputs.

To verify the additional summaries in Sections 3.4 and 3.5 and Table S12, run

    python reproduce_details.py

This standard-library script writes three additional CSVs to rebuilt. primary_cutoffs_by_arm counts each primary fit once using its full-precision logit cutoff. v112_replacement_pairs compares the single and mixed exit counts at 25% capacity for each cohort, architecture and seed after epoch selection by 112-pixel validation AUROC. v112_replacement_means averages these paired differences over three seeds. These two files give differences in percentage points. The same nine pairs of fits appear in each of the three cohorts.

To regenerate the second figure with the supplied interval endpoints, install numpy, pandas and matplotlib and run

    python reproduce_figure2.py

The figure appears in rebuilt. The original rank scatter in Figure 1 uses individual scores and cannot be regenerated from aggregates. Code for it is in research/02_scripts/v28_plots.py (use --first).

## File map and units

* aggregate/original_workloads.csv and original_thresholds.csv report the primary comparison in Table 2 and Supplementary Tables S1 to S6 and S14 to S16. Each fitted model retains one 224 validation cutoff. The historical illustration is a different model using 0.345 on the probability scale. See historical_lists.csv and historical_intervals.csv for Table 1.
* The prefixes original, epoch5 and epoch112 mean selection by maximum 224 validation AUROC, final epoch and maximum 112 validation AUROC. Each comparison uses the earliest maximizing epoch when needed. No external labels enter selection. A cutoff always maximizes balanced accuracy on 224 validation scores, preferring the highest observed tied value. Each positive-minus-negative logit margin at or above its cutoff counts as positive.
* Bangladesh denotes BDCXR ages one through five. RSNA denotes the pediatric opacity-versus-normal selection. Internal denotes the inferred-group test split. The positive reference is pneumonia in BDCXR and the internal data. All counts are image counts. Group resampling is by patient in RSNA, by inferred group internally and by image in BDCXR.
* Workload files give conditional list counts with k rounded half up. For positive count p and cohort size n, p224 and p_other give positives at 224 and 112 in matched runs. In historical_lists the other grid is specified by pixels. Replaced is exits divided by k. Coverage_other is p_other/p. Precision112 is p_other/k. Relative112 divides by min(k,p). Lift112 divides precision by p/n. Differences are mixed minus single. Multiply differences of proportions by 100 for percentage points. AUROC is on its original scale. FN and FP are counts at fixed cutoffs, irrespective of k.
* paired_seed_sensitivity.csv contains model-conditional interval endpoints and descriptive ranges from 2,000 unit draws crossed with 27 ordered seed draws (Figure 2 and Table S17). Reuse of the same three pairs precludes confidence statements about new training runs. Additional files cover case mix, control transformations, exclusions and between-seed comparisons.
* threshold_audit.csv records all 54 rule-by-fit selections, including the full cutoff, validation balanced accuracy and count of maximizing observed cutoffs. paired_history.csv includes training loss, draw fingerprints, 112 exposure counts, 224 AUROC (auroc) and 112 AUROC (auroc112) at each epoch. rule_comparison.csv summarizes all three rules. The rows in epoch112_selection.csv compare the validation results of each chosen model.
* configuration.json and training_audit.csv record software, device, paired training settings, initialization fingerprints and seeds. The training protocol applies to the 18 matched fits. It does not describe the historical classifier.

## Full research pipeline with authorized inputs

Use a separate clean working copy of research. The original data providers govern access. See the manuscript for the four source references. The following project-specific inputs must be supplied independently. The split manifests, historical scores and near-duplicate decisions cannot be reconstructed from this ZIP alone.

* The cleaned source images and patient_split_manifest.csv with split, label, destination_name, patient_id and sha256.
* BDCXR age selection including images and manifest.csv with image_id, label and decoded_pixel_sha256.
* RSNA DICOM images, the mapping JSON and cohort_selection.csv with the established selection. Required fields and relative locations are in v28_inputs.py.
* Original historical predictions.csv and metadata.json in the HIST directory used by v28_inputs.py. Historical columns include image_id, model, run, pixels, label and probability. The checks are specific to the locked historical file.
* The prior near_duplicate_review_queue.csv with left, right and cross_split for the exclusion analysis.

Use a CUDA environment matching configuration.json and a JPEG-capable DICOM decoder. PyTorch uses torchvision DEFAULT ImageNet weights. Cache them before an offline run. Byte-preserve the supplied scripts and plans because the pipeline checks their digests. Run with Python assertions enabled. The following order is relative to research. Do not run in the directory of archived original fits.

    python 02_scripts/v28_inputs.py
    python 02_scripts/v28_train.py
    python 02_scripts/v28_predict.py
    python 02_scripts/v28_rank.py
    python 02_scripts/v28_checks.py
    python 02_scripts/v28_variants.py --cache-only
    python 02_scripts/v28_variants.py
    python 02_scripts/v28_depth.py
    python 02_scripts/v28_validate.py
    python 02_scripts/v29_analysis.py
    python 02_scripts/v29_epoch.py
    python 02_scripts/v29_analysis.py --epoch5
    python 02_scripts/v30_epoch.py
    python 02_scripts/v30_compare.py

The original training stage writes one selected checkpoint per fit. The second stage recovers the other six final checkpoints for the fixed-epoch sensitivity run on this system. The third replays all fits and evaluates 112 validation AUROC at every epoch. The analysis checks equality of the original selected tensors and training records during each replay. Versions and devices can affect numerical reproducibility. Exact-match checks intentionally stop a divergent replay. Summary recalculation and full data-dependent replication address different questions.
