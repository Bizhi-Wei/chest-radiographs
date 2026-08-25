# Leakage-aware evaluation of deep learning for pediatric pneumonia classification on chest radiographs



Bizhi Wei<sup>1,*</sup> ([ORCID](https://orcid.org/0009-0008-9481-3024))



<sup>1</sup> Puai Medical College, Shaoyang University, Shaoyang 422000, Hunan Province, China



<sup>*</sup>Correspondence: Bizhi Wei, Puai Medical College, Shaoyang University, Shaoyang 422000, Hunan Province, China. Email: 15619056250wbz@gmail.com. Telephone: +86 15619056250



## Abstract

**Objective:** To evaluate pediatric pneumonia classification under leakage-controlled internal validation, same-source preprocessing shift and independent adult domain shift, and to quantify frozen-threshold stability under distribution shift.

**Methods:** We audited 5,856 Kermany radiographs, removed 32 exact duplicates and split 5,824 images by inferred patient/group. ResNet18 and MobileNetV3-Small used validation-only operating thresholds and temperature scaling. Repeated group splits, a six-resolution transport sweep, a 108-image stress subset, multi-seed mitigation, and grouping-rule sensitivity were evaluated. Frozen models were tested on 15,232 adjudicated, predominantly adult radiographs from 9,188 patients.

**Results:** ResNet18 reached internal accuracy 0.9737 and ROC AUC 0.9968; regeneration reproduced MobileNetV3-Small exactly. Under 28×28 transformation, both frozen models labelled all 108 stress images pneumonia despite ROC AUC 0.9545 and 0.9035. Multi-resolution retraining recovered ranking across seeds; operating-point recovery was seed- and architecture-dependent. Ignoring patient grouping inflates accuracy by 0.9–1.8 points. On the independent cohort, ranking transferred (ROC AUC 0.8979–0.9311) while frozen-threshold specificity collapsed to 0.3617–0.6254; a single intercept fitted on 92 target-domain patients restored specificity to 0.84–0.89.

**Conclusion:** Leakage-aware evaluation produced high internal discrimination, whereas preprocessing shift and independent adult domain shift exposed a class-asymmetric operating-point collapse missed by ROC AUC yet repaired by minimal, single-parameter target-domain calibration. External pediatric clinical validation remains necessary.



**Keywords:** pediatric pneumonia; chest radiograph; data leakage; patient/group split; calibration; provenance audit; preprocessing shift; domain shift



## Introduction

Chest radiographs are widely used in the assessment of suspected pediatric pneumonia, and public datasets have enabled rapid development of image classifiers [1,2]. Yet an apparently independent image-level test set can remain correlated with training data through repeated patients, exact or near-duplicate images and processing artefacts [8,9,16]. These routes can inflate performance or encourage shortcut learning that is unrelated to pathology [10,14].

A leakage-aware study must align the resampling unit, data split and uncertainty estimate with the independent clinical unit. It must also keep model selection, threshold selection and calibration fitting within the training/validation workflow rather than treating the final test set as a tuning resource. Reporting guidance for medical-imaging and prediction-model studies likewise emphasizes transparent data provenance, partitioning, model selection and validation [12,13].

High discrimination on one internal distribution does not establish transportability. Institution, acquisition and preprocessing changes can alter score distributions even when rank ordering remains partly preserved [7,11,15]. A fixed operating threshold can therefore fail despite a respectable ROC AUC. Such stress testing is scientifically distinct from external validation, which requires appropriately independent patients and settings.

PneumoniaMNIST is a 28×28 transformed benchmark derived from the same underlying Kermany pediatric chest-radiograph collection [1,2] and does not constitute an independent external cohort. We first rebuilt the internal workflow from a clean source inventory, exact-deduplicated patient/group splits and frozen validation-derived operating parameters. After identifying PneumoniaMNIST’s same-source provenance, we performed a post hoc source-overlap audit and evaluated only confirmed transformed counterparts of internally held-out radiographs. Our objectives were to quantify trustworthy internal discrimination and calibration, assess robustness across repeated group splits, and determine how severe resolution reduction changes probabilities and threshold decisions without implying cross-institutional generalization.

Several published studies have reported strong PneumoniaMNIST performance in benchmark experiments. The MedMNIST Classification Decathlon reported PneumoniaMNIST AUC values up to 0.993 and accuracy up to 0.941, the AOC-Caps study reported AUC 0.990 and accuracy 0.931, the Quantum study reported test AUC/accuracy around 0.90/0.84 in one classical configuration, and MedMNIST v2 reported ResNet-18 (28) AUC 0.944 and accuracy 0.854 [2,17–19]. These papers describe PneumoniaMNIST as a standardized benchmark split: the source training set is divided into training and validation subsets and the source validation set is used as the test set. We found no verified paper in this set that simultaneously characterized PneumoniaMNIST as an independent external clinical cohort and documented patient-level or source-image deduplication. Accordingly, these values are treated here as benchmark/test-split performance rather than evidence of independent clinical external validation.



## Results



### Data audit and leakage-controlled cohort

A prior local working copy contained 746 label-encoded synthetic placeholder images introduced during an earlier local data-processing workflow. These files were not part of the original Kermany source collection and all results derived from that contaminated working copy were discarded, including checkpoints, thresholds, calibration outputs and manuscript values. The formal source inventory contained 5,856 real radiographs. SHA-256 hashing identified 32 redundant exact duplicates; 5,824 retained images were repartitioned by inferred patient/group (Figure 1 and Table 1).

The primary split contained 4,077 training images (1,105 NORMAL and 2,972 PNEUMONIA), 874 validation images (237 and 637) and 873 test images (237 and 636). The corresponding group counts were 2,188, 468 and 461. No inferred patient/group identifier and no SHA-256 hash crossed split boundaries. Near-duplicate screening generated 21,738 algorithmic candidate pairs, including 9,712 cross-split candidates. SSIM was calculated for the strongest 4,000 candidates after 256×256 grayscale LANCZOS resizing. No pair reached SSIM ≥0.95 or ImageNet-ResNet18 embedding cosine similarity ≥0.99. Contact sheets were generated for the top 40 cross-split and top 40 overall candidates; the project record does not establish that a separate formal human adjudication was completed.



![Figure 1](../04_reports/figures_submission_v18/main/Figure_1_workflow_v18.png)



**Figure 1.** Data provenance and evaluation workflow. (a) A contaminated prior local working copy contained 746 label-encoded synthetic placeholders introduced during an earlier local data-processing workflow. Those files were not part of the original Kermany source collection; prior checkpoints, thresholds, calibration parameters and manuscript results were discarded. The formal workflow audited 5,856 real Kermany source images, removed 32 redundant exact duplicates and assigned 5,824 retained images by inferred patient/group. (b) The post hoc PneumoniaMNIST provenance audit identified a held-out-source-matched same-source stress subset of 108 transformed images from 68 groups. This branch evaluates preprocessing and threshold stability, not independent clinical generalization.



**Table 1. Clean data audit and primary patient/group split.**

| Audit item | Images | Detail |
| --- | --- | --- |
| Prior local synthetic placeholders excluded | 746 | Not part of original Kermany source |
| Verified real source images | 5,856 | Formal source inventory |
| Redundant exact duplicates removed | 32 | SHA-256 |
| Retained real images | 5,824 | Exact-deduplicated cohort |
| Train | 4,077 | 1,105 NORMAL; 2,972 PNEUMONIA; 2,188 groups |
| Validation | 874 | 237 NORMAL; 637 PNEUMONIA; 468 groups |
| Test | 873 | 237 NORMAL; 636 PNEUMONIA; 461 groups |
| Cross-split group/hash leakage | 0/0 | Automated PASS |



### Internal held-out-test performance

At the validation-selected threshold of 0.450, ResNet18 achieved accuracy 0.9737 (0.9628–0.9839), F1 0.9818 (0.9739–0.9889), sensitivity 0.9764 (0.9640–0.9876), specificity 0.9662 (0.9417–0.9875), ROC AUC 0.9968 (0.9948–0.9985) and PR AUC 0.9988 (0.9980–0.9995) on the internal test set. MobileNetV3-Small at its validation-selected threshold of 0.345 achieved accuracy 0.9622 (0.9493–0.9741), F1 0.9741 (0.9645–0.9825), sensitivity 0.9764 (0.9634–0.9880), specificity 0.9241 (0.8907–0.9567), ROC AUC 0.9932 (0.9895–0.9963) and PR AUC 0.9976 (0.9961–0.9987) (Table 2; Figure 2a,b). All intervals used 1,000 patient/group bootstrap resamples, and all 1,000 resamples were valid. A deterministic regeneration of both primary models (full seed control, deterministic cuDNN, pinned CUBLAS workspace) reproduced MobileNetV3-Small exactly — best epoch 6, early stop at epoch 11, threshold 0.350, test accuracy 0.9656 (0.9533–0.9773) — and placed the frozen ResNet18 value at the optimistic end of its deterministic distribution: the seed-42 regeneration reached accuracy 0.9599 (0.9452–0.9720), because the original ResNet18 run was unseeded and its terminal epoch was never serialized (reproducibility verification in Methods).

Temperature scaling fitted to internal validation logits improved internal calibration. For ResNet18, Brier score/NLL/ECE changed from 0.0225/0.0817/0.0310 to 0.0215/0.0720/0.0148 at T=0.4894. For MobileNetV3-Small, the corresponding values changed from 0.0453/0.1691/0.0875 to 0.0388/0.1348/0.0509 at T=0.4774 (Table 3; Figure 2c,d).



**Table 2. Internal held-out-test performance at default and validation-selected thresholds. Values are estimates (95% patient/group bootstrap CI).**

| Model | Threshold source | Threshold | Accuracy (95% CI) | F1 (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | ROC AUC (95% CI) | PR AUC (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet18 | Default | 0.5 | 0.9725 (0.9617-0.9826) | 0.9810 (0.9731-0.9879) | 0.9733 (0.9599-0.9855) | 0.9705 (0.9471-0.9885) | 0.9968 (0.9948-0.9985) | 0.9988 (0.9980-0.9995) |
| ResNet18 | Internal validation best F1 | 0.45 | 0.9737 (0.9628-0.9839) | 0.9818 (0.9739-0.9889) | 0.9764 (0.9640-0.9876) | 0.9662 (0.9417-0.9875) | 0.9968 (0.9948-0.9985) | 0.9988 (0.9980-0.9995) |
| MobileNetV3-Small | Default | 0.5 | 0.9450 (0.9290-0.9601) | 0.9610 (0.9483-0.9722) | 0.9308 (0.9078-0.9505) | 0.9831 (0.9662-0.9961) | 0.9932 (0.9895-0.9963) | 0.9976 (0.9961-0.9987) |
| MobileNetV3-Small | Internal validation best F1 | 0.345 | 0.9622 (0.9493-0.9741) | 0.9741 (0.9645-0.9825) | 0.9764 (0.9634-0.9880) | 0.9241 (0.8907-0.9567) | 0.9932 (0.9895-0.9963) | 0.9976 (0.9961-0.9987) |



![Figure 2](../04_reports/figures_submission_v2/main/Figure_2_internal_performance.png)



**Figure 2.** Internal held-out-test discrimination and calibration. (a) ROC and (b) precision–recall curves were calculated from saved frozen-model predictions. (c,d) Reliability diagrams compare raw and validation-temperature-scaled probabilities using 10 equal-width bins; the diagonal denotes perfect calibration. Temperature was fitted only on internal validation logits.



**Table 3. Internal calibration before and after validation-fitted temperature scaling.**

| Model | Probability type | Temperature | Brier score | NLL | ECE |
| --- | --- | --- | --- | --- | --- |
| ResNet18 | raw | 1.0000 | 0.0225 | 0.0817 | 0.0310 |
| ResNet18 | temperature_scaled | 0.4894 | 0.0215 | 0.0720 | 0.0148 |
| MobileNetV3-Small | raw | 1.0000 | 0.0453 | 0.1691 | 0.0875 |
| MobileNetV3-Small | temperature_scaled | 0.4774 | 0.0388 | 0.1348 | 0.0509 |



### Resolution-dependent operating-point transport

We next evaluated whether the threshold failure observed at 28×28 pixels was specific to PneumoniaMNIST or followed a graded resolution-dependent pattern in the complete internal test set. The two frozen models were evaluated on all 873 held-out radiographs after downsampling each image to 160, 112, 64, 32 or 28 pixels and resizing it to the model input size; the 224-pixel condition was the unmodified inference pipeline. The internal-validation thresholds (0.450 for ResNet18 and 0.345 for MobileNetV3-Small) were held fixed. No transformed image was used for threshold or temperature selection.

The transport failure was strongly asymmetric by class (Table 4). At 64 pixels, ResNet18 retained ROC AUC 0.9942 but specificity fell to 0.5654, while MobileNetV3-Small retained ROC AUC 0.9810 but specificity fell to 0.2785. The corresponding HCR0 values were 0.4148 and 0.6986. At 28 pixels, specificity was 0 for both models, whereas ROC AUC remained 0.9545 for ResNet18 and 0.9035 for MobileNetV3-Small. HCR0 reached 1.0000 for both models, while HCR1 remained 0.0000. Thus, the degradation was not adequately represented by ranking metrics alone: normal-image scores crossed the frozen threshold toward PNEUMONIA before discrimination collapsed.



**Table 4. Resolution-dependent transport of the frozen operating point on the internal test set. HCR0 and HCR1 denote class-conditional harmful crossing rates.**

| Model | Resolution | BA | Specificity | Sensitivity | ROC AUC | HCR0 | HCR1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet18 | 224 | 0.9713 | 0.9662 | 0.9764 | 0.9968 | 0.0000 | 0.0000 |
| ResNet18 | 160 | 0.9639 | 0.9451 | 0.9827 | 0.9967 | 0.0218 | 0.0000 |
| ResNet18 | 112 | 0.9272 | 0.8608 | 0.9937 | 0.9967 | 0.1092 | 0.0000 |
| ResNet18 | 64 | 0.7827 | 0.5654 | 1.0000 | 0.9942 | 0.4148 | 0.0000 |
| ResNet18 | 32 | 0.5021 | 0.0042 | 1.0000 | 0.9682 | 0.9956 | 0.0000 |
| ResNet18 | 28 | 0.5000 | 0.0000 | 1.0000 | 0.9545 | 1.0000 | 0.0000 |
| MobileNetV3-Small | 224 | 0.9502 | 0.9241 | 0.9764 | 0.9932 | 0.0000 | 0.0000 |
| MobileNetV3-Small | 160 | 0.9194 | 0.8608 | 0.9780 | 0.9925 | 0.0685 | 0.0032 |
| MobileNetV3-Small | 112 | 0.8423 | 0.6878 | 0.9969 | 0.9860 | 0.2557 | 0.0000 |
| MobileNetV3-Small | 64 | 0.6392 | 0.2785 | 1.0000 | 0.9810 | 0.6986 | 0.0000 |
| MobileNetV3-Small | 32 | 0.5000 | 0.0000 | 1.0000 | 0.9161 | 1.0000 | 0.0000 |
| MobileNetV3-Small | 28 | 0.5000 | 0.0000 | 1.0000 | 0.9035 | 1.0000 | 0.0000 |

### Post hoc paired preprocessing-shift analysis

The PneumoniaMNIST provenance audit found 549 confirmed, 1 probable, 48 ambiguous and 26 unmatched mappings among 624 test images. Accepted mappings corresponded to 366 internal training images, 75 validation images and 109 test images. A post hoc deep audit re-examined the 74 unresolved mappings using four additional reconstruction variants, a frozen ResNet18 embedding channel calibrated on the confirmed matches and an unconstrained all-source embedding scan, with the prespecified thresholds unchanged. Seven mappings reached confirmed-match similarity but could not be uniquely assigned by construction: six form three content-identical duplicate pairs inside PneumoniaMNIST itself, each pair sharing one Kermany source, and one is blocked by two content-equivalent local sources. Twenty-one unmatched mappings had no plausible local counterpart (best normalized cross-correlation 0.7995 or lower across all variants), consistent with a different source-copy revision rather than proof of absent overlap; the remaining 46 mappings retain intermediate evidence and were not forced. The post hoc held-out-source-matched same-source preprocessing stress test retained 108 confirmed internal-test mappings from 68 groups: 32 NORMAL and 76 PNEUMONIA. No model, threshold or calibration parameter was selected or fitted on this subset (Figure 1b). Failure to map an image was not treated as proof that source overlap was absent. The deep audit did not modify the stress subset.

The transformation shifted ResNet18 probabilities by a mean of +0.3013 (95% CI +0.2041 to +0.4272), with median +0.0078 (IQR −0.0027 to +0.7785) and a prediction-flip rate of 0.3241 (95% CI 0.2114–0.4688). MobileNetV3-Small mean shift was +0.1233 (95% CI +0.0425 to +0.2269), median −0.0595 (IQR −0.1411 to +0.4454), and flip rate 0.2870 (95% CI 0.1869–0.4187). The transformation disproportionately shifted normal-image scores toward the pneumonia class: mean NORMAL shifts were +0.8619 and +0.5719, and 30/32 NORMAL images (93.75%) crossed each frozen threshold (Figure 3).



![Figure 3](../04_reports/figures_submission_v2/main/Figure_3_paired_probability_shift.png)



**Figure 3.** Paired probability shift after the PneumoniaMNIST 28×28 transformation. Each point links a confirmed internally held-out source radiograph to its transformed counterpart. Blue denotes NORMAL (n=32) and red denotes PNEUMONIA (n=76). The diagonal denotes no probability shift; purple vertical and horizontal lines denote the frozen internal-validation thresholds (ResNet18, 0.450; MobileNetV3-Small, 0.345). Crossing a purple line changes the fixed-threshold classification. Jitter was applied only for display.



### Repeated stratified group splits

Across five repeated stratified patient/group splits, each repeat rebuilt the partitions and reinitialized ResNet18 from ImageNet weights before training. Mean (SD) validation-threshold test performance was accuracy 0.9668 (0.0026), F1 0.9774 (0.0016), sensitivity 0.9846 (0.0072), specificity 0.9190 (0.0245), ROC AUC 0.9932 (0.0016) and PR AUC 0.9974 (0.0007) (Table 5; Figure 4). Specificity varied more than ranking metrics, highlighting operating-point sensitivity even within the source dataset.



**Table 5. ResNet18 performance across five repeated stratified patient/group splits.**

| Metric | Mean | SD | Minimum | Maximum |
| --- | --- | --- | --- | --- |
| Accuracy | 0.9668 | 0.0026 | 0.9634 | 0.9703 |
| F1 | 0.9774 | 0.0016 | 0.9753 | 0.9796 |
| Sensitivity | 0.9846 | 0.0072 | 0.9749 | 0.9937 |
| Specificity | 0.9190 | 0.0245 | 0.8819 | 0.9409 |
| ROC AUC | 0.9932 | 0.0016 | 0.9907 | 0.9949 |
| PR AUC | 0.9974 | 0.0007 | 0.9963 | 0.9981 |



![Figure 4](../04_reports/figures_submission_v2/main/Figure_4_repeated_split_performance.png)



**Figure 4.** ResNet18 performance across five repeated stratified patient/group splits. Each blue point is an independently initialized repeat; red diamonds and bars show the mean and sample standard deviation. Every repeat reconstructed train, validation and test groups and selected its operating threshold on validation predictions only.



### Aggregate same-source stress-test performance

At both 0.5 and the frozen internal-validation thresholds, both models labelled all 108 images PNEUMONIA. Thus, at the validation-derived thresholds, accuracy was 0.7037 (0.5728–0.8063), balanced accuracy 0.5000 (0.5000–0.5000), F1 0.8261 (0.7284–0.8928), sensitivity 1.0000 (1.0000–1.0000), specificity 0.0000 (0.0000–0.0000) and PPV 0.7037 (0.5728–0.8063) for both models. NPV was undefined because neither model produced a negative prediction. ResNet18 ROC AUC was 0.8553 (0.7619–0.9277) and PR AUC 0.9259 (0.8387–0.9750); MobileNetV3-Small ROC AUC was 0.9116 (0.8320–0.9643) and PR AUC 0.9644 (0.9157–0.9878) (Table 6).

Internal-validation temperature scaling did not transfer to the transformed distribution. ResNet18 raw Brier/NLL/ECE values of 0.2764/1.1573/0.2806 changed to 0.2946/2.3326/0.2953 after applying the frozen temperature. MobileNetV3-Small raw values of 0.1794/0.5259/0.1988 changed to 0.2266/0.6658/0.2216. Temperature was not refitted on PneumoniaMNIST. These results indicate that calibration parameters are distribution-dependent; they do not show that temperature scaling is intrinsically ineffective.



**Table 6. Performance on the held-out-source-matched same-source PneumoniaMNIST preprocessing stress subset.**

| Model | Threshold source | Threshold | Accuracy (95% CI) | Balanced accuracy (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | ROC AUC (95% CI) | PR AUC (95% CI) | Brier (95% CI) | ECE (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet18 | Default | 0.5 | 0.7037 (0.5728-0.8063) | 0.5000 (0.5000-0.5000) | 1.0000 (1.0000-1.0000) | 0.0000 (0.0000-0.0000) | 0.8553 (0.7619-0.9277) | 0.9259 (0.8387-0.9750) | 0.2764 (0.1807-0.3983) | 0.2806 (0.1813-0.4089) |
| ResNet18 | Internal validation best F1 | 0.45 | 0.7037 (0.5728-0.8063) | 0.5000 (0.5000-0.5000) | 1.0000 (1.0000-1.0000) | 0.0000 (0.0000-0.0000) | 0.8553 (0.7619-0.9277) | 0.9259 (0.8387-0.9750) | 0.2764 (0.1807-0.3983) | 0.2806 (0.1813-0.4089) |
| MobileNetV3-Small | Default | 0.5 | 0.7037 (0.5728-0.8063) | 0.5000 (0.5000-0.5000) | 1.0000 (1.0000-1.0000) | 0.0000 (0.0000-0.0000) | 0.9116 (0.8320-0.9643) | 0.9644 (0.9157-0.9878) | 0.1794 (0.1296-0.2468) | 0.1988 (0.1276-0.2897) |
| MobileNetV3-Small | Internal validation best F1 | 0.345 | 0.7037 (0.5728-0.8063) | 0.5000 (0.5000-0.5000) | 1.0000 (1.0000-1.0000) | 0.0000 (0.0000-0.0000) | 0.9116 (0.8320-0.9643) | 0.9644 (0.9157-0.9878) | 0.1794 (0.1296-0.2468) | 0.1988 (0.1276-0.2897) |



*Notes:* N=108 images from 68 inferred patient/groups (32 NORMAL; 76 PNEUMONIA). Thresholds were frozen internally. No PneumoniaMNIST threshold optimization or recalibration was performed. NPV is undefined because no negative predictions were produced. CIs used 1,000 patient/group bootstrap resamples.



### Exploratory mitigation analyses

Two exploratory mitigation branches were evaluated after the transport failures above. The first retrained ResNet18 from ImageNet initialization with a multi-resolution training transform that sampled one of six resolutions (224, 160, 112, 64, 32 or 28 pixels) for every training image before the standard 224-pixel input resize. No PneumoniaMNIST image or label was used for training, checkpoint selection or threshold selection; the operating threshold (0.120) was again selected on internal validation predictions only, and the serialized run used a three-epoch exploratory budget. On the internal test set, the retrained branch retained balanced accuracy between 0.9367 and 0.9615 across all six inference resolutions, including specificity 0.8861 at 28 pixels, where the frozen primary ResNet18 had specificity 0.0000 (Table 7). On the 108-image same-source stress subset, balanced accuracy rose from 0.5000 to 0.6406 (95% CI 0.5714–0.7188), specificity from 0.0000 to 0.2813 and ROC AUC from 0.8553 to 0.9979, while HCR0 fell from 1.0000 to 0.6786 and sensitivity remained 1.0000. The recovery was real but incomplete, and whether it reflected the strategy or merely its three-epoch budget was initially unresolved.

The retraining branch was therefore repeated at the full training budget under deterministic settings (fixed seeds including CUDA, deterministic cuDNN, pinned CUBLAS workspace and warn-only deterministic algorithms; up to 25 epochs with early-stopping patience 7) for both architectures. ResNet18 stopped at epoch 14 (threshold 0.195) and MobileNetV3-Small at epoch 11 (threshold 0.160). On the internal test set, the retrained ResNet18 was stable across all six inference resolutions (balanced accuracy 0.9592–0.9705), paying roughly one point of native-resolution balanced accuracy relative to the frozen primary model (0.9713). MobileNetV3-Small was stable down to 64 pixels but degraded at 28 pixels (balanced accuracy 0.8384; specificity 0.6878) (Table 8). On the 108-image stress subset, the collapse was largely resolved for ResNet18: balanced accuracy 0.9063 (0.8235–0.9681), specificity 0.8125 (0.6470–0.9362) and HCR0 0.1034 (0.0000–0.2414). MobileNetV3-Small recovered far less: balanced accuracy 0.6563 (0.5806–0.7292) and specificity 0.3125 (0.1613–0.4584).

Because the primary-seed result could itself be seed-fortuitous, the full-budget protocol was replicated with two additional deterministic seeds (42 and 446) for both architectures (Table 9). Across the three seeds, ResNet18 stress-subset balanced accuracy ranged from 0.5938 to 0.9063 (mean 0.7292, SD 0.1604), specificity from 0.1875 to 0.8125 and HCR0 from 0.1034 to 0.8065, whereas stress-subset ROC AUC remained within 0.9885–0.9979 and internal-test 28-pixel specificity within 0.8481–0.9536. MobileNetV3-Small was more seed-stable but recovered less (balanced accuracy 0.6184–0.7031, mean 0.6593, SD 0.0424). Two features are diagnostic. First, the validation-selected thresholds of the three ResNet18 seeds spanned 0.035–0.195, a 5.6-fold range, so validation-only threshold selection under resolution augmentation is itself unstable. Second, internal 28-pixel specificity was comparatively stable across ResNet18 seeds, so the residual failure concentrates on the PneumoniaMNIST-style center-crop and normalization preprocessing rather than on plain resolution reduction. The primary-seed recovery therefore sits at the optimistic end of the seed distribution.

The second branch tested whether target-domain probability recalibration can recover the operating point when transformed-domain labels are available for a group-separated calibration hold-out. The 108-image stress subset was partitioned, stratified by label at the patient/group level, into 34 calibration groups (48 images) and 34 evaluation groups (60 images; 17 NORMAL and 43 PNEUMONIA). On evaluation-group logits from the frozen primary models, the raw internal-validation thresholds again labelled every image PNEUMONIA. Temperature-only recalibration improved ResNet18 Brier score from 0.2613 to 0.1743 and ECE from 0.2658 to 0.0963 but left every decision positive. An intercept-only logit correction recovered ResNet18 specificity 0.5294 with sensitivity 0.8605 (balanced accuracy 0.6949; Brier 0.1317). MobileNetV3-Small was not rescued by either correction (balanced accuracy 0.5178 at best) (Table 10). This branch consumed same-source transformed labels; it bounds what target-domain recalibration could achieve and is not an independent validation result.

Finally, the same group-separated recalibration protocol was applied on top of each full-budget retrained branch (Table 11). For ResNet18, the retrained branch’s own validation threshold already achieved balanced accuracy 0.9412 (0.8529–1.0000) with specificity 0.8824, and neither correction materially changed the operating point. For MobileNetV3-Small, whose retraining-only balanced accuracy was 0.7059 (0.5999–0.8333) with specificity 0.4118, target-domain recalibration added a substantial increment: temperature correction reached 0.8181 (0.6715–0.9261) and intercept correction 0.8242 (0.7000–0.9259) with specificity 0.7647. Given only 60 evaluation images from 34 groups, the corrected intervals overlap the uncorrected interval, so these increments are point-estimate improvements rather than statistically separable gains. The two strategies are complementary in architecture profile: adequate-budget retraining alone sufficed for the stronger architecture, whereas the weaker one required stacking target-domain recalibration on retraining.



**Table 7. Multi-resolution augmented retraining mitigation: initial three-epoch exploratory budget. No transformed-domain image or label was used.**

| Evaluation | Resolution | BA | Specificity | Sensitivity | ROC AUC | HCR0 |
| --- | --- | --- | --- | --- | --- | --- |
| Internal test (n=873) | 224 | 0.9581 | 0.9241 | 0.9921 | 0.9966 | -- |
| Internal test (n=873) | 160 | 0.9594 | 0.9283 | 0.9906 | 0.9960 | -- |
| Internal test (n=873) | 112 | 0.9615 | 0.9325 | 0.9906 | 0.9958 | -- |
| Internal test (n=873) | 64 | 0.9565 | 0.9241 | 0.9890 | 0.9959 | -- |
| Internal test (n=873) | 32 | 0.9504 | 0.9072 | 0.9937 | 0.9956 | -- |
| Internal test (n=873) | 28 | 0.9367 | 0.8861 | 0.9874 | 0.9940 | -- |
| Stress subset (n=108) | 28 | 0.6406 | 0.2812 | 1.0000 | 0.9979 | 0.6786 |

**Table 8. Full-budget deterministic multi-resolution retraining across architectures.**

| Branch | Evaluation | Resolution | BA | Specificity | Sensitivity | ROC AUC | HCR0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet18-full | Internal test (n=873) | 224 | 0.9602 | 0.9283 | 0.9921 | 0.9971 | -- |
| ResNet18-full | Internal test (n=873) | 160 | 0.9650 | 0.9409 | 0.9890 | 0.9967 | -- |
| ResNet18-full | Internal test (n=873) | 112 | 0.9657 | 0.9409 | 0.9906 | 0.9964 | -- |
| ResNet18-full | Internal test (n=873) | 64 | 0.9705 | 0.9536 | 0.9874 | 0.9965 | -- |
| ResNet18-full | Internal test (n=873) | 32 | 0.9592 | 0.9451 | 0.9733 | 0.9950 | -- |
| ResNet18-full | Internal test (n=873) | 28 | 0.9595 | 0.9536 | 0.9654 | 0.9938 | -- |
| ResNet18-full | Stress subset (n=108) | 28 | 0.9062 | 0.8125 | 1.0000 | 0.9905 | 0.1034 |
| MobileNetV3-Small-full | Internal test (n=873) | 224 | 0.9399 | 0.8987 | 0.9811 | 0.9912 | -- |
| MobileNetV3-Small-full | Internal test (n=873) | 160 | 0.9410 | 0.8945 | 0.9874 | 0.9923 | -- |
| MobileNetV3-Small-full | Internal test (n=873) | 112 | 0.9352 | 0.8861 | 0.9843 | 0.9928 | -- |
| MobileNetV3-Small-full | Internal test (n=873) | 64 | 0.9373 | 0.8903 | 0.9843 | 0.9915 | -- |
| MobileNetV3-Small-full | Internal test (n=873) | 32 | 0.9207 | 0.8650 | 0.9764 | 0.9857 | -- |
| MobileNetV3-Small-full | Internal test (n=873) | 28 | 0.8384 | 0.6878 | 0.9890 | 0.9835 | -- |
| MobileNetV3-Small-full | Stress subset (n=108) | 28 | 0.6562 | 0.3125 | 1.0000 | 0.9178 | 0.6667 |

**Table 9. Full-budget multi-resolution retraining across three deterministic seeds: stress subset with internal-test 28-pixel specificity.**

| Architecture | Seed | Run | Epochs | Threshold | BA | Spec | Sens | ROC AUC | HCR0 | Int-28 spec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MobileNetV3-Small | 42 | mobilenet_v3_small_seed42 | 12.0 | 0.47 | 0.618421 | 0.25 | 0.986842 | 0.905428 | 0.730769 | 0.700422 |
| MobileNetV3-Small | 446 | mobilenet_v3_small_seed446 | 23.0 | 0.165 | 0.703125 | 0.40625 | 1.0 | 0.960938 | 0.551724 | 0.924051 |
| MobileNetV3-Small | 20260822 | mobilenet_v3_small | 11.0 | 0.16 | 0.65625 | 0.3125 | 1.0 | 0.917763 | 0.666667 | 0.687764 |
| ResNet18 | 42 | resnet18_seed42 | 20.0 | 0.035 | 0.6875 | 0.375 | 1.0 | 0.997944 | 0.612903 | 0.848101 |
| ResNet18 | 446 | resnet18_seed446 | 14.0 | 0.11 | 0.59375 | 0.1875 | 1.0 | 0.988487 | 0.806452 | 0.907173 |
| ResNet18 | 20260822 | resnet18 | 14.0 | 0.195 | 0.90625 | 0.8125 | 1.0 | 0.990543 | 0.103448 | 0.953586 |

**Table 10. Group-separated target-domain recalibration feasibility on the 60 evaluation-group images.**

| Model | Variant | Threshold | Specificity | Sensitivity | BA | ROC AUC | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet18 | raw frozen threshold | 0.450 | 0.0000 | 1.0000 | 0.5000 | 0.8700 | 0.2613 | 0.2658 |
| ResNet18 | target temperature p05 | 0.500 | 0.0000 | 1.0000 | 0.5000 | 0.8700 | 0.1743 | 0.0963 |
| ResNet18 | target intercept p05 | 0.500 | 0.5294 | 0.8605 | 0.6949 | 0.8700 | 0.1317 | 0.1420 |
| MobileNetV3-Small | raw frozen threshold | 0.345 | 0.0000 | 1.0000 | 0.5000 | 0.9070 | 0.1732 | 0.2071 |
| MobileNetV3-Small | target temperature p05 | 0.500 | 0.0000 | 1.0000 | 0.5000 | 0.9070 | 0.1718 | 0.1457 |
| MobileNetV3-Small | target intercept p05 | 0.500 | 0.0588 | 0.9767 | 0.5178 | 0.9070 | 0.1625 | 0.1922 |

**Table 11. Stacked mitigation on the 60 evaluation-group images: full-budget branches plus group-separated target-domain recalibration.**

| Model | Variant | Threshold | Specificity | Sensitivity | BA (95% CI) | ROC AUC | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet18-full | raw validation threshold | 0.195 | 0.8824 | 1.0000 | 0.9412 (0.8529-1.0000) | 0.9904 | 0.0375 | 0.0670 |
| ResNet18-full | target temperature p05 | 0.500 | 0.8824 | 0.9302 | 0.9063 (0.7933-0.9831) | 0.9904 | 0.0365 | 0.0674 |
| ResNet18-full | target intercept p05 | 0.500 | 0.9412 | 0.9302 | 0.9357 (0.8486-0.9907) | 0.9904 | 0.0496 | 0.0721 |
| MobileNetV3-Small-full | raw validation threshold | 0.160 | 0.4118 | 1.0000 | 0.7059 (0.5999-0.8333) | 0.9220 | 0.0950 | 0.0402 |
| MobileNetV3-Small-full | target temperature p05 | 0.500 | 0.7059 | 0.9302 | 0.8181 (0.6715-0.9261) | 0.9220 | 0.0950 | 0.0445 |
| MobileNetV3-Small-full | target intercept p05 | 0.500 | 0.7647 | 0.8837 | 0.8242 (0.7000-0.9259) | 0.9220 | 0.1012 | 0.1108 |

### Grouping-rule sensitivity of the leakage control

Because every conclusion rests on patient/group identifiers inferred from filenames, the 70/15/15 stratified split was rebuilt under two alternative inference rules with the identical subset-sum algorithm and per-class seeds, and the frozen primary checkpoints were evaluated on each variant’s test set (Table 12). The primary-rule variant reproduced the original split and all frozen-model values exactly (461 test groups; ResNet18 accuracy 0.9737, 0.9628–0.9839), validating the harness. A stricter rule that additionally merges NORMAL families by IM number alone left every conclusion unchanged: differences from the primary rule lay within bootstrap intervals (ResNet18 accuracy 0.9794, 0.9693–0.9880; 413 test groups). A loose rule that treats every image as its own group removes patient-level protection altogether: 23.6% of inferred patients (736/3,117) then span more than one split, and frozen-model test accuracy inflates from 0.9737 to 0.9920 for ResNet18 (+1.8 points; specificity 0.9662 to 0.9916) and from 0.9622 to 0.9714 for MobileNetV3-Small (+0.9 points). The leakage-controlled conclusions are therefore insensitive to a stricter inference rule, and the filename-inference assumption is bounded: ignoring it would inflate internal-test accuracy by roughly one to two points in this cohort rather than producing a qualitatively different result.



**Table 12. Grouping-rule sensitivity: frozen primary models on splits rebuilt under alternative filename-inference rules with the identical algorithm and seeds.**

| Variant | Model | Accuracy (95% CI) | Specificity | ROC AUC | Test groups |
| --- | --- | --- | --- | --- | --- |
| Primary rule | ResNet18 | 0.9737 (0.9628-0.9839) | 0.9662 | 0.9968 | 461 |
| Primary rule | MobileNetV3-Small | 0.9622 (0.9493-0.9741) | 0.9241 | 0.9932 | 461 |
| Strict (NORMAL merged by IM number) | ResNet18 | 0.9794 (0.9693-0.9880) | 0.9873 | 0.9986 | 413 |
| Strict (NORMAL merged by IM number) | MobileNetV3-Small | 0.9599 (0.9444-0.9736) | 0.9156 | 0.9919 | 413 |
| Loose (image-level groups) | ResNet18 | 0.9920 (0.9851-0.9977) | 0.9916 | 0.9994 | 873 |
| Loose (image-level groups) | MobileNetV3-Small | 0.9714 (0.9599-0.9817) | 0.9367 | 0.9956 | 873 |

### Independent predominantly adult domain-shift evaluation

The four frozen checkpoints (both primary models and both full-budget multi-resolution branches) were evaluated without any retraining, threshold adjustment or recalibration on an independent, predominantly adult cohort assembled from the RSNA Pneumonia Detection Challenge 2018 [20], a radiologist-adjudicated relabelling derived from the NIH ChestX-ray14 collection [21]. The evaluation cohort contained 15,232 images from 9,188 patients: 7,106 radiographic lung-opacity cases and 8,126 normal controls, disjoint at the patient level (Table 13). Ranking transferred to this different institution, population and acquisition pipeline: ROC AUC was 0.9311 (0.9257–0.9366) for ResNet18, 0.9274 (0.9214–0.9331) for MobileNetV3-Small, 0.9198 (0.9137–0.9260) for the multi-resolution ResNet18 branch and 0.8979 (0.8906–0.9045) for the multi-resolution MobileNetV3-Small branch, with patient-level bootstrap intervals no wider than ±0.007.

The frozen operating points did not transfer (Table 13). At the internal-validation thresholds, specificity was 0.5733 (0.5610–0.5848) for ResNet18 and 0.3617 (0.3510–0.3725) for MobileNetV3-Small, against 0.9662 and 0.9241 internally, and predicted-positive rates of 0.676 and 0.799 against a cohort prevalence of 0.467 confirmed systematic over-calling of the shifted distribution. The multi-resolution branches partially repaired the operating point on this real acquisition shift: specificity rose to 0.6254 (0.6139–0.6359) for the ResNet18 full-budget branch and to 0.5517 (0.5400–0.5627) for the MobileNetV3-Small full-budget branch, and the mean pneumonia probability assigned to normal images fell from 0.424–0.469 (primary models) to 0.264–0.289 (multi-resolution branches). The independent cohort therefore reproduces the central pattern of the controlled same-source experiments — preserved ranking with a failing frozen operating point — at a scale and independence that the same-source design cannot provide, while showing that the resolution-augmentation mitigation transfers, incompletely, to a real cross-institutional shift. The full metric set, including calibration and class-conditional score summaries, is reported in Supplementary Table S8.



**Table 13. Independent domain-shift evaluation on the RSNA Pneumonia Detection Challenge cohort (15,232 images from 9,188 predominantly adult patients).** Values are estimates with 95% patient-level bootstrap intervals (1,000 resamples, seed 20260805); all checkpoints and thresholds were frozen before evaluation.

| Model | Threshold | ROC AUC (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | PPV | Predicted positive |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet18 (primary) | 0.450 | 0.9311 (0.9257-0.9366) | 0.9613 (0.9558-0.9663) | 0.5733 (0.5610-0.5848) | 0.6633 | 0.6761 |
| MobileNetV3-Small (primary) | 0.345 | 0.9274 (0.9214-0.9331) | 0.9818 (0.9784-0.9850) | 0.3617 (0.3510-0.3725) | 0.5736 | 0.7986 |
| ResNet18-full (multires) | 0.195 | 0.9198 (0.9137-0.9260) | 0.9412 (0.9338-0.9476) | 0.6254 (0.6139-0.6359) | 0.6872 | 0.6389 |
| MobileNetV3-Small-full (multires) | 0.160 | 0.8979 (0.8906-0.9045) | 0.9512 (0.9446-0.9571) | 0.5517 (0.5400-0.5627) | 0.6498 | 0.6829 |



### Operating-point recovery and hidden stratification on the independent cohort

A group-separated recalibration analysis then asked whether the frozen operating point could be recovered with limited target-domain labelling (Supplementary Table S9). A patient-level stratified split (seed 20260824) assigned 20% of patients (1,837 patients; 3,044 images) to a calibration pool and held out the remaining 7,351 patients (12,188 images). A single additive logit intercept fitted on calibration images only restored evaluation specificity to 0.8858 (0.8771–0.8948) for ResNet18, 0.8846 (0.8760–0.8933) for MobileNetV3-Small, 0.8596 (0.8505–0.8692) for the ResNet18 multi-resolution branch and 0.8397 (0.8303–0.8487) for the MobileNetV3-Small multi-resolution branch, with sensitivity 0.8009–0.8405 and balanced accuracy 0.8203–0.8632; temperature-only correction left decisions essentially unchanged (specificity 0.5711–0.7785 against raw 0.3579–0.6265). A nested calibration-size curve showed that 5% of the calibration pool (92 patients, 152 images) already matched the full-pool fit within 0.003 balanced accuracy for every checkpoint, so operating-point recovery required labels from only dozens of target-domain patients.

The operating-point failure was strongly concentrated by view position (Supplementary Table S10). AP portable radiographs (6,720 images; 81.7% case prevalence) showed specificities of 0.0261–0.1441 across the four checkpoints — 86–97% of normal AP images were over-called — whereas PA radiographs (8,512 images; 19.0% prevalence) retained specificities of 0.4214–0.7230. This hidden stratification [14] indicates that the score-scale inflation measured on the full cohort is dominated by the acquisition context of portable, largely inpatient imaging, which is under-represented in the pediatric training source.

Two robustness analyses bounded these findings. Excluding the 85 patients shared with the earlier NIH proof-of-concept cohort left every conclusion unchanged (14,994 images; ROC AUC 0.8973–0.9304; specificity 0.3612–0.6252; Supplementary Table S11). A descriptive oracle-threshold analysis quantified the required correction: restoring specificity 0.90 on this cohort would have required thresholds of 0.7823–0.9795 instead of the frozen 0.160–0.450, and Youden-optimal thresholds spanned 0.6152–0.9565 (Supplementary Table S12). Oracle thresholds were never used in the formal metrics.

Finally, age stratification addressed how far the failure depends on the population gap itself (Supplementary Table S13). In the 910 images (5.97% of the cohort) from 491 patients younger than 18 years, ranking was modestly lower than in the 14,322 adult images (ROC AUC 0.8753–0.8981 versus 0.9032–0.9331), while the frozen operating point failed least severely for the multi-resolution MobileNetV3-Small branch (specificity 0.7370 [0.6919–0.7832] versus 0.5415 [0.5292–0.5545] in the adult stratum); the other three checkpoints showed no consistent pediatric-age advantage. A patient-level bootstrap of the oracle analysis showed that the required correction is precisely estimable at this cohort scale: across 1,000 resamples, the 95% range of the specificity-0.90 oracle threshold was at most 0.033 wide for every checkpoint (medians 0.7823–0.9795), whereas the Youden-optimal threshold was least stable for the weakest branch (median 0.6135; 95% range 0.5404–0.6438; Supplementary Table S14). Both analyses are post hoc and descriptive.

Two further analyses probed the universality of the protocol across demographic and acquisition strata (Supplementary Table S15 and Supplementary Table S16). Gender stratification found no consistent asymmetry: frozen-threshold specificity differed modestly between male (8,648 images; 48.1% case prevalence) and female (6,584 images; 44.8% prevalence) images without a consistent direction across checkpoints (0.3283–0.6472 versus 0.4029–0.6502), and ROC AUC overlapped (0.8928–0.9347 versus 0.9082–0.9285), showing no consistent sex-specific concentration of the failure. A view-conditional refit of the same single intercept — one parameter per view position, fitted on calibration-pool images of that view only — transferred the repair to the worst stratum for the stronger checkpoints but not uniformly: in held-out AP images it raised specificity beyond the pooled fit for ResNet18 (0.5566 [0.5251–0.5873] versus 0.4897 [0.4576–0.5221]) and the ResNet18 multi-resolution branch (0.5514 [0.5175–0.5857] versus 0.3652 [0.3340–0.3958]), with balanced accuracy 0.7333–0.7430, whereas the two MobileNetV3-Small branches did not benefit; in held-out PA images the pooled intercept had over-corrected (specificity 0.9021–0.9601 at sensitivity 0.4126–0.5179), and the per-view fits traded part of that specificity back for sensitivity. The single-parameter location-shift model therefore repairs the pooled cohort and, for the better-ranking checkpoints, the worst acquisition stratum, but does not fully close the AP gap for the weaker branches.



## Discussion

Leakage-aware internal evaluation retained high discrimination after removing a contaminated local working copy, exact duplicates and patient/group overlap. Confidence intervals based on patient/group rather than image resampling were narrow for ranking metrics, and repeated group splits showed limited variation in ResNet18 ROC and PR AUC. These findings support the reproducibility of internal discrimination within this source collection, not clinical transportability.

The placeholder correction is central to that interpretation. The 746 label-encoded synthetic images were introduced in an earlier local processing workflow and were not part of the public Kermany data. Had they remained, a model could have inherited a label-encoded shortcut; no formal contamination-versus-clean ablation was used to make a stronger causal claim. Discarding all dependent checkpoints and results prevented the previous working copy from contributing to the formal analysis.

PneumoniaMNIST cannot serve as an independent external cohort because it is transformed from the same Kermany source radiographs. The source audit further showed direct counterparts in all three internal partitions. Restricting the exploratory analysis to confirmed internal-test counterparts prevents train/validation source-image and group overlap for this analysis, but does not create institutional independence. The result therefore addresses a narrower question: how stable are model ranking, probability scale and frozen operating thresholds when the same underlying source radiographs undergo severe resolution reduction and preprocessing changes?

The multiresolution experiment extends this observation beyond the single 28×28 benchmark. Resolution-dependent transport curves showed that specificity and HCR0 deteriorated before ROC AUC changed substantially, and the effect was stronger for MobileNetV3-Small at intermediate resolutions. This pattern supports reporting the operating point and class-conditional decision harm alongside discrimination metrics. It does not establish that the same thresholds will fail in every external clinical setting, because the perturbations were controlled transformations of one source cohort.

The exploratory mitigation branches show that the recoverability of this failure depends on the training budget, the random seed, the architecture and the information available for recalibration. Ranking recovered consistently: across three deterministic seeds, retrained ResNet18 stress-subset ROC AUC stayed within 0.9885–0.9979. The operating point did not: ResNet18 stress-subset balanced accuracy ranged 0.5938–0.9063 across seeds, so the primary-seed value sits at the optimistic end of the distribution. The instability is traceable to threshold selection: the three ResNet18 seeds selected validation thresholds spanning 0.035–0.195, making validation-only threshold selection under resolution augmentation itself a source of transport fragility. By contrast, internal-test 28-pixel specificity was comparatively stable across seeds, localizing the residual failure to the PneumoniaMNIST-style center-crop and normalization preprocessing rather than to plain resolution reduction. MobileNetV3-Small was seed-stable but recovered less, and stacking target-domain intercept recalibration on the primary seed raised its evaluation balanced accuracy to 0.8242 while adding nothing material to ResNet18. Three practical lessons follow. First, mitigation conclusions are budget- and seed-sensitive, and single-seed runs can overstate recoverability. Second, mitigation adequacy is architecture-dependent. Third, because threshold instability is itself part of the failure mode, reporting operating-point metrics across seeds is more informative than single-run discrimination metrics.

The independent evaluation on the predominantly adult RSNA cohort moves the central claim beyond same-source transformations. On 15,232 adjudicated radiographs from 9,188 NIH-derived patients — a different institution, population and acquisition pipeline from the pediatric training source — rank ordering transferred with narrow patient-level intervals (ROC AUC 0.8979–0.9311 across the four frozen checkpoints), but the validation-frozen operating points again failed asymmetrically, with specificity 0.3617–0.6254 against 0.9241–0.9662 internally and systematic over-calling of the shifted distribution. The score-scale inflation seen in the controlled 28×28 collapse therefore recurs under a real cross-institutional shift, at a much milder image transformation. The multi-resolution branches, which had never seen adult or transformed-domain data, shifted normal-image scores back toward the frozen thresholds (mean normal-image probability 0.264–0.289 versus 0.424–0.469 for the primary models) and raised specificity by up to 19 points, the first evidence that the mitigation generalizes beyond the stress distribution it was designed for, although the repair remains incomplete. Because this cohort is predominantly adult and its case definition is radiographic lung opacity rather than confirmed pneumonia, the result is a domain-shift demonstration, not pediatric external validation.

The recovery analysis gives the failure a practical boundary. A single intercept fitted on labels from about 92 target-domain patients restored specificity to 0.84–0.89 across all four frozen checkpoints, so the defect behaves as a location shift of the score scale rather than a representational failure, consistent with the preserved ranking. The view-position analysis adds a mechanism: the inflation concentrates in AP portable imaging, an acquisition context that differs from typical pediatric outpatient radiographs. Together these results argue for reporting operating-point transport alongside discrimination, and for pairing any frozen-threshold deployment claim with a small group-separated target-domain calibration hold-out. Two further bounds sharpen the picture: in the small pediatric-age stratum (910 images, 5.97%), the multi-resolution MobileNetV3-Small branch retained specificity 0.7370, the least severe frozen-threshold failure observed in any stratum of this cohort, although the other checkpoints showed no consistent pediatric-age advantage; and the oracle bootstrap showed the required threshold correction to be estimable within a 95% range no wider than 0.033 at this cohort scale, so the barrier to operating-point repair is access to target-domain labels rather than target-domain sample size.

The protocol itself is the transferable contribution. The same components — patient/group-level splitting with duplicate and provenance audits, frozen validation-derived operating parameters, patient-level bootstrap intervals, frozen-threshold transport evaluation, hidden-stratification audits and group-separated single-parameter recalibration — were applied without model-specific modification across two architectures, three deterministic seeds, four checkpoints and three cohorts (the pediatric internal collection, the same-source transformed benchmark and the independent RSNA cohort; Supplementary Table S17 maps each component to its demonstrations). The universality has an explicit boundary: the audit and measurement machinery transferred everywhere, whereas the repair magnitude remained architecture- and stratum-dependent — per-view intercept refits helped the two ResNet18 branches in AP imaging but not the MobileNetV3-Small branches, and gender stratification found no consistent sex-specific concentration of the failure. A frozen-threshold deployment claim should therefore be paired with this protocol's stratification audit and a small per-stratum calibration hold-out rather than assumed to transfer.

The literature audit clarifies the scope of comparison. The benchmark papers above provide useful reference points for model-development performance, but their reported test metrics arise from the same standardized source-derived collection rather than from an independent institution. Our analysis does not infer that those authors made an incorrect claim of external validation; instead, it shows why an external-validation interpretation cannot be established from image-level benchmark separation alone. In the controlled source-matched analysis, the frozen operating point deteriorated from internal-test specificity 0.9662 for ResNet18 to 0 at 28×28 while ROC AUC remained 0.9545. This is evidence of operating-point failure under a same-source transformation, not a re-estimate of the clinical performance of every prior model.

The paired analysis gives a more informative answer than aggregate AUC alone. Normal-image probabilities moved sharply toward PNEUMONIA, causing 93.75% of normal images to cross each model’s frozen threshold. This produced zero specificity while ROC and PR AUC remained above chance. Applying validation-fitted temperatures also worsened transformed-distribution calibration. Together, these findings illustrate why discrimination, calibration and operating-point transport should be reported separately [7,11].

This study has limitations. Patient/group identifiers were inferred from filenames rather than verified clinical identifiers; the grouping-rule sensitivity analysis bounds this assumption (conclusions unchanged under a stricter rule; ignoring patient grouping would inflate internal-test accuracy by 0.9 to 1.8 points with 23.6% of inferred patients crossing splits). The provenance audit left 74 mappings unresolved; the deep audit showed that 7 reach confirmed-match similarity but cannot be uniquely assigned because of duplicated content on either side, 21 have no plausible counterpart in the local source copy (consistent with a different source revision, not proof that overlap is absent) and 46 retain intermediate evidence. The near-duplicate pipeline generated review contact sheets, but the formal record does not establish completed independent human adjudication. The exact training-time package versions and the terminal epoch of the formal ResNet18 run were not serialized, and the primary ResNet18 script declared but did not apply a complete random-seeding routine; the deterministic seed-42 regeneration quantifies this gap (accuracy 0.9599, 95% CI 0.9452–0.9720, versus the frozen 0.9737), whereas the fully seeded MobileNetV3-Small run reproduces exactly. The mitigation branches were exploratory: seed replication used only three deterministic seeds per architecture, the full-budget branches traded roughly one to two points of native-resolution internal balanced accuracy for resolution robustness, the stacked recalibration was evaluated on the primary seed only, and the recalibration branch fitted at most two parameters on 48 same-source transformed images from 34 groups, whose corrected and uncorrected evaluation intervals overlap. Grad-CAM is qualitative and cannot establish causal image evidence [6]. Finally, the independent evaluation cohort is predominantly adult (910 images [5.97%] from 491 patients younger than 18 years), derives from a single NIH source collection with radiologist-adjudicated radiographic labels (lung opacity rather than microbiologically confirmed pneumonia), and shares 85 patients and 32 images with the earlier NIH proof-of-concept subset; the recalibration analysis consumed target-domain labels by design and quantifies feasibility rather than a deployable calibration, the oracle thresholds are descriptive, and the view-position contrast is observational and confounded by the large prevalence difference between AP and PA imaging (0.817 versus 0.190); the age-stratified and oracle-bootstrap analyses are post hoc and descriptive, and the view-conditional recalibration is a per-stratum refit that consumed further target-domain labels and did not close the AP-stratum gap for all checkpoints; no independent pediatric institutional cohort, prospective workflow or reader study was evaluated. Independent external pediatric clinical validation remains necessary.



## Methods



### Study design and formal result boundary

This retrospective computational evaluation used only formal clean assets from the 2026-07-06/07 clean rebuilds and the provenance-corrected outputs. Results derived from prior contaminated outputs, checkpoints or manuscripts were excluded. The primary analysis comprised a single leakage-controlled internal patient/group split, frozen-model evaluation, calibration and five repeated stratified group splits. The PneumoniaMNIST audit, the 108-image held-out-source-matched same-source preprocessing stress test, the resolution-sweep transportability analysis and both mitigation branches were post hoc exploratory analyses initiated after same-source provenance was recognized. No PneumoniaMNIST observation contributed to model selection, threshold selection or temperature fitting.



### Data sources, placeholder exclusion and patient/group inference

The Kermany pediatric chest-radiograph collection was assembled from the available source train/validation/test folders [1]. The original folder split was not retained. The formal inventory identified 5,856 real source radiographs. A prior local working copy additionally contained 746 label-encoded synthetic placeholder images introduced by an earlier local data-processing workflow; they were not part of the original Kermany collection and were excluded before formal splitting or training. PNEUMONIA filenames were grouped using person identifiers, whereas NORMAL filenames used IM or NORMAL2-IM identifiers; unresolved names would fall back to the file stem and be logged.



### Exact duplicates, group splitting and leakage checks

SHA-256 was calculated for every real source image. Thirty-two redundant exact-duplicate files were removed, leaving 5,824 images. Stratified group splitting assigned every inferred patient/group to exactly one of train, validation and test while approximately preserving class prevalence. Automated checks required zero cross-split patient/group identifiers and zero cross-split SHA-256 hashes. The primary split seed was 42.



### Image preprocessing and augmentation

PIL-loaded images were converted to RGB by torchvision ImageFolder. Training inputs were resized to 256×256, randomly cropped to 224×224, horizontally flipped with probability 0.5, rotated within ±10°, and color-jittered with brightness and contrast factors of 0.2. Validation and test inputs were deterministically resized to 224×224 without random augmentation. All inputs were normalized with ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225).



### Models and optimization

ResNet18 was the primary architecture [3], and MobileNetV3-Small was the lightweight comparator [4]. Each used the DEFAULT ImageNet weights corresponding to IMAGENET1K_V1. The final classifier was replaced and initialized for two classes. ResNet18 had no added dropout; MobileNetV3-Small retained its default classifier dropout (p=0.2). The formal ResNet18 checkpoint came from the no-MixUp stage, so MixUp did not contribute to reported results. Training used focal loss (α=0.25, γ=2), inverse-frequency WeightedRandomSampler sampling with replacement, AdamW (learning rate 0.0001; weight decay 0.0001) and cosine annealing. ResNet18 used a 25-epoch cap and early stopping after 7 epochs without ≥0.001 improvement in validation accuracy. MobileNetV3-Small used a 20-epoch cap and patience 5 with the same minimum improvement. Batch size was 32 and DataLoader workers were 2. Checkpoints were selected by maximum validation accuracy.



### Randomness and repeated splits

The main split used seed 42. MobileNetV3-Small explicitly seeded Python, NumPy, PyTorch and CUDA with 42. The ResNet18 script declared seed 42 but did not invoke a complete seeding routine; cuDNN benchmark mode was enabled and deterministic algorithms were not enabled. Repeated split construction used seeds 42, 143, 244, 345 and 446. Each repeat reconstructed the split and reinitialized the complete ResNet18 model from ImageNet weights; weights were not carried between repeats. A global training seed of 42 was set before the repeated loop, but a repeat-specific training seed was not reset, so exact bitwise repeatability is not claimed. The deterministic regeneration described below quantifies these gaps for the primary models.



### Validation-only threshold selection

Operating thresholds were selected from validation predictions and frozen before test evaluation. In the primary workflow, candidates ranged from 0.010 to 0.995 in increments of 0.005. The maximum F1 candidate was chosen; ties were resolved by higher balanced accuracy and then lower threshold. This produced 0.450 for ResNet18 and 0.345 for MobileNetV3-Small. The test set and PneumoniaMNIST were never used to optimize thresholds.



### Metrics and patient/group bootstrap

Metrics included accuracy, balanced accuracy, F1, sensitivity, specificity, PPV, NPV, ROC AUC, PR AUC, Brier score, negative log likelihood, expected calibration error (ECE) and confusion-matrix counts. PNEUMONIA was the positive class. Ninety-five per cent confidence intervals were percentile intervals from 1,000 bootstrap resamples of patient/group identifiers with replacement using seed 20260805. All images belonging to a sampled group were retained together. Resamples that could not support a metric were excluded for that metric and the valid count recorded. NPV was left undefined when no negative prediction occurred.



### Calibration

Temperature scaling used internal validation logits only [5]. A scalar log-temperature was optimized against multinomial log loss by scipy Nelder–Mead minimization, initialized at zero, for up to 200 iterations. Temperature was constrained positive by exponentiation and floored at 0.001. Brier score used the mean squared error between pneumonia probability and the binary outcome; NLL used log loss. ECE used 10 equal-width probability bins and the prevalence-weighted absolute difference between mean confidence and event rate. Calibration uncertainty used 1,000 patient/group bootstrap resamples.



### Near-duplicate and Grad-CAM audits

The near-duplicate audit computed 64-bit average hash, difference hash and DCT perceptual hash. A pair entered the hash candidate set when dHash distance ≤8, pHash distance ≤10 or aHash distance ≤8. Up to the strongest 2,500 hash candidates were retained, and L2-normalized 512-dimensional ImageNet-ResNet18 embeddings supplied the top three neighbours per image. After combining candidate sources and removing duplicate pair identities, 21,738 algorithmic candidates remained. SSIM used 256×256 grayscale LANCZOS images, an 11×11 Gaussian window and σ=1.5 for the strongest 4,000 pairs. Contact sheets contained the top 40 cross-split and top 40 overall candidates; no completed formal human adjudication record was found. Grad-CAM [6] was generated for test true positives, true negatives, false positives and false negatives to inspect whether activation localized to lung fields or to boundaries, markers and artefacts. It was treated as qualitative error-audit evidence rather than causal explanation.



### PneumoniaMNIST provenance and source-overlap audit

PneumoniaMNIST train, validation and test arrays and official source metadata were inspected [2]. Because local Kaggle-style filenames differed from official MedMNIST source IDs, test images were compared only with label- and subtype-compatible Kermany candidates after six prespecified reconstructions: direct PIL bilinear resize; aspect-fill PIL bilinear; center-crop PIL bilinear; center-crop PIL bicubic; center-crop OpenCV area; and center-crop scikit-image linear interpolation. Diagnostic min–max normalization and inversion were recorded separately. Matching used pixel MAE/MSE, normalized cross-correlation, SSIM, aHash, pHash, dHash and bidirectional top-1 consistency. Confirmed matches required subtype agreement, mutual top-1, MSE≤100, MAE≤8, NCC≥0.985, SSIM≥0.95, pHash≤12, dHash≤14 and a second-to-first MSE ratio ≥1.2. Probable and ambiguous thresholds were prespecified in the audit report. Matches were classified as confirmed, probable, ambiguous or unmatched; no match was forced. A post hoc deep audit re-examined the 74 unresolved mappings with four additional center-crop or aspect-fill reconstruction variants (PIL LANCZOS, OpenCV linear and scikit-image linear without anti-aliasing), an embedding channel using the frozen pediatric ResNet18 that was calibrated on the confirmed matches against their hardest in-pool negatives before use, and an unconstrained embedding scan across all 5,856 source images. The prespecified thresholds were not relaxed and the stress subset was not modified.



### Literature role audit

The benchmark-role comparison was performed before manuscript interpretation. For each selected 2021–2023 paper, we verified the DOI, publication venue, the exact PneumoniaMNIST role, at least one reported AUC or accuracy, and the dataset-split wording in the full text or an openly available version corresponding to the published article. We recorded whether the authors used the terms ‘external’ or ‘independent’ for PneumoniaMNIST and whether patient-level or source-image deduplication was described. The resulting evidence table is provided with the blinded deliverables. A paper was not classified as an independent-external example solely because it reported a held-out test metric.



### Held-out-source-matched same-source preprocessing stress test

The post hoc stress subset retained only confirmed PneumoniaMNIST test mappings whose Kermany source radiograph was in the internal held-out test split, whose inferred group occurred in neither internal training nor validation, and whose source image had not informed checkpoint, threshold or temperature selection. The subset contained 108 images from 68 groups. Frozen ResNet18 and MobileNetV3-Small checkpoints were evaluated at threshold 0.5 and at their internal-validation thresholds. Internal-validation temperatures were applied only as a transfer analysis and were not refitted. Paired source-versus-transformed probability and logit differences, prediction flips and threshold crossings were summarized overall and by class with paired patient/group percentile bootstrap intervals.



### Resolution-dependent transportability protocol

To isolate resolution-induced operating-point drift from model retraining, the clean internal test images were converted to grayscale, resized to square resolutions of 160, 112, 64, 32 and 28 pixels with Lanczos interpolation, and then resized to 224×224 pixels with bilinear interpolation. The 224-pixel condition used the standard inference resize without an intermediate low-resolution image. Each transformed image was evaluated with the corresponding frozen checkpoint and internal-validation threshold; no target labels were used for the formal metrics. For a class y, we defined the class-conditional harmful crossing rate as the proportion of source-correct images that crossed the frozen threshold in the clinically harmful direction after transformation. For NORMAL images, HCR0 = P(p0<t, ps≥t | y=0, p0<t); for PNEUMONIA images, HCR1 = P(p0≥t, ps<t | y=1, p0≥t), where p0 and ps are source and shifted probabilities and t is the frozen threshold. Balanced accuracy, sensitivity, specificity, ROC AUC, PR AUC and class-conditional harmful crossing rates were reported at each resolution with 1,000 patient/group percentile bootstrap resamples. A target-oracle threshold was calculated only as a descriptive rescue analysis and was not used in the formal transport metrics.



### Multi-resolution augmented retraining mitigation

An exploratory mitigation branch retrained ResNet18 from ImageNet initialization (seed 20260822). The training transform converted each image to grayscale, sampled one of 224, 160, 112, 64, 32 or 28 pixels uniformly, resized to the sampled resolution with Lanczos interpolation and then to 224×224 with bilinear interpolation, and applied random horizontal flipping and brightness/contrast jitter of up to 15 per cent. Training used class-balanced sampling with replacement, AdamW (learning rate 0.0001; weight decay 0.0001), cosine annealing, batch size 64 and mixed precision, with checkpoint selection by maximum validation balanced accuracy. The initial run used a serialized exploratory budget of three epochs (threshold 0.120). Because that budget could itself limit the observed recovery, the branch was repeated at the full budget for both architectures: up to 25 epochs with early-stopping patience 7 (ResNet18 stopped at epoch 14, threshold 0.195; MobileNetV3-Small at epoch 11, threshold 0.160). The full-budget runs fixed all random seeds including CUDA, disabled the cuDNN benchmark, enabled deterministic cuDNN, pinned the CUBLAS workspace configuration and enabled deterministic algorithms in warn-only mode. An optional lossless PNG intermediate cache reproduces the transform inputs pixel-exactly; equivalence with the on-the-fly pipeline was verified by an exact epoch-1 loss match and by bitwise tensor comparison on a sampled image set, and per-run cache usage is recorded in the branch metadata. No PneumoniaMNIST image or label was used for training, checkpoint selection or threshold selection in either budget. The full-budget protocol was additionally replicated for both architectures with two further deterministic seeds (42 and 446), giving three seeds including the primary 20260822; cross-seed mean and sample standard deviation are reported.



### Group-separated target-domain recalibration feasibility

The 68 stress-subset groups were partitioned, stratified by label at the patient/group level with seed 20260822, into 34 calibration groups (48 images) and 34 evaluation groups (60 images). On frozen primary-model logits, two single-parameter corrections were fitted by minimizing log loss on calibration-group labels only: a positive temperature divisor and an additive logit intercept. Evaluation-group decisions used a 0.5 threshold after each correction; the raw frozen internal-validation thresholds served as the uncorrected comparator. The identical protocol was additionally applied on top of each full-budget retrained branch (stacked analysis), fitting corrections on the same calibration groups and evaluating the same held-out groups. This branch uses same-source transformed labels to bound what target-domain recalibration could achieve on this distribution; it is not an independent validation, its parameters were excluded from the formal transportability metrics, and no calibration parameter was propagated to any other analysis.



### Reproducibility verification of the primary models

Both primary models were retrained from ImageNet initialization with the exact documented recipe under full determinism: fixed Python/NumPy/Torch/CUDA seeds (seed 42), deterministic cuDNN with benchmark disabled, pinned CUBLAS workspace configuration, deterministic algorithms in warn-only mode, seeded two-worker data loading and a lossless RGB cache of the deterministic resize output (per-run usage serialized in metadata). The MobileNetV3-Small regeneration reproduced the frozen record, including best epoch 6, early stop at epoch 11, threshold 0.350 (frozen 0.345) and test accuracy 0.9656 (0.9533–0.9773) versus 0.9622. The ResNet18 regeneration stopped at epoch 8 with its best validation accuracy at epoch 1 and reached test accuracy 0.9599 (0.9452–0.9720) with specificity 0.9283, below the frozen unseeded value of 0.9737. The frozen checkpoints remain the formal record; the regeneration is a verification track that quantifies the unseeded-run gap.



### Grouping-rule sensitivity protocol

The 70/15/15 stratified split was rebuilt with the exact primary subset-sum algorithm and per-class seeds (42 and 100042) under three filename-inference rules: the primary rule; a strict rule that additionally merges NORMAL families sharing an IM number; and a loose rule that assigns every image its own group. The frozen primary checkpoints were evaluated on each variant’s held-out test set at their internal-validation thresholds, with 1,000 patient/group bootstrap percentile intervals (seed 20260805) under each variant’s grouping. Cross-split overlap of primary-rule patient identifiers was recorded per variant. No model was retrained and no threshold re-selected.



### Independent predominantly adult domain-shift cohort protocol

The RSNA Pneumonia Detection Challenge 2018 distributes 30,000 chest-radiograph DICOM files derived from the NIH ChestX-ray14 collection with radiologist-adjudicated image-level annotations [20,21]. Finalized image-level classes were taken only from the adjudicated ‘Calculated’ label group (29,684 unique images: 9,790 Normal, 7,106 Lung Opacity, 12,788 No Lung Opacity / Not Normal; no image carried conflicting finalized classes). The NIH patient identifier was recovered for every image through the official dataset mapping (100% match; 12,233 unique patients) and served as the grouping unit. Cases were all 7,106 Lung Opacity images (2,631 patients); controls were Normal images sampled patient-disjoint from cases, at most three images per patient, targeting a 2:1 control-to-case ratio as limited by the available pool (selection seed 42), yielding 8,126 control images (6,557 patients) and a final cohort of 15,232 images from 9,188 patients (46.7% case prevalence). The cohort is predominantly adult (median age 47 years, interquartile range 32–58, range 0–92 years; 910 images [5.97%] from 491 patients had a recorded age below 18 years). DICOM files were decoded with pydicom under photometric-interpretation inversion protection and passed through each frozen checkpoint’s standard inference pipeline (RGB replication or grayscale, as trained). All four checkpoints and all operating thresholds were frozen before this evaluation; no RSNA image or label informed training, checkpoint selection, threshold selection or calibration. Intervals used 1,000 patient-level bootstrap resamples (seed 20260805). An overlap of 85 patients and 32 images with the earlier NIH proof-of-concept subset was recorded in the run metadata. Because the population is predominantly adult and the case definition is radiographic lung opacity, the analysis was prespecified as an independent domain-shift demonstration rather than pediatric clinical validation.



### Independent-cohort operating-point recovery and robustness protocols

Eight follow-up analyses used the cached per-image probabilities of the four frozen checkpoints without retraining. For group-separated recalibration, patients were stratified by label and split with seed 20260824 into a calibration pool of 20% of patients (1,837 patients; 3,044 images) and a held-out evaluation set (7,351 patients; 12,188 images). Two single-parameter corrections of the frozen logit scores were fitted by bounded scalar log-loss minimization on calibration-pool images only: an additive intercept and a positive temperature divisor; evaluation decisions used a 0.5 threshold after correction, with the raw frozen thresholds as the uncorrected comparator. A nested size curve refit the intercept on 5%, 25%, 50% and 100% of the calibration pool while keeping the evaluation set fixed. For the overlap-exclusion sensitivity, the 85 patients shared with the earlier NIH proof-of-concept cohort were removed and all frozen-threshold metrics recomputed. View-position stratification reported frozen-threshold metrics separately for AP and PA radiographs. The oracle-threshold analysis located, from each model's ROC curve on the full cohort, the thresholds restoring specificity 0.90 and 0.97 with maximal sensitivity and the Youden-optimal point; it was descriptive only and fed no formal metric. Age stratification recomputed every frozen-threshold metric separately for the 910 images with recorded age below 18 years (491 patients) and the 14,322 adult images (8,715 patients); the 18 patients contributing images to both strata entered each stratum bootstrap as intact patient units. The oracle thresholds were additionally recomputed on each of the 1,000 patient-level bootstrap resamples to describe the sampling distribution of the required correction. Gender stratification recomputed every frozen-threshold metric separately for the 8,648 male and 6,584 female images. View-conditional recalibration fitted one additive intercept per view position on calibration-pool images of that view only and evaluated it per view on the held-out evaluation set at a 0.5 threshold, with the raw frozen threshold and the pooled all-view intercept as comparators; fitted parameters were estimated once, and bootstrap intervals resampled evaluation patients only. All extensions beyond the four primary analyses were post hoc and descriptive. All intervals used 1,000 patient-level bootstrap resamples (seed 20260805).



### Software and hardware

The currently verified reproducibility environment for the frozen-model recomputation was Python 3.12.13, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, scikit-learn 1.9.0 and CUDA 12.4 on an NVIDIA GeForce RTX 4070 Laptop GPU (Windows 11 Pro for Workstations, WSL2). The 2026-08-22/23 mitigation branches, their verification reruns and the primary-model regeneration were executed under Python 3.14.6 with PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, scikit-learn 1.9.0, SciPy 1.17.1 and CUDA 12.8 on the same host; repeated executions of the frozen-evaluation mitigation scripts reproduced identical metric files, and the full-budget branches and regeneration additionally applied the deterministic CUDA settings described above. Exact training-time package versions of the original primary runs were not serialized; these values describe the verified environments used for the frozen-model recomputation, mitigation analyses and regeneration.



## Conclusion

Leakage-aware internal evaluation produced high discrimination, while controlled resolution reduction demonstrated a class-asymmetric collapse of frozen operating thresholds that ROC AUC alone did not capture. An independent, predominantly adult cohort of 15,232 adjudicated radiographs from 9,188 patients confirmed the pattern at scale: ranking transferred (ROC AUC 0.8979–0.9311) while frozen-threshold specificity fell to 0.3617–0.6254, and the multi-resolution branches partially repaired the operating point on both the same-source stress distribution and the independent cohort, although recovery remained seed- and architecture-dependent. A single additive intercept fitted on labels from 92 target-domain patients then restored specificity to 0.84–0.89 across all four checkpoints, indicating that minimal group-separated target-domain calibration recovers the operating point that retraining alone could not. The same evaluation-and-repair protocol was applied without model-specific modification across two architectures, three deterministic seeds, four checkpoints and three cohorts; a per-stratum refit of the single intercept partially repaired even the worst acquisition stratum. Independent external pediatric clinical validation remains necessary.

## Data availability

The Kermany radiographs, PneumoniaMNIST arrays and the RSNA Pneumonia Detection Challenge images and annotations are publicly available from their original providers and remain subject to the original licences and terms of use. The present study does not redistribute the original images or arrays. De-identified derived inventories, hashes, split manifests, provenance mappings, predictions, bootstrap outputs, external-cohort selection manifests and figure-generation inputs supporting the current public release are available at https://github.com/Bizhi-Wei/chest-radiographs; the v18-aligned release remains an author publication action.



## Code availability

The currently published repository at https://github.com/Bizhi-Wei/chest-radiographs contains the public v3 evidence base through script 40. Scripts 41–48, their derived manifests, the v17/v18 consistency checks and the R source for the revised Figure 1 are prepared locally for the next public release and will be deposited by the author before or upon article publication. The workflow reloads frozen clean checkpoints and regenerates predictions, patient/group-bootstrap intervals, tables and figures without training.



## Acknowledgements

None.



## Author contributions

Bizhi Wei: Conceptualization, Methodology, Data curation, Software, Formal analysis, Investigation, Validation, Visualization, Supervision, Project administration, Writing – original draft, and Writing – review & editing.



## Statements and Declarations



### Ethical considerations

This study used only publicly available, de-identified datasets and involved no direct interaction with human participants. Ethics approval and informed consent were therefore not required.



### Consent for publication

Not applicable. This study contains no identifiable individual-level data, images or videos requiring consent for publication.



### Declaration of conflicting interest

The author declared no potential conflicts of interest with respect to the research, authorship, and/or publication of this article.



### Funding

This research received no external funding.



### Use of generative artificial intelligence

OpenAI Codex was used to assist with the development and review of analysis scripts, consistency checking, document formatting and language editing. The author executed the analysis workflow and independently verified all statistical outputs, citations, interpretations and final text. The tool was not used to generate or modify source radiographs or to fabricate research data. The author takes full responsibility for the content of the manuscript.



## References

1. Kermany DS, et al. Identifying medical diagnoses and treatable diseases by image-based deep learning. Cell. 2018;172:1122–1131.e9. doi:10.1016/j.cell.2018.02.010.

2. Yang J, et al. MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification. Sci Data. 2023;10:41. doi:10.1038/s41597-022-01721-8.

3. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition; 2016. p. 770–778. doi:10.1109/CVPR.2016.90.

4. Howard A, et al. Searching for MobileNetV3. In: Proceedings of the IEEE/CVF International Conference on Computer Vision; 2019. p. 1314–1324. doi:10.1109/ICCV.2019.00140.

5. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. Proc Mach Learn Res. 2017;70:1321–1330.

6. Selvaraju RR, et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. In: Proceedings of the IEEE International Conference on Computer Vision; 2017. p. 618–626. doi:10.1109/ICCV.2017.74.

7. Zech JR, et al. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. PLoS Med. 2018;15:e1002683. doi:10.1371/journal.pmed.1002683.

8. Tampu IE, Eklund A, Haj-Hosseini N. Inflation of test accuracy due to data leakage in deep learning-based classification of OCT images. Sci Data. 2022;9:580. doi:10.1038/s41597-022-01618-6.

9. Roberts M, et al. Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans. Nat Mach Intell. 2021;3:199–217. doi:10.1038/s42256-021-00307-0.

10. Geirhos R, et al. Shortcut learning in deep neural networks. Nat Mach Intell. 2020;2:665–673. doi:10.1038/s42256-020-00257-z.

11. Van Calster B, et al. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17:230. doi:10.1186/s12916-019-1466-7.

12. Mongan J, Moy L, Kahn CE Jr. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): a guide for authors and reviewers. Radiol Artif Intell. 2020;2:e200029. doi:10.1148/ryai.2020200029.

13. Collins GS, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378.

14. Oakden-Rayner L, et al. Hidden stratification causes clinically meaningful failures in machine learning for medical imaging. In: Proceedings of the ACM Conference on Health, Inference, and Learning; 2020. p. 151–159. doi:10.1145/3368555.3384468.

15. Debray TPA, et al. A framework for developing, implementing, and evaluating clinical prediction models in an individual participant data meta-analysis. J Clin Epidemiol. 2015;68:279–289. doi:10.1016/j.jclinepi.2014.06.018.

16. Maguolo G, Nanni L. A critic evaluation of methods for COVID-19 automatic detection from X-ray images. Inf Fusion. 2021;76:1–7. doi:10.1016/j.inffus.2021.04.008.

17. Yang J, Shi R, Ni B. MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis. In: 2021 IEEE 18th International Symposium on Biomedical Imaging (ISBI); 2021. p. 191–195. doi:10.1109/ISBI48211.2021.9434062.

18. Zhang H, Li Z, Zhao H, Li Z, Zhang Y. Attentive Octave Convolutional Capsule Network for Medical Image Classification. Applied Sciences. 2022;12:2634. doi:10.3390/app12052634.

19. Landman J, Mathur N, Li YY, et al. Quantum Methods for Neural Networks and Application to Medical Image Classification. Quantum. 2022;6:881. doi:10.22331/q-2022-12-22-881.

20. Shih G, Wu CC, Halabi SS, et al. Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia. Radiol Artif Intell. 2019;1:e180041. doi:10.1148/ryai.2019180041.

21. Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition; 2017. p. 2097–2106. doi:10.1109/CVPR.2017.369.
