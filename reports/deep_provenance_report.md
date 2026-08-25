# Deep provenance forensics: unresolved PneumoniaMNIST mappings

Date: 2026-08-23. Inputs: the 26 unmatched and 48 ambiguous rank-1 rows of the
2026-08-04 audit. The fixed MATCH_THRESHOLDS were not relaxed; the embedding
channel was calibrated on the confirmed matches before use. All channels searched
the full same-subtype test pool under 10 reconstruction variants, and an
unconstrained all-source (5,856-image) embedding scan was run as a diagnostic.

## Embedding calibration (frozen pediatric ResNet18, 512-d, cosine)

- positive controls: 549
- positive cosine: min 0.8710, P1 0.9115, P5 0.9346, median 0.9681
- hardest in-pool negatives: median 0.9545, P99 0.9742, max 0.9766
- cutoff: 0.9766 (hardest-negative max (distributions overlap; maximally conservative))
- Note: positive and hardest-negative distributions overlap in this feature
  space, so the embedding channel is weak evidence and was only allowed to
  support a verdict at the maximally conservative cutoff.

## Verdicts on the 74 unresolved samples

- confirmed_match (fixed thresholds met by an expanded variant): 0
- content_present_assignment_nonunique: 7
  (query_duplicate_pair: 6; pool_duplicate_content: 1)
- embedding_supported_match: 0
- verified_absent (best NCC < 0.800 across all variants, no embedding support): 21
- still_unresolved (0.800-0.985 evidence band): 46

## Mechanism: duplicated content blocks unique assignment

Seven samples match a local source at confirmed-content quality (NCC >= 0.985,
SSIM >= 0.950, MSE <= 100) but can never satisfy the audit's uniqueness margin
(second-to-first MSE ratio >= 1.20) because duplicated content makes two
assignments equally good:

- idx 170 (VIRUS, internal train): NCC 0.9954, SSIM 0.9847, MSE 9.6; twin PneumoniaMNIST sample 311 (query NCC 1.0000); both map to person1661_virus_2873.jpeg.
- idx 302 (BACTERIA, internal train): NCC 0.9960, SSIM 0.9833, MSE 12.3; twin PneumoniaMNIST sample 401 (query NCC 1.0000); both map to person128_bacteria_606.jpeg.
- idx 311 (VIRUS, internal train): NCC 0.9954, SSIM 0.9847, MSE 9.6; twin PneumoniaMNIST sample 170 (query NCC 1.0000); both map to person1661_virus_2873.jpeg.
- idx 401 (BACTERIA, internal train): NCC 0.9960, SSIM 0.9833, MSE 12.3; twin PneumoniaMNIST sample 302 (query NCC 1.0000); both map to person128_bacteria_606.jpeg.
- idx 440 (BACTERIA, internal train): NCC 0.9933, SSIM 0.9746, MSE 13.1; twin PneumoniaMNIST sample 538 (query NCC 1.0000); both map to person134_bacteria_644.jpeg.
- idx 481 (NORMAL, internal train): NCC 0.9983, SSIM 0.9906, MSE 11.0; pool sources NORMAL2-IM-0096-0001.jpeg and NORMAL2-IM-0095-0001.jpeg reconstruct to near-identical content (reconstruction NCC 1.0000).
- idx 538 (BACTERIA, internal train): NCC 0.9933, SSIM 0.9746, MSE 13.1; twin PneumoniaMNIST sample 440 (query NCC 1.0000); both map to person134_bacteria_644.jpeg.

The three query-side pairs (170/311, 302/401, 440/538) are content-identical
inside PneumoniaMNIST itself (pairwise query NCC = 1.0000), i.e. the benchmark
test split contains duplicated images that share one Kermany source each.

## verified_absent interpretation

21 samples (all NORMAL, all previously unmatched) have no plausible
local counterpart: best achievable NCC across 10 variants is 0.7995 or lower, far below the confirmed floor of 0.985, and neither the calibrated embedding channel nor the unconstrained
all-source scan found support. With the subtype pools accounted for exactly
(234 NORMAL / 242 BACTERIA / 148 VIRUS on both sides), this is consistent with
MedMNIST's source copy differing from the local Kaggle mirror revision for
these files. It does not prove that overlap with some other copy is absent.

## still_unresolved interpretation

46 samples retain intermediate evidence (best NCC 0.8069-0.9185);
a true local source can neither be asserted nor excluded with the available
channels. They remain conservatively excluded from the stress subset.

## Stress-subset impact

No verdict enlarges the source-disjoint stress subset: the content-present
samples lack unique per-file assignment by construction, and all other
unresolved samples remain excluded. The official manifest was NOT modified;
any change requires a documented decision and a manuscript version bump.

## Interpretation boundary

- These results document same-source overlap more completely; they do not make
  PneumoniaMNIST an independent external cohort.
- verified_absent is a statement about the local Kermany copy only.
