---
cursor:
  subagentId: "bc-f7499ce2-ffc4-50e8-b540-df5d88d4d2b2"
---

# Real-data case study selection: RxRx1

## Decision

Use **RxRx1** as the primary real-data case study, subject to checksum verification and extraction of class probabilities from a frozen model artifact.

RxRx1 is preferable to Camelyon17 for the present method because it provides many experimental batches rather than only five hospitals. It also has an explicit biological classification task, technical batch shift, stable sample/call identifiers, and repeated images from the same well.

## Verified dataset facts

- **Task:** classify the genetic perturbation applied to cultured human cells.
- **Classes:** 1,139 treatment classes in the WILDS formulation.
- **Domains:** 51 experimental batches across four cell types.
- **Samples:** wells identified by `well_id`.
- **Calls:** exactly two non-overlapping imaging sites per well in the downloaded metadata, identified by `site_id` and `site`.
- **Scale:** 125,510 six-channel fluorescence-microscopy images after quality filtering.
- **Metadata:** `site_id`, `well_id`, `cell_type`, `dataset`, `experiment`, `plate`, `well`, `site`, `well_type`, `sirna`, and `sirna_id`.
- **Shift:** training and evaluation batches are disjoint in the batch-separated task.
- **License:** CC BY-NC-SA 4.0.
- **Official downloads:** metadata (~1 MB), pretrained deep-learning embeddings (~51 MB), or raw images (~45–47 GB) are offered separately.
- **WILDS variant:** approximately 7 GB, with official train/validation/test interfaces and a ResNet-50 baseline.

Primary sources:

1. Sypetkowski M. et al. **RxRx1: A Dataset for Evaluating Experimental Batch Correction Methods.** *CVPR Workshops*, 4285–4294, 2023. [DOI: 10.1109/CVPRW59228.2023.00451](https://doi.org/10.1109/CVPRW59228.2023.00451); [arXiv:2301.05768](https://arxiv.org/abs/2301.05768).
2. [Official RxRx1 dataset page](https://www.rxrx.ai/rxrx1).
3. [Official metadata schema and license](https://github.com/recursionpharma/rxrx-datasets/blob/trunk/rxrx1/README.md).
4. Koh P. W. et al. **WILDS: A Benchmark of in-the-Wild Distribution Shifts.** [arXiv:2012.07421](https://arxiv.org/abs/2012.07421); [official WILDS dataset description](https://wilds.stanford.edu/datasets/).
5. [Official WILDS experiment bundles and checkpoints](https://worksheets.codalab.org/worksheets/0x52cea64d1d3f4fa89de326b4e31aa50a).

## Mapping to the method

| Protocol concept | RxRx1 field |
|---|---|
| Domain | `experiment` |
| Sample | `well_id` |
| Call | `site_id` |
| Call index within sample | `site` |
| Label | `sirna_id` |
| Technical subdomain | `plate` |
| Biological stratum | `cell_type` |
| Locked model input | fluorescence image |
| Required model output | full 1,139-class probability vector |

The primary sample event is simultaneous coverage of both imaging sites from a well. Experiment is the upper conformal level and well is the equal-weight unit within experiment.

## Important limitation

RxRx1 has exactly two retained sites for each of 62,755 wells in the downloaded official metadata. It therefore demonstrates repeated dependent calls but not unequal realized cluster sizes.

The manuscript must not claim that the real-data example validates performance under strongly unequal or informative call counts. That property remains a simulation result. Artificially deleting sites may be used only as a labeled sensitivity analysis, not as the primary real-data analysis.

## Frozen data partition

The directly downloaded original metadata contains 33 training experiments and 18 held-out experiments. The case study uses:

1. **Proper training:** 29 of the 33 official training experiments.
2. **Model selection only:** four official training experiments, one per cell type.
3. **Target calibration:** 10 of the 18 official held-out experiments, stratified by cell type.
4. **Frozen target test:** the remaining eight held-out experiments.

The model-selection domains are selected deterministically from the training experiments and excluded from model fitting. The 18 target experiments are never used to select model architecture or hyperparameters.

The calibration/test assignment is deterministic and label-blind:

```text
key(experiment) = SHA256("rxrx1-da-scp-v1|" + canonical_experiment_id)
within each cell type, sort held-out experiments lexicographically by key
target-calibration allocation:
  HUVEC 5, RPE 2, HEPG2 2, U2OS 1
remaining experiments -> frozen target test
```

The canonical experiment ID is the exact UTF-8 string in the official metadata without case conversion or whitespace modification. The split manifest, sorted hashes, and metadata checksum must be saved before any target labels or performance summaries are computed.

This split deliberately differs from WILDS' model-selection validation split. It is a new prespecified analysis partition and must not be described as the untouched official WILDS test.

With \(D=10\) calibration domains and \(\alpha=0.10\), the DA-SCP infinity-atom constraint permits a finite threshold. The threshold can still equal the largest observed sample score and may be inefficient.

## Locked classifier

Preferred option:

> A newly trained, versioned classifier fitted only on the 29 proper-training experiments, selected on the four training-domain validation experiments, and then locked before target calibration.

The exact model is not yet frozen. Before inference, save:

```yaml
model_source_url:
model_bundle_name:
model_framework_version:
model_sha256:
wilds_code_commit:
preprocessing_config:
class_order_sha256:
inference_script_sha256:
```

Published prediction CSV files are insufficient unless they contain the complete class-probability vector in a documented class order. Hard labels alone cannot construct the specified nonconformity score or prediction sets.

The official downloadable embeddings contain 128 features per image, as verified from the downloaded CSV, but the accompanying archive does not document the representation model's training provenance. They are therefore exploratory-only unless that provenance is obtained. They must not be assumed to be leakage-free merely because they are downloadable.

## Multiclass DA-SCP adaptation

For \(K=1139\) classes and locked softmax vector \(p(x)\), use
\[
A(x,y)=1-p_y(x).
\]

For threshold \(q\),
\[
C_q(x)=\{y\in\{1,\ldots,K\}:1-p_y(x)\le q\}.
\]

The well-level score is
\[
R_{di}=\max_{j\in\mathrm{sites}(d,i)}A(X_{dij},Y_{dij}).
\]

The domain-balanced DA-SCP threshold is computed exactly as in method version 1.0. Missing one expected site does not invalidate the well automatically, but site missingness and its reason must be reported; the guarantee concerns the realized call family.

## Real-data passport changes

The binary demonstration passport cannot be reused unchanged. Create `classification-rxrx1-v2` before accessing frozen-test outcomes.

Mandatory for RxRx1:

1. simultaneous well-level conformal coverage;
2. path-weighted site-level conformal coverage;
3. average prediction-set size;
4. singleton-set rate;
5. empty-set rate;
6. top-1 accuracy as a descriptive comparator;
7. sample-weighted multiclass Brier score;
8. error-detection AUROC based on \(u(x)=1-\max_kp_k(x)\);
9. required per-experiment empirical coverage with multiplicity adjustment;
10. complete readiness and audit output.

Do not carry over the binary intercept/slope requirements without a prespecified multiclass calibration model. They should be replaced by a defensible multiclass calibration analysis or marked non-mandatory in version 2.

The demonstration thresholds \(0.15\) for binary Brier score and \([-0.10,0.10]\)/\([0.80,1.20]\) for binary intercept/slope do not transfer to this task.

## Comparisons

The frozen case study must compare:

1. conventional top-1 accuracy and confidence summary;
2. pooled split conformal over sites;
3. equal-domain HCP-style calibration over site scores;
4. DA-SCP using well-level maximum scores;
5. empirical per-experiment coverage without multiplicity adjustment, labeled descriptive;
6. empirical per-experiment coverage with the passport's multiplicity adjustment.

The following ablations are secondary:

- call-weighted versus well-weighted empirical coverage;
- experiment-balanced versus pooled calibration;
- complete wells versus wells with one retained site;
- probability confidence versus an alternative uncertainty score fixed before evaluation.

## Outputs

Required artifacts:

```text
data-manifest.json
split-manifest.csv
model-manifest.json
rxrx1-passport-v2.yaml
predictions-calibration.parquet
predictions-test.parquet
audit-table.csv
domain-summary.csv
global-summary.json
figure-coverage-by-experiment.*
figure-set-size-by-experiment.*
checksums.sha256
```

The report must show:

- numbers of experiments, wells, and sites in each split;
- missing-site counts;
- class counts and cell-type composition;
- DA-SCP threshold and whether it is finite;
- simultaneous well coverage;
- site-level coverage;
- prediction-set size distribution;
- per-experiment empirical coverage and adjusted bounds;
- differences between pooled, experiment-balanced, and well-level analyses;
- all `pass/fail/inconclusive` statuses and reason codes.

## Go/no-go checks

Proceed only if:

1. metadata and license files download from official sources;
2. metadata checksum and row count are recorded;
3. the selected model artifact can be hashed;
4. the model yields full probabilities in a verified class order;
5. no well crosses train/calibration/test partitions;
6. all 18 official held-out experiments have labels available locally;
7. the eight frozen experiments remain uninspected until manifests and passport v2 are locked.

If full probabilities cannot be reproduced, do not approximate them from hard labels. Either train a new explicitly versioned classifier on proper-training data or choose another case study.

## Why Camelyon17 is the fallback, not the primary choice

Camelyon17-WILDS is binary and has natural patch→slide/patient clustering, hospital metadata, and a CC0 license. However, it contains only five hospitals. A new-hospital DA-SCP analysis at \(\alpha=0.10\) cannot obtain a finite domain-balanced threshold from the usual three source hospitals because \(\alpha<1/(D+1)\). It remains a useful demonstration of empirical external-domain failure and clustering, but it is a poor primary demonstration of the proposed finite-domain conformal algorithm.
