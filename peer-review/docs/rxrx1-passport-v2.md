---
cursor:
  subagentId: "bc-f7499ce2-ffc4-50e8-b540-df5d88d4d2b2"
---

# RxRx1 multiclass passport, version 2.0

**Status:** analysis rules frozen; model artifact unresolved  
**Method:** DA-SCP 1.0  
**Decision protocol:** Locked decision protocol 1.0  
**Data manifest:** `docs/rxrx1-data-manifest.md`  
**Test outcomes inspected:** no

## 1. Scope

This passport adapts DA-SCP to the 1,139-class RxRx1 perturbation-classification task. Only coverage requirements have confirmatory acceptance thresholds because they follow directly from the selected conformal level. Accuracy, multiclass Brier score, error-detection discrimination, and set efficiency are reported descriptively; no clinically or biologically justified acceptance thresholds were identified for them.

```yaml
passport_id: classification-rxrx1-v2
passport_version: "2.0"
analysis_role: real_data_methodological_demonstration
confirmatory: false
method: DA-SCP
method_version: "1.0"
decision_protocol_version: "1.0"
alpha: 0.10
nominal_coverage: 0.90
domain_field: experiment
sample_field: well_id
call_field: site_id
label_field: sirna_id
classes: 1139
test_threshold_adaptation: forbidden
```

## 2. Frozen domains

Target-calibration domains:

```yaml
- HEPG2-08
- HEPG2-09
- HUVEC-17
- HUVEC-18
- HUVEC-20
- HUVEC-22
- HUVEC-24
- RPE-08
- RPE-10
- U2OS-04
```

Required frozen-test domains:

```yaml
- HEPG2-10
- HEPG2-11
- HUVEC-19
- HUVEC-21
- HUVEC-23
- RPE-09
- RPE-11
- U2OS-05
```

All unlisted target domains are exploratory and cannot change the version 2.0 global decision.

## 3. Locked model requirements

The model must:

1. be trained only on the 29 proper-training experiments;
2. use only `HEPG2-04`, `HUVEC-12`, `RPE-01`, and `U2OS-01` for model selection;
3. output one finite logit for each class in a documented order;
4. use a frozen softmax transformation;
5. be hashed before any target-calibration predictions are evaluated;
6. never use target-calibration or frozen-test labels for fitting, temperature scaling, class-order repair, feature selection, or hyperparameter selection.

Required manifest:

```yaml
model_architecture: REQUIRED
training_code_commit: REQUIRED
model_selection_rule: REQUIRED
preprocessing: REQUIRED
model_sha256: REQUIRED
class_order: REQUIRED
class_order_sha256: REQUIRED
inference_code_sha256: REQUIRED
software_lock_sha256: REQUIRED
```

Until these fields are populated, `READY_LOCKED=0` and every global decision is `inconclusive`.

## 4. Score and sets

For softmax probability \(p_k(x)\),
\[
A(x,y)=1-p_y(x).
\]

For threshold \(q\),
\[
C_q(x)=\{k:1-p_k(x)\le q\}.
\]

For well \(i\) in experiment \(d\),
\[
R_{di}=\max_{j\in\{1,2\}}A(X_{dij},Y_{dij}).
\]

The primary threshold is
\[
\widehat q_{0.10}
=Q_{0.90}\!\left[
\frac1{11}\delta_{+\infty}
+
\sum_{d=1}^{10}\sum_{i=1}^{N_d}
\frac1{11N_d}\delta_{R_{di}}
\right].
\]

Boundary labels are included. Ties are not jittered. Experiment and well weights are equal at their respective levels.

## 5. Mandatory readiness

| ID | Pass condition |
|---|---|
| `READY_METADATA` | Metadata hash equals `799ed719d2be136db29fef6fcb7a51ceb94d1de9d43421a49b16409329a2f1b7` |
| `READY_SPLIT` | Experiment assignments exactly match the data manifest |
| `READY_MODEL` | All model-manifest fields are present and hashes verify |
| `READY_CLASS_ORDER` | Probability columns map bijectively to `sirna_id` 0–1138 |
| `READY_PROBABILITIES` | Every analyzed site has 1,139 finite probabilities summing to one within \(10^{-6}\) |
| `READY_SAMPLE_STRUCTURE` | Every analyzed `well_id` has exactly sites 1 and 2 |
| `READY_LABELS` | Both reference labels are present and equal within each well |
| `READY_DENOMINATORS` | Every required test domain has at least 1,000 wells |
| `READY_NO_LEAKAGE` | No target-calibration or test experiment was used for model fitting or selection |

Any failure produces `inconclusive` with the corresponding reason code and preserves all computable descriptive results.

## 6. Mandatory requirement 1: simultaneous well coverage

\[
\theta_{\mathrm{well}}
=
\Pr\{Y_{i1}\in C(X_{i1}),Y_{i2}\in C(X_{i2})\}.
\]

```yaml
id: RXRX1_WELL_SIMULTANEOUS_COVERAGE
mandatory: true
direction: at_least
threshold: 0.90
target_unit: well
coverage_event: both_sites_covered
overall_interval: percentile_experiment_then_well_bootstrap
domain_interval: percentile_well_cluster_bootstrap
minimum_wells_overall: 8000
minimum_wells_per_required_domain: 1000
```

The meta-marginal DA-SCP theorem is reported separately from empirical frozen-test coverage.

## 7. Mandatory requirement 2: path-weighted site coverage

\[
\theta_{\mathrm{site}}
=
\mathbb E_d\mathbb E_{i\mid d}
\left[\frac12\sum_{j=1}^2
\mathbf1\{Y_{dij}\in C(X_{dij})\}\right].
\]

```yaml
id: RXRX1_PATH_SITE_COVERAGE
mandatory: true
direction: at_least
threshold: 0.90
target_unit: equal_experiment_equal_well_equal_site_path
coverage_event: selected_site_covered
overall_interval: percentile_experiment_then_well_bootstrap
domain_interval: percentile_well_cluster_bootstrap
minimum_wells_overall: 8000
minimum_wells_per_required_domain: 1000
```

Site coverage cannot substitute for simultaneous well coverage.

## 8. Multiplicity

The prespecified primary empirical family contains 16 local tests:

- eight experiment-specific simultaneous-well coverage tests;
- eight experiment-specific path-site coverage tests.

Bonferroni allocates \(0.05/16=0.003125\) to each one-sided local bound. Thus each local lower bound has confidence level
\[
1-0.003125=0.996875.
\]

Unadjusted 95% intervals are descriptive. Holm-adjusted statuses are a sensitivity analysis and do not replace the primary decision.

Overall experiment-balanced intervals are reported but do not replace mandatory local domains.

## 9. Bootstrap

```yaml
overall:
  method: percentile_hierarchical_bootstrap
  resampling:
    - experiments
    - wells_within_experiment
  replicates: 2000
  rng: PCG64
  seed: 20260925

within_domain:
  method: percentile_well_cluster_bootstrap
  replicates: 2000
  rng: PCG64
  seed_policy: SeedSequence_spawn_by_requirement_and_domain

invalid_replicates:
  maximum_fraction: 0.05
  consequence: inconclusive
```

Sites are never resampled independently.

## 10. Descriptive metrics

The following do not drive the global decision in version 2.0:

### Prediction-set efficiency

- mean and median set size, experiment-balanced;
- 5th, 25th, 75th, and 95th percentiles;
- singleton-set rate;
- empty-set rate;
- full-label-set rate;
- maximum observed set size.

### Point prediction

- top-1 accuracy;
- top-5 accuracy;
- experiment-balanced top-1 accuracy;
- per-experiment top-1 accuracy.

### Multiclass Brier score

\[
B_{dij}=\sum_{k=1}^{1139}
\left(p_k(X_{dij})-\mathbf1\{Y_{dij}=k\}\right)^2.
\]

Report equal-experiment/equal-well/equal-site and pooled-site versions. Do not apply the binary passport threshold of 0.15.

### Error detection

Define
\[
u(x)=1-\max_kp_k(x)
\]
and error as an incorrect top-1 prediction. Report AUROC, AUPRC, error prevalence, and well-cluster bootstrap intervals. No acceptance threshold is assigned.

### Operational route

A call is automatically accepted only when its prediction set is a singleton. Non-singleton and empty sets are routed to review. Report sample-weighted automatic-call coverage and error risk among singleton calls. No mandatory operational threshold is assigned in version 2.0.

## 11. Comparators

Using the same locked probabilities and calibration/test partition:

1. pooled split conformal over sites;
2. equal-experiment HCP-style calibration over site scores;
3. DA-SCP over well maxima.

For every comparator report:

- empirical simultaneous well coverage;
- path-site coverage;
- set-size distribution;
- per-experiment coverage;
- weighting scheme;
- formal guarantee scope.

Only DA-SCP drives the version 2.0 protocol decision.

## 12. Global decision

```text
if any readiness requirement fails:
    inconclusive
else if either overall mandatory requirement conclusively fails:
    non_conformant
else if any of the 16 adjusted local requirements conclusively fails:
    non_conformant
else if any overall or local mandatory interval overlaps 0.90:
    inconclusive
else:
    conformant
```

Every unavailable domain remains in the audit table and causes `inconclusive`; it is never silently omitted.

## 13. Frozen-test protection

Before inference on the eight frozen experiments, save and hash:

1. this passport;
2. data and split manifests;
3. model manifest and weights;
4. environment lock;
5. inference script;
6. analysis script;
7. expected output schema.

Any change after frozen-test inference creates passport version 2.1 or later and must be disclosed as post-test.
