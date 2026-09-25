---
cursor:
  subagentId: "bc-f7499ce2-ffc4-50e8-b540-df5d88d4d2b2"
---

# Classification requirements passport, version 1.0

**Status:** frozen for simulation and methodological validation  
**Not valid as:** a universal clinical, regulatory, or laboratory acceptance standard  
**Method:** DA-SCP 1.0  
**Decision protocol:** Locked decision protocol 1.0  
**Freeze date:** 2026-09-25

## 1. Scope

This passport fixes all analytical choices needed for the confirmatory simulation study and for a methodological real-data demonstration. Its numerical thresholds are deliberately labeled **demonstration requirements**. A clinical application must replace them with externally justified role-specific requirements before test outcomes are accessed and must receive a new passport version.

Primary inferential unit:

> a uniformly selected biological sample within a uniformly selected exchangeable domain.

Primary conformal event:

> every prespecified call of the selected sample is covered.

Secondary unit:

> a call selected along the equal-domain → equal-sample → equal-call path.

## 2. Frozen global configuration

```yaml
passport_id: classification-da-scp-v1
passport_version: "1.0"
analysis_role: methodological_demonstration
confirmatory: false
method: DA-SCP
method_version: "1.0"
decision_protocol_version: "1.0"

alpha_conformal: 0.10
confidence_level_decision: 0.95
confidence_level_descriptive: 0.95

primary_target_unit: random_sample_in_random_exchangeable_domain
primary_coverage_event: all_prespecified_calls_of_target_sample
secondary_target_unit: random_call_on_equal_domain_equal_sample_equal_call_path

bootstrap:
  method_primary: percentile_cluster_bootstrap
  resampling_unit_fixed_domains: sample
  resampling_unit_random_domains: domain_then_sample
  replicates: 2000
  rng: PCG64
  master_seed: 20260925
  replicate_seed_policy: SeedSequence_spawn
  maximum_invalid_fraction: 0.05
  fallback: none
  sensitivity_method: BCa_cluster_bootstrap

multiplicity:
  confirmatory_method: bonferroni
  sensitivity_method: holm
  family_definition: prespecified_requirement_x_required_domain

undefined_policy: inconclusive
unavailable_policy: inconclusive
boundary_policy: inclusive
```

BCa is sensitivity-only because its acceleration estimate can be unstable with few unique samples. The primary percentile procedure has no silent fallback. If more than 5% of bootstrap replicates are invalid, the affected interval is `inconclusive`.

## 3. Data-readiness requirements

All indicators below are mandatory:

| ID | Requirement | Pass condition | Failure consequence |
|---|---|---|---|
| `READY_LOCKED` | Model, score, call family, passport and thresholds are frozen | Artifact hashes exist and match | `inconclusive: analysis_not_locked` |
| `READY_SPLIT` | Proper-training, calibration and frozen-test samples do not overlap | No sample identifier occurs in more than one split | `inconclusive: train_calibration_test_overlap` |
| `READY_GT` | Reference labels are available | Every mandatory evaluable call has an admissible reference label | `inconclusive: reference_labels_unavailable` |
| `READY_REFERENCE` | Reference-standard version and provenance are documented | Version, source and checksum are non-missing | `inconclusive: reference_standard_invalid` |
| `READY_DOMAIN` | Required domain identifiers are available | Every sample maps to exactly one prespecified domain | `inconclusive: domain_metadata_unavailable` |
| `READY_SAMPLE` | Sample identifiers are available | Every call maps to exactly one sample | `inconclusive: batch_metadata_invalid` |
| `READY_OUTPUTS` | All mandatory classifier outputs are available | Required probabilities, predicted labels and uncertainty scores exist | `inconclusive: mandatory_output_unavailable` |
| `READY_DENOMINATOR` | Minimum denominators below are met | All mandatory metric-specific minima pass | `inconclusive: minimum_denominator_not_met` |

Any readiness failure has precedence over local metric failure in the global decision. Local failures remain visible in the audit output.

## 4. Score and prediction-set construction

For binary classification with locked predicted probability \(p(x)\), the primary call-level nonconformity score is
\[
A(x,y)=1-p_y(x),
\]
where \(p_1(x)=p(x)\) and \(p_0(x)=1-p(x)\).

The score orientation is `larger_is_more_nonconforming`. The sample score is
\[
R_{di}=\max_{1\le j\le M_{di}}A(X_{dij},Y_{dij}).
\]

DA-SCP uses equal domain weights, equal sample weights within domain, a left weighted quantile, an atom \(1/(D+1)\) at \(+\infty\), and boundary inclusion. No target-batch recalibration is allowed.

If a real classifier does not expose class probabilities, `READY_OUTPUTS=0`; a surrogate score may not be introduced after test inspection.

## 5. Mandatory requirements

### 5.1 Conformal coverage

| Field | Frozen value |
|---|---|
| ID | `CP_SAMPLE_SIMULTANEOUS_COVERAGE` |
| Estimand | Probability that all calls of the target sample are covered |
| Target unit | sample within domain |
| Direction | `at_least` |
| Demonstration threshold | \(0.90\) |
| Decision bound | one-sided lower 95% bound |
| Empirical interval | hierarchical percentile bootstrap if domains are treated as random; sample-cluster bootstrap within each fixed domain |
| Minimum denominator | 50 unique samples overall; 30 per required empirical domain |
| Theoretical claim | DA-SCP finite-sample meta-marginal guarantee under complete-domain exchangeability |
| Domain claim | empirical only unless a separate conditional method is used |

The theoretical guarantee and empirical test-set interval must be reported separately. Passing the empirical criterion does not prove exchangeability; failing it is evidence against practical adequacy or assumptions.

For \(G\) required empirical domains, each domain-specific lower bound uses Bonferroni level
\[
1-\frac{0.05}{G}
\]
within this requirement family.

### 5.2 Path-weighted call coverage

| Field | Frozen value |
|---|---|
| ID | `CP_PATH_CALL_COVERAGE` |
| Mandatory | secondary mandatory |
| Estimand | coverage of a call chosen by equal-domain → equal-sample → equal-call sampling |
| Direction | `at_least` |
| Demonstration threshold | \(0.90\) |
| Decision bound | one-sided lower 95% bound |
| Interval | domain-then-sample percentile bootstrap |
| Minimum denominator | 50 unique samples and 100 calls |

This requirement cannot replace simultaneous sample coverage.

### 5.3 Sample-weighted Brier score

For sample \(i\),
\[
B_i=\frac1{M_i}\sum_{j=1}^{M_i}(p_{ij}-y_{ij})^2,
\qquad
\theta_{\mathrm{Brier}}=\frac1N\sum_{i=1}^N B_i.
\]

| Field | Frozen value |
|---|---|
| ID | `CALIBRATION_BRIER_SAMPLE` |
| Direction | `at_most` |
| Demonstration threshold | \(0.15\) |
| Decision bound | one-sided upper 95% bound |
| Interval | percentile sample-cluster bootstrap |
| Minimum denominator | 100 unique samples overall; 30 per required domain |

The call-weighted Brier score is descriptive and must be shown beside the primary sample-weighted value.

### 5.4 Calibration intercept

The locked recalibration model is
\[
\operatorname{logit}\Pr(Y=1)
=
\beta_0+\beta_1\operatorname{logit}(p).
\]

Probabilities are clipped only for estimation:
\[
p^\star=\min\{\max(p,10^{-6}),1-10^{-6}\}.
\]

| Field | Frozen value |
|---|---|
| ID | `CALIBRATION_INTERCEPT` |
| Direction | `inside` |
| Demonstration range | \([-0.10,0.10]\) |
| Decision interval | two-sided simultaneous 95% interval |
| Interval | percentile sample-cluster bootstrap |
| Minimum denominator | 100 unique samples, at least 20 positives and 20 negatives |

### 5.5 Calibration slope

| Field | Frozen value |
|---|---|
| ID | `CALIBRATION_SLOPE` |
| Direction | `inside` |
| Demonstration range | \([0.80,1.20]\) |
| Decision interval | two-sided simultaneous 95% interval |
| Interval | percentile sample-cluster bootstrap |
| Minimum denominator | 100 unique samples, at least 20 positives and 20 negatives |

Intercept and slope form one multiplicity family. Their simultaneous intervals use Bonferroni allocation across the two parameters and all required domains.

### 5.6 Error-detection discrimination

The binary target is whether the locked point prediction is incorrect. The predictor is the locked uncertainty score \(u\), oriented so larger means greater error risk.

| Field | Frozen value |
|---|---|
| ID | `ERROR_DETECTION_AUROC` |
| Direction | `at_least` |
| Demonstration threshold | \(0.70\) |
| Decision bound | one-sided lower 95% bound |
| Interval | percentile sample-cluster bootstrap |
| Minimum denominator | 100 unique samples, at least 20 errors and 20 correct calls |

AUPRC is descriptive because its baseline depends on error prevalence. It must be reported with the observed error prevalence but does not drive version 1.0 decisions.

### 5.7 Selective risk

Automatic acceptance is
\[
a_{ij}(\tau)=\mathbf1\{u_{ij}\le\tau\}.
\]

For each sample with at least one accepted call,
\[
r_i(\tau)=
\frac{\sum_j a_{ij}(\tau)\mathbf1\{\widehat y_{ij}\ne y_{ij}\}}
{\sum_j a_{ij}(\tau)}.
\]

The primary selective-risk estimand averages \(r_i(\tau)\) equally over samples having at least one accepted call.

| Field | Frozen value |
|---|---|
| ID | `SELECTIVE_RISK_SAMPLE` |
| Direction | `at_most` |
| Demonstration threshold | \(0.05\) |
| Decision bound | one-sided upper 95% bound |
| Interval | percentile sample-cluster bootstrap |
| Minimum denominator | 50 samples with ≥1 accepted call and 100 accepted calls |

Samples with no accepted calls are not assigned zero risk. Their number and fraction are reported separately.

### 5.8 Automatic-call coverage

For each sample,
\[
c_i(\tau)=\frac1{M_i}\sum_j a_{ij}(\tau),
\qquad
\theta_{\mathrm{auto}}(\tau)=\frac1N\sum_i c_i(\tau).
\]

| Field | Frozen value |
|---|---|
| ID | `AUTOMATIC_CALL_COVERAGE_SAMPLE` |
| Direction | `at_least` |
| Demonstration threshold | \(0.50\) |
| Decision bound | one-sided lower 95% bound |
| Interval | percentile sample-cluster bootstrap |
| Minimum denominator | 50 unique samples |

This requirement prevents a trivially low selective risk obtained by rejecting nearly all calls.

## 6. Locked abstention-threshold selection

Candidate thresholds are the 101 empirical quantiles \(0,0.01,\ldots,1.00\) of calibration uncertainty scores, deduplicated and sorted. This grid is generated without using calibration labels.

For every candidate, calibration labels are then used to calculate the one-sided upper 95% cluster-bootstrap bound for sample-weighted selective risk. A threshold is admissible only if:

1. the upper bound is at most \(0.05\);
2. at least 50 samples have an accepted call;
3. at least 100 calls are accepted;
4. the lower 95% bound for sample-weighted automatic-call coverage is at least \(0.50\).

Choose the admissible threshold with greatest point-estimated automatic-call coverage. If candidates tie, choose the smaller threshold. If none is admissible, the mandatory operational requirement fails with `no_admissible_threshold`; the calibration outcome is `non_conformant`, provided readiness is otherwise complete.

The selected \(\tau\) and its hash are frozen before test evaluation. The test set contributes no candidate threshold, tie-break, or orientation decision.

## 7. Required domains

The confirmatory domain family must be listed by immutable identifiers before test labels are opened:

```yaml
required_domains: REQUIRED_BEFORE_TEST
domain_definition_source: REQUIRED_BEFORE_TEST
minimum_unique_samples_per_domain: 30
unlisted_domains:
  analysis_role: exploratory
  global_decision_effect: none
```

The placeholder is intentional: no domain identifiers were available in the source context. The passport cannot be declared application-complete until this field is populated. Adding a poorly performing domain after viewing outcomes is forbidden; omitting a prespecified domain yields `inconclusive`.

## 8. Decision families

```yaml
multiplicity_families:
  conformal_empirical_domains:
    requirements:
      - CP_SAMPLE_SIMULTANEOUS_COVERAGE
      - CP_PATH_CALL_COVERAGE
    scope: all_required_domains
    method: bonferroni

  calibration_parameters:
    requirements:
      - CALIBRATION_INTERCEPT
      - CALIBRATION_SLOPE
    scope: all_required_domains
    method: bonferroni

  predictive_quality:
    requirements:
      - CALIBRATION_BRIER_SAMPLE
      - ERROR_DETECTION_AUROC
    scope: all_required_domains
    method: bonferroni

  selective_operation:
    requirements:
      - SELECTIVE_RISK_SAMPLE
      - AUTOMATIC_CALL_COVERAGE_SAMPLE
    scope: overall_locked_threshold
    method: bonferroni
```

Holm-adjusted decisions are sensitivity analyses and do not replace primary Bonferroni decisions.

## 9. Mandatory outputs

Every run must produce:

1. the complete audit row for every requirement and required domain;
2. call- and sample-weighted point estimates side by side;
3. unadjusted descriptive 95% intervals;
4. multiplicity-adjusted decision bounds;
5. numbers of calls, samples and domains in every denominator;
6. counts of invalid bootstrap replicates;
7. the locked \(\tau\), its calibration curve and one frozen test point;
8. DA-SCP threshold, including whether it is \(+\infty\);
9. theoretical guarantee scope and empirical validation scope as separate fields;
10. global `conformant/non_conformant/inconclusive` outcome with all reason codes.

## 10. Freeze-completion checklist

The methodological passport is fixed, but a particular application is not fully locked until the following placeholders are resolved:

- `required_domains`;
- external source for each application-specific acceptance threshold;
- classifier artifact hash;
- score implementation hash;
- split manifest and data checksums;
- reference-standard version;
- exact output family included in the sample maximum.

For the next full simulation run, the demonstration thresholds above are fixed; any later change requires a new version and a complete rerun. The study may be called confirmatory only if this passport and the corresponding code commit are made immutable before that run. For a real-data case study, replacing a demonstration threshold requires a cited external rationale and a new passport version created before test evaluation.
