---
cursor:
  subagentId: "bc-f7499ce2-ffc4-50e8-b540-df5d88d4d2b2"
---

# Locked decision protocol, version 1.0

**Status:** normative specification  
**Applies to:** evaluation of a locked classifier after conformal calibration  
**Output vocabulary:** `conformant`, `non_conformant`, `inconclusive`

## 1. Purpose

This protocol maps prespecified requirements and observed estimates to one auditable decision. It prevents:

- silent removal of an unavailable mandatory output;
- treating an empty or undersized denominator as zero risk;
- selecting thresholds or domains after test outcomes are known;
- converting empirical domain validation into a conformal guarantee;
- returning `conformant` from an empty conjunction.

The decision layer is distinct from DA-SCP. DA-SCP constructs prediction sets and has its own meta-marginal guarantee. This protocol evaluates all mandatory requirements, including coverage, calibration, abstention, and domain-specific empirical criteria.

## 2. Required inputs

For role \(t\), the passport defines a non-empty set of mandatory requirements
\[
J_{\mathrm{req}}(t)=\{j_1,\ldots,j_m\},\qquad m\ge1.
\]

For every \(j\in J_{\mathrm{req}}(t)\), the passport must contain:

```yaml
id: unique_string
mandatory: true
metric: fully_specified
estimand: fully_specified
target_unit: sample | call | domain_sample
direction: at_least | at_most | inside
threshold: scalar_or_closed_interval
confidence_level: value
interval_sidedness: lower | upper | two_sided
interval_method: fully_specified
resampling_unit: none | sample | domain_then_sample
required_domains: explicit_list_or_all_prespecified
minimum_denominator: positive_integer
multiplicity_family: family_id
undefined_policy: inconclusive
unavailable_policy: inconclusive
```

Missing fields make the passport invalid before analysis. They may not be inferred from test results.

## 3. Readiness

The following indicators are evaluated before the global decision:

\[
\begin{aligned}
I_{\mathrm{locked}}&=\mathbf1\{\text{model, scores, thresholds, and passport were frozen}\},\\
I_{\mathrm{independence}}&=\mathbf1\{\text{declared train/calibration/test separation holds}\},\\
I_{\mathrm{GT}}&=\mathbf1\{\text{required reference labels are available and admissible}\},\\
I_{\mathrm{denominator}}&=\mathbf1\{\text{all mandatory minimum denominators are met}\},\\
I_{\mathrm{batch}}&=\mathbf1\{\text{batch/domain metadata required by the passport are valid}\},\\
I_{\mathrm{reference}}&=\mathbf1\{\text{reference standard and provenance checks pass}\},\\
I_{\mathrm{outputs}}&=\mathbf1\{J_{\mathrm{req}}(t)\subseteq J_{\mathrm{avail}}(M,D)\}.
\end{aligned}
\]

Overall readiness is
\[
Ready_U(t)=
I_{\mathrm{locked}}\land
I_{\mathrm{independence}}\land
I_{\mathrm{GT}}\land
I_{\mathrm{denominator}}\land
I_{\mathrm{batch}}\land
I_{\mathrm{reference}}\land
I_{\mathrm{outputs}}.
\]

Every zero indicator must produce one or more machine-readable reason codes. A failed readiness check does not erase local estimates or local failures; they remain in the audit table. It only determines the precedence of the global decision.

## 4. Local three-way status

Let \(\widehat C_j=[L_j,U_j]\) be the prespecified confidence set for estimand \(\theta_j\).

### Requirement \(\theta_j\ge\tau_j\)

\[
S_j=
\begin{cases}
\mathrm{pass},&L_j\ge\tau_j,\\
\mathrm{fail},&U_j<\tau_j,\\
\mathrm{inconclusive},&L_j<\tau_j\le U_j.
\end{cases}
\]

### Requirement \(\theta_j\le\tau_j\)

\[
S_j=
\begin{cases}
\mathrm{pass},&U_j\le\tau_j,\\
\mathrm{fail},&L_j>\tau_j,\\
\mathrm{inconclusive},&L_j\le\tau_j<U_j.
\end{cases}
\]

### Requirement \(a_j\le\theta_j\le b_j\)

\[
S_j=
\begin{cases}
\mathrm{pass},&[L_j,U_j]\subseteq[a_j,b_j],\\
\mathrm{fail},&[L_j,U_j]\cap[a_j,b_j]=\varnothing,\\
\mathrm{inconclusive},&\text{otherwise}.
\end{cases}
\]

Boundary equality is acceptable. A confidence set touching a threshold may pass only when it lies wholly in the acceptable region.

If the estimate or interval is unavailable, undefined, non-finite contrary to its specification, based on an insufficient denominator, or invalid after multiplicity adjustment, then
\[
S_j=\mathrm{inconclusive}.
\]
It is forbidden to replace such a result with `pass`.

## 5. Multiplicity

All mandatory local domain checks belonging to one declared family must use the passport's simultaneous procedure before local statuses are assigned.

The default confirmatory strategy is Holm-adjusted one-sided inference within each prespecified family. Bonferroni is permitted if declared in the passport. Unadjusted intervals may be reported descriptively but cannot drive the confirmatory global decision when more than one mandatory local hypothesis belongs to the family.

Adding a domain or output after viewing test results creates a new exploratory family and cannot change the confirmatory decision.

## 6. Global decision

Define
\[
Q_U(t,M)=\bigwedge_{j\in J_{\mathrm{req}}(t)}
\mathbf1\{S_j=\mathrm{pass}\}.
\]

The global decision uses the following strict precedence:

```text
if passport is invalid or J_req is empty:
    return inconclusive, invalid_or_empty_passport

evaluate every mandatory requirement and preserve its audit row

if Ready_U == 0:
    return inconclusive, all_readiness_reason_codes

if any mandatory status == fail:
    return non_conformant, all_mandatory_fail_reason_codes

if any mandatory status == inconclusive:
    return inconclusive, all_mandatory_inconclusive_reason_codes

return conformant, all_mandatory_requirements_passed
```

Consequences:

- an unavailable mandatory output can never yield `conformant`;
- an empty technically available metric set can never yield `conformant`;
- when readiness fails and another local metric fails, the global result is `inconclusive`, but the local `fail` remains visible;
- `non_conformant` is returned only when readiness is complete and at least one mandatory requirement conclusively fails;
- `conformant` requires complete readiness and `pass` for every mandatory requirement.

## 7. Abstention threshold

The uncertainty score orientation is frozen as:

> larger values indicate greater uncertainty or error risk.

Automatic acceptance at threshold \(\tau\) is
\[
a_i(\tau)=\mathbf1\{u_i\le\tau\}.
\]

The threshold is fitted only on calibration data:

1. evaluate a finite, prespecified grid \(\mathcal T\);
2. retain thresholds whose prespecified upper confidence bound for selective risk does not exceed \(r_{\mathrm{req}}\);
3. select the retained threshold with greatest automatic-call coverage;
4. break ties in favor of the more conservative threshold;
5. if no threshold is admissible, return `no_admissible_threshold`;
6. lock the selected threshold before evaluating test outcomes.

An empty or undersized accepted set produces `inconclusive`, not zero risk. No-call observations remain in the total-volume and disposition report.

The passport must state whether `no_admissible_threshold` is itself a mandatory `fail` or an `inconclusive` readiness outcome. This choice cannot be made after calibration.

## 8. Reason-code vocabulary

### Passport and locking

- `invalid_passport`
- `empty_required_set`
- `analysis_not_locked`
- `test_data_used_for_tuning`
- `threshold_not_prespecified`
- `domain_family_not_prespecified`

### Availability and data

- `mandatory_output_unavailable`
- `reference_labels_unavailable`
- `reference_standard_invalid`
- `train_calibration_test_overlap`
- `domain_metadata_unavailable`
- `batch_metadata_invalid`
- `minimum_denominator_not_met`
- `empty_denominator`
- `required_class_absent`

### Estimation

- `metric_undefined`
- `interval_undefined`
- `insufficient_unique_clusters`
- `excess_invalid_bootstrap_replicates`
- `multiplicity_adjustment_failed`
- `no_admissible_threshold`

### Local result

- `requirement_passed`
- `requirement_failed_below_minimum`
- `requirement_failed_above_maximum`
- `requirement_failed_outside_range`
- `interval_overlaps_acceptance_boundary`

### Global result

- `all_mandatory_requirements_passed`
- `mandatory_requirement_failed`
- `readiness_failed`
- `mandatory_requirement_inconclusive`

Implementations may add more specific subcodes but may not change the meaning of these codes.

## 9. Mandatory audit output

The evaluator must save one row for every mandatory requirement, including unavailable requirements:

```yaml
requirement_id:
mandatory:
available:
domain:
metric:
estimand:
target_unit:
estimate:
confidence_interval:
adjusted_confidence_level:
threshold:
direction:
denominator_calls:
denominator_samples:
denominator_domains:
status:
reason_codes: []
```

The top-level record must contain:

```yaml
protocol_version: "1.0"
method_version: "DA-SCP-1.0"
passport_hash:
model_hash:
calibration_data_hash:
test_data_hash:
ready: true_or_false
readiness_indicators: {}
global_decision:
global_reason_codes: []
```

## 10. Required decision tests

Before application to real data, the single decision function must pass:

1. all mandatory requirements pass → `conformant`;
2. one mandatory fail with complete readiness → `non_conformant`;
3. one mandatory inconclusive with complete readiness → `inconclusive`;
4. missing mandatory output → `inconclusive`;
5. readiness failure plus local fail → global `inconclusive`, local fail preserved;
6. empty required set → `inconclusive`;
7. empty available set → `inconclusive`;
8. confidence interval touching an acceptable boundary → deterministic boundary result;
9. zero or undersized denominator → `inconclusive`;
10. no admissible abstention threshold → passport-prespecified result;
11. permutation of audit-table rows → unchanged global result;
12. adding a non-mandatory descriptive result → unchanged global result.

## 11. Remaining application-level freeze

The logic above is fixed. Before the first confirmatory run, the application passport must still provide:

- the exact mandatory metric list;
- all numerical acceptance thresholds;
- all minimum denominators;
- interval methods and fallback rules;
- bootstrap replication count and seed policy;
- multiplicity families;
- the policy for `no_admissible_threshold`;
- the fixed calibration/test split and artifact hashes.

Until those values are supplied, the decision engine is specified but the bioinformatics application is not fully frozen.
