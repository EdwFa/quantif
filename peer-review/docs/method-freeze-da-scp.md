---
cursor:
  subagentId: "bc-f7499ce2-ffc4-50e8-b540-df5d88d4d2b2"
---

# DA-SCP method freeze, version 1.0

**Freeze date:** 2026-09-25  
**Status:** normative specification for implementation, simulation, and manuscript text  
**Full theorem and proof:** `docs/formal-domain-aware-conformal-method.md`

## 1. Scientific position

The method is named **Domain-Aware Sample-level Conformal Prediction (DA-SCP)**.

DA-SCP is an HCP-style specialization for a locked classifier and a prespecified hierarchy
\[
\text{domain}\rightarrow\text{sample}\rightarrow\text{dependent calls}.
\]
It must not be presented as the first hierarchical or cluster-aware conformal predictor. The methodological contribution is the complete composition of:

1. a sample-level simultaneous-call score;
2. equal domain weighting;
3. equal sample weighting within domain;
4. an exact finite-sample meta-marginal guarantee under exchangeability of complete domain arrays;
5. integration into a prespecified, auditable `pass/fail/inconclusive` protocol for a locked pipeline.

## 2. Frozen target

The primary target is:

> all calls of a uniformly selected sample from a uniformly selected new exchangeable domain.

For calibration domains \(d=1,\ldots,D\), let \(N_d\) be the number of samples and \(M_{di}\) the number of calls for sample \(i\). Let the locked call-level nonconformity score be
\[
S_{dij}=A(X_{dij},Y_{dij}),
\]
where larger values are more nonconforming.

The primary sample score is frozen as
\[
R_{di}=\max_{1\le j\le M_{di}}S_{dij}.
\]

The primary coverage event is
\[
\bigcap_{j=1}^{M_{D+1,I^\star}}
\{Y_{D+1,I^\star,j}\in C(X_{D+1,I^\star,j})\},
\]
where \(I^\star\) is conditionally uniform among the samples in the new domain.

This target is not interchangeable with:

- coverage of a random pooled call;
- average call-level coverage;
- coverage of every sample in a new domain;
- coverage conditional on a named laboratory;
- coverage of a sample selected because it appears difficult;
- simultaneous coverage across outputs omitted from the frozen maximum score.

## 3. Frozen calibration algorithm

The prediction set at threshold \(q\) is
\[
C_q(x)=\{y:A(x,y)\le q\}.
\]

The calibration measure is fixed as
\[
\widehat\mu=
\frac{1}{D+1}\delta_{+\infty}
+
\sum_{d=1}^{D}\sum_{i=1}^{N_d}
\frac{1}{(D+1)N_d}\delta_{R_{di}}.
\]

The threshold is the left weighted quantile
\[
\widehat q_\alpha
=
\inf\{t:\widehat\mu((-\infty,t])\ge1-\alpha\}.
\]

The following implementation choices are normative:

- each domain has total mass \(1/(D+1)\);
- each sample in domain \(d\) has mass \(1/[(D+1)N_d]\);
- the remaining mass \(1/(D+1)\) is an atom at \(+\infty\);
- the quantile is left-continuous as defined above;
- boundary scores are included through \(A(x,y)\le\widehat q_\alpha\);
- ties are never broken by undocumented jitter;
- if \(\alpha<1/(D+1)\), the threshold is \(+\infty\);
- the finite threshold must never be forced to the largest observed score when the required weighted quantile lies at the infinity atom.

No pooled-call or pooled-sample quantile may be substituted for this domain-balanced quantile in the primary analysis.

## 4. Frozen assumptions and guarantee

The guarantee requires:

1. **External exchangeability:** the complete calibration and new-domain arrays are exchangeable at the domain level, conditional on proper-training data and the locked procedure.
2. **Permutation equivariance:** domain, sample, and call identifiers do not alter the score except through prespecified covariates.
3. **Uniform target sampling:** the target sample is selected uniformly from the realized new-domain batch.
4. **No calibration leakage:** model fitting, score definition, included outputs, aggregation, \(\alpha\), and tuning choices are frozen independently of calibration and test labels as specified in the analysis plan.

Under these assumptions,
\[
\Pr\!\left\{
\forall j\le M_{D+1,I^\star}:
Y_{D+1,I^\star,j}\in
C_{\widehat q_\alpha}(X_{D+1,I^\star,j})
\right\}
\ge1-\alpha.
\]

The probability is meta-marginal over a new exchangeable domain and a uniformly selected sample within it. It is finite-sample and allows unequal, potentially informative realized values of \(N_d\) and \(M_{di}\) for this specific finite-batch estimand.

The guarantee is explicitly not:

- domain-conditional coverage;
- validity under arbitrary laboratory shift;
- exact equality to \(1-\alpha\);
- a statement about future samples obtained under a different recruitment mechanism;
- a consequence of cluster bootstrap;
- a simultaneous guarantee for several separately calibrated outputs or requirements.

## 5. Locked-pipeline contract

The following fields must be frozen before the test labels are inspected:

```yaml
method: DA-SCP
method_version: "1.0"
score_definition: REQUIRED
score_orientation: larger_is_more_nonconforming
included_outputs: REQUIRED
aggregation_within_sample: maximum
domain_weighting: equal
sample_weighting_within_domain: equal
target_unit: random_sample_in_random_exchangeable_domain
coverage_event: all_calls_of_target_sample
alpha: REQUIRED
quantile: left_weighted_with_outer_infinity_atom
ties: include_boundary
domain_sampling_assumption: exchangeable_complete_domain_arrays
guarantee_scope: finite_sample_meta_marginal
test_threshold_adaptation: forbidden
```

Changing any required field creates a new method version and requires a new proof/validation; it is not a sensitivity analysis of version 1.0.

## 6. Separation from empirical domain validation

DA-SCP and domain validation answer different questions:

- **DA-SCP:** prospective meta-marginal coverage under exchangeability of complete domains.
- **Empirical domain validation:** observed coverage and uncertainty within each available laboratory or technical domain.

For a non-exchangeable external laboratory, the manuscript must not transfer the DA-SCP guarantee. Its result is reported as empirical validation using prespecified sample-level estimands, cluster-aware intervals, minimum denominators, multiplicity control, and `pass/fail/inconclusive` reason codes.

An empirical local interval does not create a Mondrian or domain-conditional conformal guarantee.

## 7. Secondary analysis

A random-call path-weighted variant is allowed only as a named secondary estimand:
\[
\widehat\mu_{\mathrm{path}}
=
\frac1{D+1}\delta_{+\infty}
+
\frac1{D+1}
\sum_{d=1}^{D}
\frac1{N_d}\sum_{i=1}^{N_d}
\frac1{M_{di}}\sum_{j=1}^{M_{di}}\delta_{S_{dij}}.
\]

It must use separate metadata:

```yaml
target_unit: random_call_on_equal_domain_equal_sample_equal_call_path
coverage_event: target_call_only
analysis_role: secondary
```

It may not replace the maximum-score primary analysis after results are known.

## 8. Acceptance criteria for the reference implementation

Before simulation or real-data analysis, the implementation must verify:

1. total calibration mass, including \(+\infty\), equals one;
2. every domain has mass \(1/(D+1)\), regardless of \(N_d\);
3. \(\alpha<1/(D+1)\) returns \(+\infty\);
4. equality at the threshold is covered;
5. domain, sample, and call permutations do not change the result;
6. ties do not depend on sorting order;
7. increasing a calibration score cannot decrease the threshold;
8. decreasing \(\alpha\) cannot decrease the threshold;
9. \(\max_jS_{ij}\le q\) is equivalent to coverage of all calls of sample \(i\);
10. no test label can alter the calibration threshold;
11. primary and path-weighted APIs cannot silently substitute for each other;
12. for \(N_d=1\), the result equals ordinary split conformal on \(D\) scores with index \(\lceil(D+1)(1-\alpha)\rceil\), including the infinity case.

## 9. Frozen manuscript claim

> We use an HCP-style, domain-balanced calibration rule with a prespecified sample-level maximum nonconformity score. Under exchangeability of complete domain arrays, the procedure provides finite-sample meta-marginal simultaneous-call coverage for a uniformly selected sample from a new exchangeable domain. We do not interpret this result as domain-conditional validity or as protection against arbitrary laboratory shift; non-exchangeable external domains are evaluated empirically with separate cluster-aware intervals and prespecified audit rules.

## 10. Decisions intentionally left data-specific

The method is frozen, but the following must be supplied by the application passport before analysis:

- exact call-level nonconformity score;
- label space and construction of \(C_q(x)\);
- included output family;
- \(\alpha\);
- domain and sample identifiers;
- minimum empirical-validation denominators;
- interval method and bootstrap replication policy;
- multiplicity family;
- acceptance thresholds and reason codes.

These fields may differ between applications but cannot be selected using frozen test outcomes.
