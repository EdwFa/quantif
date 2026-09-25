# Cover letter

**To:** Editor-in-Chief, *Bioinformatics & AI*  
**Journal:** https://enigma.ist/j/bioinformatics-ai  
**Manuscript type:** original research (method)  
**Review:** double-blind  
**Language:** English

**Title:** A Role-Specific Interval Protocol for Evaluating Uncertainty in Locked Bioinformatics Classifiers

Dear Editor,

Please consider the enclosed manuscript for *Bioinformatics & AI*. The paper is an evaluation protocol for locked AI classifiers used on molecular data (variant pathogenicity, NGS taxonomic or diagnostic classification, prognostic signatures, companion diagnostics). It is not a new sequence architecture.

The journal scope includes AI methods for genomics and explainable AI in diagnostics. The gap we address is narrower than model accuracy: a class probability or quality score is not evidence that confidence in an individual call is justified, especially under batch effects, pipeline-version changes, and repeated calls from the same sample.

**Contributions**

1. A role-specific observation model with the sample as the independent unit and laboratory/batch/pipeline version as the heterogeneity domain.
2. A formal map from a locked classifier and prespecified requirements to interval estimates, local statuses, a composite criterion $Q_U$, and a three-level decision.
3. Treatment of abstention as a declared no-call route rather than silent exclusion.
4. A confirmatory Monte Carlo study (seven scenarios, 1000 replications) showing that identical Accuracy can hide miscalibration, that a random quality score fails as a no-call rule, and that global conformal coverage can hide a failing laboratory domain.

**What the manuscript does not claim**

The simulation is a statistical analogue, not a GATK/DeepVariant analysis. The decision does not prove biological truth beyond the reference standard and does not prove clinical utility.

**Compliance with journal requirements**

- Official LaTeX template; `\journalfinalcopy` left commented (double-blind).
- Abstract 250 words; eight keywords.
- Structure: Introduction, Related Work, Methods, Experiments, Discussion, Conclusion, Data and Code Availability.
- Numeric citations; `thebibliography`.
- Figures at 300 DPI (PNG).
- No individual genomic data; AI writing assistance is disclosed in the manuscript.
- The work is original and is not under review elsewhere in this English journal format.

Suggested reviewers may be assigned by the editorial office. We declare no competing interests.

Submission portal: https://enigma.ist/user/papers/create?journal=019d5da3-93ce-7211-b401-89fb9bd886d1

Sincerely,  
Eduard Fartushnyi  
Sechenov University  
[Email]  
[ORCID]
