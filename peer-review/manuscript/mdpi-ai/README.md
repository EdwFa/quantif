# Version for the MDPI journal *AI* (official MDPI LaTeX template, ACS citation style)

Files for submission (upload the whole folder or zip it):
- `manuscript_ai.tex` — main file, class option `ai` (`\documentclass[ai,article,submit,pdftex,moreauthors]{Definitions/mdpi}`)
- `Definitions/` — MDPI class, styles and logos from the template archive
- `figures/` — figures 1–4 (PNG, 300 dpi)
- `manuscript_ai.pdf` — compiled preview

Build: `pdflatex -shell-escape manuscript_ai.tex` (twice). `-shell-escape` lets the class convert the EPS logos;
on Overleaf this happens automatically. References are an internal `thebibliography` in MDPI (ACS) style.

To be completed by the authors: corresponding e-mail and ORCID (`\orcidA{}`), postal address of the affiliation,
Author Contributions (CRediT), confirmation of the generative-AI statement in Acknowledgments.
