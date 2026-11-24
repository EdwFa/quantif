# Usage: python3 convert_from_free_format.py ../mdpi/manuscript.tex manuscript_ai.tex
"""Convert the free-format MDPI manuscript into the official MDPI template for the journal AI."""
import re
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text(encoding="utf-8")
out = Path(sys.argv[2])

body = src[src.index(r"\section{Introduction}"):src.index(r"\bigskip" "\n" r"\noindent\textbf{Author Contributions:}")]
appendix = src[src.index(r"\section{Proof of Proposition"):src.index(r"\begin{thebibliography}")]
bib = src[src.index(r"\begin{thebibliography}{99}"):src.index(r"\end{thebibliography}") + len(r"\end{thebibliography}")]

def back(name):
    m = re.search(r"\\noindent\\textbf\{" + re.escape(name) + r":\}\s*(.*?)\n\n", src, re.S)
    return m.group(1).strip()

# --- body adjustments
body = body.replace(r"\begin{proposition}", r"\begin{Proposition}").replace(r"\end{proposition}", r"\end{Proposition}")
body = body.replace(r"\includegraphics[width=0.82\linewidth]{figure1_flow.png}", r"\includegraphics[width=11.5cm]{figures/figure1_flow.png}")
body = body.replace(r"\includegraphics[width=\linewidth]{figure2_screening_illustration.png}", r"\includegraphics[width=\linewidth]{figures/figure2_screening_illustration.png}")
body = body.replace(r"\includegraphics[width=0.92\linewidth]{figure3_screening_replications.png}", r"\includegraphics[width=\linewidth]{figures/figure3_screening_replications.png}")
body = body.replace(r"\includegraphics[width=0.62\linewidth]{figure4_binary_centers.png}", r"\includegraphics[width=9cm]{figures/figure4_binary_centers.png}")

# wide figures and tables span the left margin as in the template
def widen(text, env, labels):
    for label in labels:
        start = text.rfind(r"\begin{" + env + "}[H]", 0, text.index(r"\label{" + label + "}"))
        end = text.index(r"\end{" + env + "}", start)
        block = text[start:end]
        opener = r"\begin{" + env + "}[H]"
        inner = block[len(opener):]
        inner = inner.replace(r"{\linewidth}", r"{\fulllength}")
        new = opener + "\n" + r"\begin{adjustwidth}{-\extralength}{0cm}" + inner.rstrip() + "\n" + r"\end{adjustwidth}" + "\n"
        text = text[:start] + new + text[end:]
    return text

body = widen(body, "table", ["tab:levels", "tab:spec", "tab:systems", "tab:cal", "tab:five", "tab:series", "tab:binres"])
body = widen(body, "figure", ["fig:illustration", "fig:series"])
body = body.replace(r"\includegraphics[width=\fulllength]", r"\includegraphics[width=\fulllength]")
body = body.replace(r"\small\centering" "\n", "").replace(r"\footnotesize\centering" "\n", r"\footnotesize" "\n")
body = body.replace(r"\centering" "\n" r"\includegraphics", r"\includegraphics")

# --- appendix: proof environment instead of a black square
appendix = appendix.replace(
    r"Let $E_j^{-}=\{\theta_j<L_j\}$",
    r"\begin{proof}" "\n" r"Let $E_j^{-}=\{\theta_j<L_j\}$",
).replace(r"whence $P(\DU=\text{fail})\to1$. $\blacksquare$", r"whence $P(\DU=\text{fail})\to1$." "\n" r"\end{proof}")
appendix = appendix.replace(r"\section{Proof of Proposition~\ref{prop:rule}}\label{app:proof}",
                            r"\section{Proof of Proposition~\ref{prop:rule}}\label{app:proof}")

bib = bib.replace(r"\begin{thebibliography}{99}" "\n" r"\small" "\n", r"\begin{thebibliography}{999}" "\n")

abstract = (
    r"Artificial intelligence (AI) diagnostic systems increasingly close cases without a clinician, yet pre-market "
    r"testing mainly confirms average accuracy, and a confidence interval for sensitivity does not show whether the "
    r"per-case probability, uncertainty score and abstention can be trusted. We propose an acceptance rule for the "
    r"uncertainty quantification of a locked system. The outcome is \emph{pass} if every 95\% interval of a "
    r"pre-specified component lies within its acceptable region (an intersection--union test; the probability of a "
    r"false pass is at most 0.025), \emph{fail} if any component, including a single center, is proven to violate it, "
    r"and \emph{inconclusive} otherwise. In a screening simulation (12,000 patients, two centers, 500 replications), "
    r"the components were calibration slope, calibration-in-the-large, the AUC of the uncertainty score for misses, the "
    r"share of misses returned to the clinician and target-class coverage per center. Calibrated, overconfident, "
    r"random-uncertainty and risk-underestimating systems had identical sensitivity (0.903) and negative predictive "
    r"value (0.993). The rule failed the overconfident and risk-underestimating systems in 100\% of replications, the "
    r"random score in 90.2\% and a shift in an unrepresented center in 82.6\%; the calibrated system passed in 68.6\% "
    r"and never failed. Uncertainty quantification separates systems that accuracy cannot and should be part of testing "
    r"AI systems that close cases autonomously."
)

abbrev = src[src.index(r"\noindent\begin{tabular}{@{}ll}"):src.index(r"\end{tabular}", src.index(r"\noindent\begin{tabular}{@{}ll}")) + len(r"\end{tabular}")]

tex = r"""%  LaTeX support: latex@mdpi.com
%  Prepared from the MDPI template (ACS citation style) for the journal AI.
\documentclass[ai,article,submit,pdftex,moreauthors]{Definitions/mdpi}

% MDPI internal commands - do not modify
\firstpage{1}
\makeatletter
\setcounter{page}{\@firstpage}
\makeatother
\pubvolume{1}
\issuenum{1}
\articlenumber{0}
\pubyear{2026}
\copyrightyear{2026}
\datereceived{ }
\daterevised{ }
\dateaccepted{ }
\datepublished{ }

%=================================================================
\newcommand{\DU}{\Delta_U}
\newcommand{\logit}{\operatorname{logit}}
\newcommand{\expit}{\operatorname{expit}}
\newcommand{\phat}{\widehat p}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\appendixtitles{yes}

%=================================================================
\Title{Same Accuracy, Different Trust: Uncertainty Quantification in Clinical AI Diagnostics}

\Author{Eduard Fartushnyi $^{1,}$*, Georgy Lebedev $^{1}$ and Yuri Orlov $^{1}$}

\AuthorNames{Eduard Fartushnyi, Georgy Lebedev and Yuri Orlov}

\address[1]{%
$^{1}$ \quad Sechenov First Moscow State Medical University (Sechenov University), Moscow, Russia}

\corres{Correspondence: [e-mail to be added]}

\abstract{""" + abstract + r"""}

\keyword{uncertainty quantification; calibration; selective classification; conformal prediction; trustworthy AI; medical AI; acceptance testing; intersection--union test; diagnostic accuracy; screening}

%=================================================================
\begin{document}
\sloppy

""" + body.rstrip() + r"""

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
\vspace{6pt}

\authorcontributions{""" + back("Author Contributions") + r"""}

\funding{""" + back("Funding") + r"""}

\institutionalreview{""" + back("Institutional Review Board Statement") + r"""}

\informedconsent{""" + back("Informed Consent Statement") + r"""}

\dataavailability{""" + back("Data Availability Statement") + r"""}

\acknowledgments{""" + back("Acknowledgments") + r"""}

\conflictsofinterest{""" + back("Conflicts of Interest") + r"""}

\abbreviations{Abbreviations}{%
The following abbreviations are used in this manuscript:\\

""" + abbrev + r"""
}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
\appendixstart
\appendix
""" + appendix.rstrip() + r"""

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
\begin{adjustwidth}{-\extralength}{0cm}

\reftitle{References}

""" + bib + r"""

\PublishersNote{}
\end{adjustwidth}
\end{document}
"""
out.write_text(tex, encoding="utf-8")
words = re.sub(r"\\[a-zA-Z]+\{|[{}$\\]", " ", abstract).split()
print("abstract words", len(words))
