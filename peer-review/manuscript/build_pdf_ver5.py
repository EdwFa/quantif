#!/usr/bin/env python3
"""Build a journal-style PDF from a manuscript markdown file (default: ver5)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
import shutil
import sys

STEM = sys.argv[1] if len(sys.argv) > 1 else "uncertainty-method-ver5"
MD = ROOT / f"{STEM}.md"
TEX = ROOT / f"{STEM}.tex"
PDF = ROOT / f"{STEM}.pdf"
FIGURES = ROOT.parents[1] / "soft" / "article_uncertainty_results"

PREAMBLE = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[a4paper,margin=2.1cm]{geometry}
\usepackage{fontspec}
\usepackage{polyglossia}
\setmainlanguage{russian}
\setotherlanguage{english}
\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}\setmonofont{Times New Roman}\newfontfamily\cyrillicfonttt{Times New Roman}}{\setmainfont{Liberation Serif}\setmonofont{Liberation Mono}\newfontfamily\cyrillicfonttt{Liberation Mono}}
\IfFontExistsTF{Arial}{\setsansfont{Arial}}{\setsansfont{Liberation Sans}}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{rotating}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\usepackage{float}
\usepackage{caption}
\captionsetup{labelformat=empty,skip=4pt}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{setspace}
\usepackage[hyphens]{url}
\usepackage{hyperref}
\hypersetup{colorlinks=true,linkcolor=black,citecolor=black,urlcolor=blue!50!black}
\setstretch{1.15}
\emergencystretch=2em
\sloppy
\hyphenation{con-for-mal pre-dic-tion in-ter-cept boot-strap non-con-form-ity Wil-son Mond-rian}
\setlist[enumerate]{leftmargin=1.6em,itemsep=0.25em}
\graphicspath{{%s/}{%s/screening/}{%s/screening_v2/}}
""" % (
    FIGURES.as_posix().replace("\\", "/"),
    FIGURES.as_posix().replace("\\", "/"),
    FIGURES.as_posix().replace("\\", "/"),
)


ENGLISH_PHRASES = (
    "split conformal prediction",
    "Bias-corrected bootstrap",
    "nonconformity score",
    "Brier score",
    "Mondrian",
    "conformal",
    "intercept",
    "bootstrap",
    "Wilson",
    "Brier",
    "ADEMP",
    "IMDRF",
    "STARD-AI",
    "TRIPOD+AI",
    "intersection-union test",
    "offset",
    "Mondrian",
    "FDA",
    "ECE",
    "BCa",
    "AUROC",
)


def wrap_english(text: str) -> str:
    pattern = "|".join(re.escape(phrase) for phrase in ENGLISH_PHRASES)
    return re.sub(pattern, lambda m: r"\textenglish{%s}" % m.group(0), text)


def escape_text(text: str) -> str:
    parts = re.split(r"(\$[^$]+\$)", text)
    out = []
    for part in parts:
        if part.startswith("$") and part.endswith("$"):
            out.append(part)
            continue
        part = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", lambda m: r"\url{%s}" % m.group(2), part)
        part = part.replace("&", r"\&")
        part = part.replace("%", r"\%")
        part = part.replace("#", r"\#")
        part = part.replace("_", r"\_")
        part = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", part)
        part = wrap_english(part)
        out.append(part)
    return "".join(out)


def markdown_field(stripped: str) -> str:
    return re.sub(r"^\*\*[^*]+:\*\*\s*", "", stripped).replace("**", "").strip()


def inline(text: str) -> str:
    return escape_text(text.strip())


def parse_table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    rows = []
    for line in lines:
        if re.match(r"^\s*\|?\s*-+", line):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows[0], rows[1:]


def table_tex(caption: str, header: list[str], body: list[list[str]]) -> str:
    n = len(header)
    sideways = n >= 8
    if n == 10:
        weights = (1.45, 0.68, 0.64, 0.64, 0.78, 0.64, 1.22, 1.20, 1.45, 1.30)
        colspec = "".join(r">{\hsize=%.2f\hsize\raggedright\arraybackslash}X" % w for w in weights)
    elif n >= 5:
        first = 1.7
        rest = (n - first) / (n - 1)
        weights = (first,) + (rest,) * (n - 1)
        colspec = "".join(r">{\hsize=%.3f\hsize\raggedright\arraybackslash}X" % w for w in weights)
    else:
        colspec = "Y" * n
    head = " & ".join(r"\textbf{%s}" % inline(cell) for cell in header) + r" \\"
    data = []
    for row in body:
        row = (row + [""] * n)[:n]
        data.append(" & ".join(inline(cell) for cell in row) + r" \\")
    env = "sidewaystable" if sideways else "table"
    size = r"\footnotesize" if sideways else (r"\small" if n >= 4 else "")
    return "\n".join(
        line
        for line in [
            r"\begin{%s}%s" % (env, "" if sideways else "[H]"),
            r"\centering",
            size,
            r"\setlength{\tabcolsep}{3pt}",
            r"\caption{%s}" % inline(caption),
            r"\begin{tabularx}{%s}{%s}" % (r"\textheight" if sideways else r"\linewidth", colspec),
            r"\toprule",
            head,
            r"\midrule",
            *data,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{%s}" % env,
        ]
        if line
    )


def convert(md: str) -> str:
    lines = md.splitlines()
    chunks: list[str] = []
    i = 0
    title = ""
    authors = affiliation = conflict = funding = ""
    abstract_parts: list[str] = []
    keywords = ""
    in_abstract = False
    in_refs = False
    refs: list[str] = []
    pending_table_caption = ""
    pending_figure_caption = ""

    def flush_abstract() -> None:
        nonlocal in_abstract
        if not in_abstract:
            return
        in_abstract = False
        chunks.append(r"\begin{abstract}")
        chunks.extend(abstract_parts)
        if keywords:
            chunks.append(r"\par\medskip\noindent\textbf{Ключевые слова:} " + inline(keywords))
        chunks.append(r"\end{abstract}")
        chunks.append(r"\bigskip")

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("Версия "):
            i += 1
            continue
        if stripped.startswith("# ") and not title:
            title = stripped[2:].strip()
            i += 1
            continue
        if stripped.startswith("**Авторы:**"):
            authors = markdown_field(stripped)
            i += 1
            continue
        if stripped.startswith("**Аффилиация:**"):
            affiliation = markdown_field(stripped)
            i += 1
            continue
        if stripped.startswith("**Конфликт интересов:**"):
            conflict = markdown_field(stripped)
            i += 1
            continue
        if stripped.startswith("**Финансирование:**"):
            funding = markdown_field(stripped)
            i += 1
            continue
        if stripped == "## Аннотация":
            in_abstract = True
            i += 1
            continue
        if stripped.startswith("**Ключевые слова:**"):
            keywords = markdown_field(stripped)
            i += 1
            continue
        if stripped == "## Литература":
            flush_abstract()
            in_refs = True
            chunks.append(r"\section*{Литература}")
            chunks.append(r"\begin{enumerate}[leftmargin=1.8em,itemsep=0.2em]")
            i += 1
            continue
        if in_refs:
            if re.match(r"^\d+\.\s", stripped):
                refs.append(re.sub(r"^\d+\.\s", "", stripped))
            i += 1
            continue
        if stripped.startswith("## Приложение"):
            flush_abstract()
            chunks.append(r"\section*{%s}" % inline(stripped[3:]))
            i += 1
            continue
        if stripped.startswith("## "):
            flush_abstract()
            heading = stripped[3:]
            heading = re.sub(r"^\d+(\.\d+)*\.\s*", "", heading)
            chunks.append(r"\section{%s}" % inline(heading))
            i += 1
            continue
        if stripped.startswith("### "):
            heading = stripped[4:]
            heading = re.sub(r"^\d+(\.\d+)*\.\s*", "", heading)
            chunks.append(r"\subsection{\texorpdfstring{%s}{%s}}" % (inline(heading), heading.replace("$", "")))
            i += 1
            continue
        if stripped.startswith("**Таблица"):
            pending_table_caption = stripped.replace("**", "").strip()
            i += 1
            continue
        if stripped.startswith("**Рисунок"):
            pending_figure_caption = stripped.replace("**", "").strip()
            if chunks and chunks[-1].startswith(r"\begin{figure}"):
                chunks[-1] = chunks[-1].replace(
                    r"\end{figure}",
                    r"\caption{%s}\end{figure}" % inline(pending_figure_caption),
                )
                pending_figure_caption = ""
            i += 1
            continue
        if stripped.startswith("!["):
            match = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
            path = Path(match.group(2)) if match else Path()
            name = path.name
            width = "0.98" if name.startswith("figure_") else "0.92"
            chunks.append(
                "\n".join(
                    [
                        r"\begin{figure}[H]",
                        r"\centering",
                        r"\includegraphics[width=%s\textwidth]{%s}" % (width, name),
                        r"\end{figure}",
                    ]
                )
            )
            i += 1
            continue
        if stripped.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            header, body = parse_table(block)
            chunks.append(table_tex(pending_table_caption or "Таблица", header, body))
            pending_table_caption = ""
            continue
        if stripped.startswith("```"):
            fence = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                fence.append(lines[i])
                i += 1
            i += 1
            chunks.append(r"\begin{verbatim}")
            chunks.append("\n".join(fence))
            chunks.append(r"\end{verbatim}")
            continue
        if stripped.startswith("$$"):
            math = [stripped]
            if stripped == "$$" or not stripped.endswith("$$") or stripped.count("$$") == 1:
                i += 1
                while i < len(lines):
                    math.append(lines[i])
                    if lines[i].strip().endswith("$$"):
                        i += 1
                        break
                    i += 1
            else:
                i += 1
            body = "\n".join(math).strip()
            body = body[2:-2].strip()
            chunks.append(r"\begin{equation*}")
            chunks.append(body)
            chunks.append(r"\end{equation*}")
            continue
        if re.match(r"^\d+\.\s", stripped):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i].strip()):
                items.append(re.sub(r"^\d+\.\s", "", lines[i].strip()))
                i += 1
            chunks.append(r"\begin{enumerate}")
            chunks.extend(r"\item " + inline(item) for item in items)
            chunks.append(r"\end{enumerate}")
            continue
        if stripped.startswith("- "):
            items = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                items.append(lines[i].strip()[2:])
                i += 1
            chunks.append(r"\begin{itemize}[leftmargin=1.6em,itemsep=0.2em]")
            chunks.extend(r"\item " + inline(item) for item in items)
            chunks.append(r"\end{itemize}")
            continue
        if not stripped:
            i += 1
            continue
        paragraph = inline(stripped)
        if in_abstract:
            abstract_parts.append(paragraph + r"\par")
        else:
            chunks.append(paragraph + "\n")
        i += 1

    if in_refs:
        for item in refs:
            chunks.append(r"\item " + inline(item))
        chunks.append(r"\end{enumerate}")

    header = [
        PREAMBLE,
        r"\begin{document}",
        r"\begin{center}",
        r"{\LARGE\bfseries %s\par}" % inline(title),
        r"\vspace{0.8em}",
        r"{\large %s\par}" % inline(authors),
        r"\vspace{0.3em}",
        r"{%s\par}" % inline(affiliation),
        r"\vspace{0.6em}",
        r"{\small %s\par}" % inline("Конфликт интересов: " + conflict),
        r"{\small %s\par}" % inline("Финансирование: " + funding),
        r"\end{center}",
        r"\vspace{0.8em}",
    ]
    return "\n".join(header + chunks + [r"\end{document}", ""])


def main() -> None:
    tex = convert(MD.read_text(encoding="utf-8"))
    TEX.write_text(tex, encoding="utf-8")
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["MPLCONFIGDIR"] = str(FIGURES / ".mpl")
    for _ in range(2):
        subprocess.run(
            [
                shutil.which("xelatex") or "/Library/TeX/texbin/xelatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                TEX.name,
            ],
            cwd=ROOT,
            check=True,
            env=env,
        )
    print(PDF)


if __name__ == "__main__":
    main()
