"""Генерация LaTeX-версии диссертации из актуальных .md-файлов.
Запуск из папки с .md:  python build_tex.py [папка_md] [папка_tex]
Требуется pandoc (https://pandoc.org). Компиляция: xelatex dissertation.tex (дважды)."""
import subprocess, sys, pathlib, re
src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "tex")
out.mkdir(exist_ok=True)
CHAPTERS = [
    ("Введение", ["Введение"], True),
    ("Глава 1. Анализ методов оценки диагностической точности медицинских систем искусственного интеллекта и постановка задачи",
     ["Раздел_1_1", "Раздел_1_2", "Раздел_1_3", "Раздел_1_4", "Раздел_1_5"], False),
    ("Глава 2. Модели и алгоритмы формирования верифицированных данных для оценки точности",
     ["Раздел_2_1_v1", "Раздел_2_2", "Раздел_2_3_v1", "Раздел_2_4_v1", "Раздел_2_5_v1"], False),
    ("Глава 3. Методы оценки, сравнения и оптимизации испытаний диагностических СИИ",
     ["Раздел_3_1", "Раздел_3_2_v1", "Раздел_3_3_v1", "Раздел_3_4_v1", "Раздел_3_5_v1", "Раздел_3_6_v1", "Раздел_3_7_v1"], False),
    ("Глава 4. Программная реализация и экспериментальная проверка разработанных методов",
     ["Раздел_4_1", "Раздел_4_2", "Раздел_4_3", "Раздел_4_4", "Раздел_4_5", "Раздел_4_6", "Раздел_4_7", "Раздел_4_8"], False),
    ("Заключение", ["Заключение"], True),
    ("Список сокращений и условных обозначений", ["Список сокращений и условных обозначений"], True),
    ("Список литературы", ["Список литературы"], True),
]

def ascii_name(stem):
    tr = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                  ["a","b","v","g","d","e","e","zh","z","i","y","k","l","m","n","o","p","r","s","t","u","f","h","c","ch","sh","sch","","y","","e","yu","ya"]))
    s = "".join(tr.get(c.lower(), c) for c in stem)
    return re.sub(r"[^A-Za-z0-9_]+", "_", s)

def convert(stem, unnumbered):
    md = (src / f"{stem}.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    # первый заголовок файла станет \chapter в главном файле — убираем его для разделов-«глав»
    if unnumbered:
        md = re.sub(r"\A#\s[^\n]*\n", "", md)
    tex = subprocess.run(
        ["pandoc", "-f", "markdown+tex_math_dollars+pipe_tables", "-t", "latex",
         "--top-level-division=section", "--wrap=preserve", "--no-highlight"],
        input=md, capture_output=True, text=True, check=True).stdout
    if unnumbered:
        tex = re.sub(r"\\(sub)*section\{", lambda m: "\\" + (m.group(1) or "") + "section*{", tex)
    name = ascii_name(stem) + ".tex"
    (out / name).write_text(tex, encoding="utf-8")
    return name

body = []
for title, stems, unnum in CHAPTERS:
    body.append(("\\chapter*{%s}\\addcontentsline{toc}{chapter}{%s}" % (title, title)) if unnum
                else "\\chapter*{%s}\\addcontentsline{toc}{chapter}{%s}" % (title, title))
    for st in stems:
        body.append("\\input{%s}" % convert(st, unnum))

main = r"""\documentclass[12pt,a4paper]{report}
\usepackage{fontspec}
\setmainfont{DejaVu Serif}\setsansfont{DejaVu Sans}\setmonofont{DejaVu Sans Mono}
\usepackage{babel}\babelprovide[import,main]{russian}
\usepackage{amsmath,amssymb}
\usepackage{longtable,booktabs,array,calc}
\usepackage{graphicx}
\usepackage[margin=2cm,left=3cm,right=1.5cm]{geometry}
\usepackage[hidelinks]{hyperref}
\usepackage{fancyvrb}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\def\LTcaptype{none}
\newcommand{\real}[1]{#1}
\setcounter{secnumdepth}{0}
\setcounter{tocdepth}{2}
\begin{document}
\tableofcontents
""" + "\n".join(body) + "\n\\end{document}\n"
(out / "dissertation.tex").write_text(main, encoding="utf-8")
print("ok:", len(list(out.glob('*.tex'))), "files")
