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
    ("Приложение А. Псевдокод алгоритмов глав 2 и 3", ["Приложение_А"], True),
    ("Приложение Б. Расширение метода формирования выборки на мультиклассовую классификацию", ["Приложение_Б"], True),
    ("Приложение В. Программная реализация расчета объема выборки по мощности правила приемки", ["Приложение_В"], True),
]

def ascii_name(stem):
    tr = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                  ["a","b","v","g","d","e","e","zh","z","i","y","k","l","m","n","o","p","r","s","t","u","f","h","c","ch","sh","sch","","y","","e","yu","ya"]))
    s = "".join(tr.get(c.lower(), c) for c in stem)
    return re.sub(r"[^A-Za-z0-9_]+", "_", s)

# Схемы mermaid: подбирается ширина переноса подписей узлов, дающая самый крупный шрифт
# на странице (поле набора 16,5 x 25,7 см), и итоговый размер шрифта ограничивается ~10 pt.
TEXT_W, TEXT_H = 468.0, 0.90 * 728.0   # pt
FONT_PX = 22                            # размер шрифта схемы, px (1 px = 0,75 pt)
MAX_FONT_PT = 10.0

def _mermaid_cfg(wrap):
    import json
    return json.dumps({"theme": "neutral",
                       "themeVariables": {"fontFamily": "DejaVu Sans", "fontSize": f"{FONT_PX}px"},
                       "flowchart": {"htmlLabels": True, "useMaxWidth": False, "nodeSpacing": 20,
                                     "rankSpacing": 22, "padding": 6, "wrappingWidth": wrap}})

def _pdf_size(path):
    info = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True).stdout
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info)
    return float(m.group(1)), float(m.group(2))

def render_mermaid(code):
    """Рисует схему в PDF (нужны mmdc из @mermaid-js/mermaid-cli и pdfinfo); кэш по хешу текста.
    Возвращает имя файла и ширину рисунка на странице, pt."""
    import hashlib, tempfile, shutil
    h = hashlib.sha1(code.encode("utf-8")).hexdigest()[:10]
    name = f"fig_{h}.pdf"
    best = None
    if not (out / name).exists():
        with tempfile.TemporaryDirectory() as d:
            variants = [code]
            if re.match(r"\s*flowchart TD", code):   # пробуется и горизонтальная ориентация
                variants.append(re.sub(r"flowchart TD", "flowchart LR", code, count=1))
            for k, (wrap, var) in enumerate((w_, v_) for v_ in variants for w_ in (180, 260, 360, 520)):
                mmd = pathlib.Path(d) / f"f{k}.mmd"
                mmd.write_text(var, encoding="utf-8")
                cfg = pathlib.Path(d) / "c.json"
                cfg.write_text(_mermaid_cfg(wrap), encoding="utf-8")
                pdf = pathlib.Path(d) / f"f{k}.pdf"
                subprocess.run(["mmdc", "-i", str(mmd), "-o", str(pdf), "-f", "-c", str(cfg), "-b", "white"],
                               check=True, capture_output=True)
                w, hh = _pdf_size(pdf)
                s = min(TEXT_W / w, TEXT_H / hh)
                if best is None or s > best[0]:
                    best = (s, pdf)
            shutil.copy(best[1], out / name)
    w, hh = _pdf_size(out / name)
    s = min(TEXT_W / w, TEXT_H / hh, MAX_FONT_PT / (FONT_PX * 0.75))
    return name, w * s

def figures_and_captions(md):
    # схема mermaid + следующая за ней подпись «Рисунок N.M — …» -> рисунок по центру с подписью под ним
    def fig(m):
        name, width = render_mermaid(m.group(1))
        cap = m.group(2)
        return ("```{=latex}\n\\begin{center}\n"
                f"\\includegraphics[width={width:.1f}pt]{{{name}}}\\\\[6pt]\n"
                f"{cap}\n\\end{{center}}\n```")
    md = re.sub(r"(?ms)^```mermaid\n(.*?)^```\s*\n(?:\s*\n)*(Рисунок \d+\.\d+ — [^\n]*)", fig, md)
    # подпись таблицы по ГОСТ: слева над таблицей, без абзацного отступа
    md = re.sub(r"(?m)^((?:Таблица|Листинг) [\dА-Я]+\.\d+ — [^\n]*)$", r"\\needspace{14\\baselineskip}\\noindent \1\\nopagebreak", md)
    return md

def convert(stem, unnumbered):
    md = (src / f"{stem}.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    md = figures_and_captions(md)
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
\usepackage{needspace}
\setlength{\emergencystretch}{2em}
\sloppy
\makeatletter\def\verbatim@font{\small\ttfamily}\makeatother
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
