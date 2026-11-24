# LaTeX-версия диссертации

Файлы в этой папке сгенерированы автоматически из актуальных `.md`-файлов скриптом `сборка/build_tex.py` (10.11.2026). Вручную их не редактировать: правки вносятся в `.md`, затем LaTeX пересобирается.

Сборка:

```
python сборка/build_tex.py . tex
cd tex
xelatex dissertation.tex
xelatex dissertation.tex
```

Нужны pandoc и XeLaTeX (TeX Live или MiKTeX) со шрифтами DejaVu. `dissertation.pdf` — результат сборки черновика (192 страницы), без оформления по ГОСТ Р 7.0.11.

Старые файлы `Chapter_1.tex`, `Introduction.tex`, `Conclusion.tex`, `Заключение.tex`, `Section_*.tex`, `razd_*.tex` в корневой папке относятся к ранней редакции работы (другие названия глав и структура) и устарели.
