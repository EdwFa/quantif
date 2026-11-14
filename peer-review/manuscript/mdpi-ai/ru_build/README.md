# Сборка русского перевода (manuscript_ai_ru.docx)

Из папки `peer-review/manuscript`:

```bash
python3 mdpi-ai/ru_build/make_ru.py uncertainty-method-ver5.md mdpi-ai/manuscript_ai_ru.md
cd mdpi-ai
pandoc manuscript_ai_ru.md -f markdown-implicit_figures -t docx --reference-doc ru_build/ref_ru.docx -o raw.docx
python3 ru_build/post.py raw.docx manuscript_ai_ru.docx && rm raw.docx
```

`make_ru.py` берёт русскую ver5 и вносит изменения английской версии для журнала AI (аннотация одним абзацем,
международное введение, раздел 4.3, порядок заключительных разделов MDPI, список литературы).
`post.py` оформляет таблицы и подписи и приводит XML к схеме Office Open XML.
