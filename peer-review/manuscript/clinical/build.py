#!/usr/bin/env python3
"""Build the clinician-oriented Russian version: number references, convert to docx.

Run from peer-review/manuscript/clinical:  python3 build.py
"""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RU_BUILD = HERE.parent / "mdpi-ai" / "ru_build"
SRC = HERE / "article_clinical_ru.src.md"
MD = HERE / "article_clinical_ru.md"
DOCX = HERE / "article_clinical_ru.docx"

full = (HERE.parent / "mdpi-ai" / "manuscript_ai_ru.md").read_text(encoding="utf-8")
ref_lines = re.findall(r"(?m)^\d+\.\s(.+)$", full.split("## Литература", 1)[1])
MARK = {
    "fdalist": "Artificial Intelligence-Enabled Medical Devices [список]", "abramoff": "Abràmoff", "plesner": "Plesner",
    "vasilev": "Vasilev", "bazhin": "Бажин", "begoli": "Begoli", "kompa": "Kompa", "imdrf": "International Medical Device",
    "gost": "ГОСТ Р 59921.2", "stardai": "STARD-AI", "tripodai": "TRIPOD+AI", "fdadraft": "Docket FDA-2024-D-4488",
    "euaiact": "Regulation (EU) 2024/1689", "guo": "Guo C.", "vancalster2019": "Achilles heel", "vancalster2016": "calibration hierarchy",
    "dvijotham": "Dvijotham", "conformal": "Angelopoulos", "piaggio": "Piaggio", "berger": "Berger R. L.", "morris": "Morris T. P.",
    "wilson": "Wilson E. B.", "efron": "Efron B.", "riley": "Riley R. D.",
}
REFS = {}
for key, mark in MARK.items():
    hits = [l for l in ref_lines if mark in l]
    assert len(hits) == 1, (key, len(hits))
    REFS[key] = hits[0]

s = SRC.read_text(encoding="utf-8")
order = []
for k in re.findall(r"\[\[([a-z0-9]+)\]\]", s):
    assert k in REFS, k
    if k not in order:
        order.append(k)
num = {k: i + 1 for i, k in enumerate(order)}
def group(m):
    keys = re.findall(r"\[\[([a-z0-9]+)\]\]", m.group(0))
    return "[" + ", ".join(str(n) for n in sorted(num[k] for k in keys)) + "]"
s = re.sub(r"\[\[[a-z0-9]+\]\](?:,\s*\[\[[a-z0-9]+\]\])*", group, s)
s = s.rstrip("\n") + "\n\n" + "\n".join(f"{num[k]}. {REFS[k]}" for k in order) + "\n"
MD.write_text(s, encoding="utf-8")

raw = HERE / "_raw.docx"
subprocess.run(["pandoc", MD.name, "-f", "markdown-implicit_figures", "-t", "docx",
                "--reference-doc", str(RU_BUILD / "ref_ru.docx"), "-o", str(raw)], cwd=HERE, check=True)
subprocess.run([sys.executable, str(RU_BUILD / "post.py"), str(raw), str(DOCX)], check=True)
raw.unlink()
words = len(re.findall(r"\S+", s.split("## Литература")[0]))
print("references:", len(order), "| words:", words)
