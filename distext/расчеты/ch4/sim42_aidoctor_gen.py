"""Раздел 4.2.5–4.2.7: модельный пример испытания пяти СИИ с генерируемыми данными.

Данные синтетические: реальные счетчики TP/FN/TN/FP проекта AI'Doctor в распоряжении нет,
поэтому матрицы ошибок генерируются по заданным истинным Se и Sp с зависимыми ошибками систем
(общая «сложность» случая). Решение о соответствии принимает программный комплекс siieval 0.2.0
(функции evaluate и decide_with_sensitivity), парное сравнение — интервал Ньюкомба (раздел 3.3.4).

Запуск: SIIEVAL_SRC=<путь к soft/src> python sim42_aidoctor_gen.py  (seed фиксирован)
"""
import json, math, os, random, sys
from statistics import NormalDist

sys.path.insert(0, os.environ.get("SIIEVAL_SRC", os.path.join(os.path.dirname(__file__), "..", "..", "..", "soft", "src")))
from siieval.domain import Requirement, RequirementPassport, TestCase, GTRecord, EvaluationRun  # noqa: E402
from siieval.pipeline import evaluate  # noqa: E402
from siieval.decision import decide_with_sensitivity  # noqa: E402
from siieval.intervals import wilson_interval, clopper_pearson_interval, bca_binomial_interval  # noqa: E402

SEED = 20261110
N_POS, N_NEG = 520, 720           # верифицированные случаи основного анализа, N = 1240
N_UNCERTAIN = 22                  # эталон «неопределенно» (u = 22/1262 = 1,7%)
RHO = 0.6                         # доля общей «сложности» случая в ошибках систем
HARD_SHARE = 0.20                 # страта сложных случаев, заданная до прогнозов
SE_REQ, SP_REQ, ALPHA = 0.85, 0.80, 0.05
DELTA = 0.03                      # граница клинической неразличимости
TRUE = {                          # истинные Se, Sp систем (задаются генератором)
    "System-A": (0.91, 0.87),
    "System-B": (0.86, 0.85),
    "System-C": (0.93, 0.89),
    "System-D": (0.78, 0.91),
    "System-E": (0.88, 0.79),
}
nd = NormalDist()
rng = random.Random(SEED)


def gen_block(n, label, prefix):
    """Случаи одного класса: общая сложность z и правильность ответа каждой системы."""
    cases = []
    for i in range(n):
        z = rng.gauss(0, 1)                      # меньше z — сложнее случай
        cases.append({"id": f"{prefix}{i:04d}", "label": label, "z": z})
    zs = sorted(c["z"] for c in cases)
    cut = zs[int(HARD_SHARE * n)]
    for c in cases:
        c["stratum"] = "hard" if c["z"] < cut else "routine"
        c["pred"] = {}
        for s, (se, sp) in TRUE.items():
            p = se if label == "positive" else sp
            mu = nd.inv_cdf(p)
            correct = mu + RHO * c["z"] + math.sqrt(1 - RHO ** 2) * rng.gauss(0, 1) > 0
            other = "negative" if label == "positive" else "positive"
            c["pred"][s] = label if correct else other
    return cases


pos = gen_block(N_POS, "positive", "P")
neg = gen_block(N_NEG, "negative", "N")
unc = []
for i in range(N_UNCERTAIN):                     # неопределенный эталон: истинный класс неизвестен испытателю
    lab = "positive" if rng.random() < 0.5 else "negative"
    c = gen_block(1, lab, f"U{i:02d}_")[0]
    c["id"] = f"U{i:04d}"
    c["true_hidden"] = lab
    unc.append(c)

cases_all = pos + neg + unc
test_cases = [TestCase(case_id=c["id"], patient_id=c["id"], true_label=None, stratum=c["stratum"]) for c in cases_all]
test_main = test_cases[:N_POS + N_NEG]


def gt(scenario):
    """σ0 — неопределенные исключаются; σ1/σ2 — считаются положительными/отрицательными."""
    out = [GTRecord(case_id=c["id"], label=c["label"]) for c in pos + neg]
    for c in unc:
        if scenario == "sigma0":
            out.append(GTRecord(case_id=c["id"], label=None, status="uncertain"))
        else:
            out.append(GTRecord(case_id=c["id"], label="positive" if scenario == "sigma1" else "negative"))
    return out


passport = RequirementPassport(
    role="диагностика",
    protocol_id="AIDOCTOR-CT-MODEL-2026",
    reference_standard="consensus",
    requirements=(
        Requirement("Sensitivity", threshold=SE_REQ, confidence=1 - ALPHA, expected_value=0.92),
        Requirement("Specificity", threshold=SP_REQ, confidence=1 - ALPHA, expected_value=0.88),
    ),
)
K_R = passport.violation_conditions


def counts(system, rows):
    tp = sum(1 for c in rows if c["label"] == "positive" and c["pred"][system] == "positive")
    fn = sum(1 for c in rows if c["label"] == "positive" and c["pred"][system] == "negative")
    tn = sum(1 for c in rows if c["label"] == "negative" and c["pred"][system] == "negative")
    fp = sum(1 for c in rows if c["label"] == "negative" and c["pred"][system] == "positive")
    return tp, fn, tn, fp


result = {"seed": SEED, "n_pos": N_POS, "n_neg": N_NEG, "n_uncertain": N_UNCERTAIN, "k_R": K_R, "systems": {}}
for s in TRUE:
    run = EvaluationRun(model_id=s, model_version="1.0", predictions={c["id"]: c["pred"][s] for c in cases_all})
    # σ0: случаи с неопределенным эталоном не входят в основной анализ (2.3.8, 2.3.12); допустимость их доли
    # (u ≤ u_max) проверяется ниже — в siieval 0.2.0 условие u ≤ u_max не реализовано: любой случай со
    # статусом uncertain, переданный в evaluate, делает выборку неготовой (строка 1 правила 3.7.9).
    recs = {"sigma0": evaluate(test_main, gt("sigma0")[:N_POS + N_NEG], run, passport)}
    recs.update({sc: evaluate(test_cases, gt(sc), run, passport) for sc in ("sigma1", "sigma2")})
    final = decide_with_sensitivity(recs["sigma0"], {"sigma1": recs["sigma1"], "sigma2": recs["sigma2"]})
    tp, fn, tn, fp = counts(s, pos + neg)
    m = {r.name: r for r in recs["sigma0"].quality_report.metrics}
    se, sp = m["Sensitivity"], m["Specificity"]
    hard_pos = [c for c in pos if c["stratum"] == "hard"]
    htp = sum(1 for c in hard_pos if c["pred"][s] == "positive")
    result["systems"][s] = {
        "true_Se": TRUE[s][0], "true_Sp": TRUE[s][1],
        "TP": tp, "FN": fn, "TN": tn, "FP": fp,
        "Se": se.value, "Se_CI": [se.ci_low, se.ci_high], "Se_CIR": [se.ci_r_low, se.ci_r_high], "Se_status": se.status,
        "Sp": sp.value, "Sp_CI": [sp.ci_low, sp.ci_high], "Sp_CIR": [sp.ci_r_low, sp.ci_r_high], "Sp_status": sp.status,
        "core": {k: v.status for k, v in recs.items()},
        "final": final.status, "rule_row": final.rule_row, "sensitivity": final.sensitivity_status,
        "hard_n_pos": len(hard_pos), "hard_TP": htp,
        "hard_Se": htp / len(hard_pos), "hard_Se_BCa": list(bca_binomial_interval(htp, len(hard_pos), 0.95, 10000)),
    }

# --- проверка расчета вручную (Уилсон, Клоппер — Пирсон уровня 1 − α/k_R) ---
for s, r in result["systems"].items():
    lo, hi = wilson_interval(r["TP"], N_POS, 1 - ALPHA)
    assert abs(lo - r["Se_CI"][0]) < 1e-9 and abs(hi - r["Se_CI"][1]) < 1e-9, s
    lo, hi = clopper_pearson_interval(r["TP"], N_POS, 1 - ALPHA / K_R)
    assert abs(hi - r["Se_CIR"][1]) < 1e-9, s

# --- парное сравнение (Ньюкомб, 3.3.4–3.3.5): все пары систем, Se и Sp ---
z = nd.inv_cdf(1 - ALPHA / 2)


def wilson(x, n):
    p = x / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def newcombe(a, b, c, d):
    n = a + b + c + d; p1 = (a + b) / n; p2 = (a + c) / n; th = p1 - p2
    l1, u1 = wilson(a + b, n); l2, u2 = wilson(a + c, n)
    A = a * d - b * c; A = max(A - n / 2, 0) if A > 0 else A
    den = math.sqrt((a + b) * (c + d) * (a + c) * (b + d)); phi = A / den if den > 0 else 0
    L = th - math.sqrt(max((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2, 0))
    U = th + math.sqrt(max((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2, 0))
    return th, L, U


def pair_decision(L, U, d=DELTA):
    if L > d: return "A≻B"
    if U < -d: return "B≻A"
    if -d < L and U < d: return "A≈B"
    if L > -d: return "A⪰B"
    if U < d: return "B⪰A"
    return "неопределенно"


pairs = {}
names = list(TRUE)
for i, sa in enumerate(names):
    for sb in names[i + 1:]:
        for metric, rows in (("Se", pos), ("Sp", neg)):
            ok = lambda c, s: c["pred"][s] == c["label"]
            a = sum(1 for c in rows if ok(c, sa) and ok(c, sb))
            b = sum(1 for c in rows if ok(c, sa) and not ok(c, sb))
            cc = sum(1 for c in rows if not ok(c, sa) and ok(c, sb))
            d = sum(1 for c in rows if not ok(c, sa) and not ok(c, sb))
            th, L, U = newcombe(a, b, cc, d)
            pairs[f"{sa}|{sb}|{metric}"] = {"a": a, "b": b, "c": cc, "d": d, "D": th, "CI": [L, U],
                                            "decision": pair_decision(L, U)}
result["pairs"] = pairs

# --- контроль эталона (2.3.8): двойная разметка 120 случаев, точность экспертов 0,95 ---
dbl = rng.sample(pos + neg, 120)
q = 0.95
r1 = [c["label"] if rng.random() < q else ("negative" if c["label"] == "positive" else "positive") for c in dbl]
r2 = [c["label"] if rng.random() < q else ("negative" if c["label"] == "positive" else "positive") for c in dbl]
n = len(dbl)
po = sum(x == y for x, y in zip(r1, r2)) / n
p1 = sum(x == "positive" for x in r1) / n; p2 = sum(x == "positive" for x in r2) / n
pe = p1 * p2 + (1 - p1) * (1 - p2)
kappa = (po - pe) / (1 - pe)
# асимптотическая SE (Fleiss–Cohen–Everitt) для 2x2
cells = {}
for x, y in zip(r1, r2):
    cells[(x, y)] = cells.get((x, y), 0) + 1
P = {k: v / n for k, v in cells.items()}
lab = ["positive", "negative"]
pr = {i: sum(P.get((i, j), 0) for j in lab) for i in lab}
pc = {j: sum(P.get((i, j), 0) for i in lab) for j in lab}
t1 = sum(P.get((i, i), 0) * (1 - (pr[i] + pc[i]) * (1 - kappa)) ** 2 for i in lab)
t2 = (1 - kappa) ** 2 * sum(P.get((i, j), 0) * (pc[i] + pr[j]) ** 2 for i in lab for j in lab if i != j)
t3 = (kappa - pe * (1 - kappa)) ** 2
se_k = math.sqrt(max(t1 + t2 - t3, 0)) / ((1 - pe) * math.sqrt(n))
k_low = kappa - nd.inv_cdf(0.95) * se_k
result["gt"] = {"n_double": n, "po": po, "kappa": kappa, "kappa_low": k_low, "kappa_min": 0.60,
                "I_agreement": int(k_low >= 0.60), "u": N_UNCERTAIN / (N_POS + N_NEG + N_UNCERTAIN), "u_max": 0.05}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "res42_aidoctor_gen.json")
json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for s, r in result["systems"].items():
    print(f"{s}: TP {r['TP']} FN {r['FN']} TN {r['TN']} FP {r['FP']} | Se {r['Se']:.3f} [{r['Se_CI'][0]:.3f};{r['Se_CI'][1]:.3f}] "
          f"CIR_hi {r['Se_CIR'][1]:.3f} {r['Se_status']} | Sp {r['Sp']:.3f} [{r['Sp_CI'][0]:.3f};{r['Sp_CI'][1]:.3f}] "
          f"CIR_hi {r['Sp_CIR'][1]:.3f} {r['Sp_status']} | core {r['core']} -> {r['final']} (row {r['rule_row']}, {r['sensitivity']})"
          f" | hard Se {r['hard_TP']}/{r['hard_n_pos']}={r['hard_Se']:.3f} BCa {r['hard_Se_BCa'][0]:.3f};{r['hard_Se_BCa'][1]:.3f}")
print("GT:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in result["gt"].items()})
for k, v in pairs.items():
    print(k, v["a"], v["b"], v["c"], v["d"], f"D={v['D']:+.3f} [{v['CI'][0]:+.3f};{v['CI'][1]:+.3f}]", v["decision"])
