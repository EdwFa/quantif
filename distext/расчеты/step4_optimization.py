"""Расчеты к подразделам 3.1.6 и 3.5.6 (мощность правила приемки и оптимизация плана).
Запуск: python step4_optimization.py   (нужны numpy и scipy)."""
import numpy as np
from scipy.stats import binom, norm

Z95 = norm.ppf(0.975)          # двусторонний 95% интервал
Z975 = norm.ppf(1 - 0.025 / 2)  # двусторонний 97,5% (односторонний 98,75%)


def wilson_low(r, n, z=Z95):
    r = np.asarray(r, float)
    p = r / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - s) / d


def power_curve(p_req, p_exp, n_max=3000):
    """pi(n) = P(нижняя граница Уилсона >= p_req | p = p_exp) для n = 0..n_max."""
    pw = np.zeros(n_max + 1)
    for n in range(10, n_max + 1):
        ok = np.nonzero(wilson_low(np.arange(n + 1), n) >= p_req)[0]
        if len(ok):
            pw[n] = binom.sf(ok[0] - 1, n, p_exp)
    return pw


def robust(pw, window=30):
    """Минимум мощности на окне [n, n+window): защита от немонотонности."""
    return np.array([pw[n:n + window].min() if n + window <= len(pw) else 0.0
                     for n in range(len(pw))])


def first_n(rob, target):
    idx = np.nonzero(rob[10:] >= target)[0]
    return int(idx[0] + 10) if len(idx) else None


# ---------- Пример 1 (3.5.6.2): распределение мощности между Se и Sp ----------
def example1(se=(0.95, 0.90), sp=(0.92, 0.85), joint=0.80, cost_ratios=(1, 5, 20)):
    r1 = robust(power_curve(se[1], se[0]))
    r2 = robust(power_curve(sp[1], sp[0]))
    e = joint ** 0.5
    n1e, n2e = first_n(r1, e), first_n(r2, e)
    print("Пример 1: равное распределение n_pos/n_neg =", n1e, n2e)
    for cp in cost_ratios:
        best = None
        for n1 in range(10, len(r1) - 30):
            if r1[n1] < joint:
                continue
            n2 = first_n(r2, joint / r1[n1])
            if n2 is None:
                continue
            c = cp * n1 + n2
            if best is None or c < best[0]:
                best = (c, n1, n2, r1[n1], r2[n2])
        ce = cp * n1e + n2e
        print(f"  c_pos/c_neg={cp}: равное {ce}; оптимум n_pos={best[1]}, n_neg={best[2]}, "
              f"мощности {best[3]:.3f}/{best[4]:.3f}, стоимость {best[0]}, экономия {100*(1-best[0]/ce):.1f}%")


# ---------- Пример 2 (3.5.6.3): потоковая и обогащенная выборка, скрининг ----------
PREV, SE_E, SE_R, SP_E, NPV_R = 0.05, 0.95, 0.90, 0.85, 0.993
C_POS, C_NEG = 5, 1


def npv(se, sp, prev=PREV):
    return (1 - prev) * sp / ((1 - prev) * sp + prev * (1 - se))


def power_enriched(n1, n2):
    r1, r2 = np.arange(n1 + 1), np.arange(n2 + 1)
    p1, p2 = binom.pmf(r1, n1, SE_E), binom.pmf(r2, n2, SP_E)
    acc_se = wilson_low(r1, n1, Z95) >= SE_R
    l1, l2 = wilson_low(r1, n1, Z975), wilson_low(r2, n2, Z975)
    ok = acc_se[:, None] & (npv(l1[:, None], l2[None, :]) >= NPV_R)
    return float((p1[:, None] * p2[None, :] * ok).sum())


def power_stream(n, reps=40000, seed=7):
    rng = np.random.default_rng(seed)
    npos = rng.binomial(n, PREV, reps)
    tp = rng.binomial(npos, SE_E)
    fn = npos - tp
    tn = rng.binomial(n - npos, SP_E)
    acc_se = wilson_low(tp, np.maximum(npos, 1)) >= SE_R
    acc_npv = wilson_low(tn, np.maximum(tn + fn, 1)) >= NPV_R
    return float((acc_se & acc_npv).mean())


def example2():
    print(f"Пример 2: NPV_exp = {npv(SE_E, SP_E):.4f}")
    best = None
    for n2 in range(20, 1201, 10):
        for n1 in range(230, 600, 2):
            if min(power_enriched(m, n2) for m in range(n1, n1 + 30, 3)) >= 0.8:
                c = C_POS * n1 + C_NEG * n2
                if best is None or c < best[0]:
                    best = (c, n1, n2)
                break
    print(f"  обогащенный: n_pos={best[1]}, n_neg={best[2]}, стоимость {best[0]}")
    for n in range(4400, 5201, 100):
        cost = n * (PREV * C_POS + (1 - PREV) * C_NEG)
        print(f"  потоковый n={n}: совместная мощность {power_stream(n):.3f}, стоимость {cost:.0f}")
    print(f"  истинная NPV при распространенности 12%: {npv(SE_E, SP_E, 0.12):.4f}")


if __name__ == "__main__":
    example1()
    example2()
