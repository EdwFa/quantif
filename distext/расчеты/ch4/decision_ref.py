"""Эталонная реализация итогового правила 3.7.9 (для экспериментов раздела 4.8).
Проверка j: направление, порог или диапазон, интервал CI (Accept) и CI^R (Reject)."""
from dataclasses import dataclass
import hashlib, json

@dataclass(frozen=True)
class Check:
    name: str
    direction: str          # 'higher' | 'lower' | 'range'
    lo: float               # порог (для range — нижняя граница диапазона)
    hi: float = None        # верхняя граница диапазона
    ci: tuple = None        # (low, up) уровня 1-alpha
    ci_r: tuple = None      # (low, up) уровня 1-alpha/k_R
    applicable: bool = True
    na_allowed: bool = False

def status(c: Check) -> str:
    if not c.applicable:
        return 'pass' if c.na_allowed else 'fail'          # 3.7.9: отсутствие обязательного выхода
    if c.ci is None or c.ci_r is None or any(v is None for v in (*c.ci, *c.ci_r)):
        return 'inconclusive'                                # невычислимый интервал
    (l, u), (lr, ur) = c.ci, c.ci_r
    if c.direction == 'higher':
        acc, rej = l >= c.lo, ur < c.lo
    elif c.direction == 'lower':
        acc, rej = u <= c.lo, lr > c.lo
    else:
        acc, rej = (l >= c.lo and u <= c.hi), (ur < c.lo or lr > c.hi)
    assert not (acc and rej)
    return 'pass' if acc else 'fail' if rej else 'inconclusive'

def core(statuses) -> str:
    if any(s == 'fail' for s in statuses): return 'не соответствует'
    if all(s == 'pass' for s in statuses): return 'соответствует'
    return 'неопределенно'

def decide(ready: bool, feasible: bool, scenarios: dict):
    """scenarios: {'sigma0': [Check...], 'sigma1': [...], ...}; первый ключ — основной сценарий."""
    names = list(scenarios)
    per = {k: core([status(c) for c in v]) for k, v in scenarios.items()}
    s_sens = 'устойчиво' if all(per[k] == per[names[0]] for k in names[1:]) else 'неустойчиво'
    if not ready or not feasible:
        delta, row = 'неопределенно', 1
    elif s_sens == 'неустойчиво':
        delta, row = 'неопределенно', 2
    else:
        delta, row = per[names[0]], 3
    record = dict(delta=delta, row=row, s_sens=s_sens, per_scenario=per, ready=ready, feasible=feasible,
                  statuses={k: {c.name: status(c) for c in v} for k, v in scenarios.items()})
    record['hash'] = hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    return record
