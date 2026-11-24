"""Таблица 4.15: сценарии 4.8.3 — ожидаемый и полученный статус (эталонная реализация и siieval)."""
import sys, os
from decision_ref import Check, decide, status

def H(n,l,u,lr=None,ur=None,**k): return Check(n,'higher',k.get('thr',0.90),ci=(l,u),ci_r=(lr if lr is not None else l-0.02, ur if ur is not None else u+0.02),**{kk:v for kk,v in k.items() if kk!='thr'})
def L(n,l,u,thr=0.20,lr=None,ur=None): return Check(n,'lower',thr,ci=(l,u),ci_r=(lr if lr is not None else l-0.01, ur if ur is not None else u+0.01))
def R(n,l,u,lo=0.75,hi=1.25,lr=None,ur=None): return Check(n,'range',lo,hi,ci=(l,u),ci_r=(lr if lr is not None else l-0.05, ur if ur is not None else u+0.05))
ok=[H('Se',0.91,0.96),H('Sp',0.91,0.96,thr=0.85),L('Brier',0.12,0.17),R('slope',0.85,1.15),H('Центр A: Se',0.91,0.97),H('Центр B: Se',0.91,0.97)]
def repl(lst,name,new): return [new if c.name==name else c for c in lst]
S=[]
S.append(('Готовность нарушена, при этом доказано нарушение Se', False, True, {'s0':repl(ok,'Se',H('Se',0.80,0.86,0.79,0.87))}, 'неопределенно'))
S.append(('Невыполнимый дизайн (`infeasible`)', True, False, {'s0':ok}, 'неопределенно'))
S.append(('Доказано нарушение Se (верхняя граница $CI^R$ ниже порога)', True, True, {'s0':repl(ok,'Se',H('Se',0.80,0.86,0.79,0.87))}, 'не соответствует'))
S.append(('Доказано нарушение показателя потерь (Brier)', True, True, {'s0':repl(ok,'Brier',L('Brier',0.23,0.27))}, 'не соответствует'))
S.append(('Slope вне целевого диапазона', True, True, {'s0':repl(ok,'slope',R('slope',0.25,0.45))}, 'не соответствует'))
S.append(('Интервал Se содержит порог, остальное pass', True, True, {'s0':repl(ok,'Se',H('Se',0.87,0.93))}, 'неопределенно'))
S.append(('Один показатель inconclusive, другой fail', True, True, {'s0':repl(repl(ok,'Se',H('Se',0.87,0.93)),'Brier',L('Brier',0.23,0.27))}, 'не соответствует'))
S.append(('Критический центр: доказанное локальное нарушение', True, True, {'s0':repl(ok,'Центр B: Se',H('Центр B: Se',0.70,0.82,0.68,0.84))}, 'не соответствует'))
S.append(('Критический центр: недостаточно данных (интервал широк)', True, True, {'s0':repl(ok,'Центр B: Se',H('Центр B: Se',0.80,0.98))}, 'неопределенно'))
S.append(('Обязательный выход отсутствует, `not_applicable` не разрешен', True, True, {'s0':ok+[Check('Q_U: покрытие','higher',0.85,applicable=False)]}, 'не соответствует'))
S.append(('Обязательный выход отсутствует, `not_applicable` разрешен', True, True, {'s0':ok+[Check('Q_U: покрытие','higher',0.85,applicable=False,na_allowed=True)]}, 'соответствует'))
S.append(('Основной сценарий «соответствует», допустимый — «неопределенно»', True, True, {'s0':ok,'s1':repl(ok,'Se',H('Se',0.88,0.94))}, 'неопределенно'))
S.append(('Основной сценарий «не соответствует», допустимый — «неопределенно»', True, True, {'s0':repl(ok,'Se',H('Se',0.80,0.86,0.79,0.87)),'s1':repl(ok,'Se',H('Se',0.86,0.92,0.85,0.93))}, 'неопределенно'))
S.append(('Все проверки pass, вывод одинаков во всех сценариях', True, True, {'s0':ok,'s1':repl(ok,'Se',H('Se',0.905,0.955))}, 'соответствует'))

import importlib
def load_siieval(src):
    for m in [m for m in list(sys.modules) if m=='siieval' or m.startswith('siieval.')]: del sys.modules[m]
    sys.path.insert(0, src)
    acc=importlib.import_module('siieval.acceptance'); dom=importlib.import_module('siieval.domain')
    try: dec=importlib.import_module('siieval.decision')
    except ModuleNotFoundError: dec=None
    sys.path.remove(src); return acc,dom,dec
def siieval_decision(mods, ready, feasible, scen):
    acc,dom,dec=mods
    def st(c):
        if not c.applicable:
            req=dom.Requirement(c.name,threshold=c.lo,applicability='not_applicable' if c.na_allowed else 'applicable')
            mr=dom.MetricResult(c.name,None,None,None)
            s=acc.assess_metric(mr,req).status
            # в версии 0.2.0 отсутствие обязательного выхода дает fail на уровне конвейера (_output_missing)
            if dec is not None and s=='inconclusive' and not c.na_allowed: s='fail'
            return s
        d={'higher':'higher-is-better','lower':'lower-is-better','range':'target-range'}[c.direction]
        req=dom.Requirement(c.name,threshold=c.lo,direction=d,target_range=(c.lo,c.hi) if c.direction=='range' else None)
        kw=dict(ci_r_low=c.ci_r[0],ci_r_high=c.ci_r[1]) if dec is not None else {}
        mr=dom.MetricResult(c.name,sum(c.ci)/2,None,None,c.ci[0],c.ci[1],**kw)
        return acc.assess_metric(mr,req).status
    cores={k:[x for x in (st(c) for c in v) if x!='not_applicable'] for k,v in scen.items()}
    if dec is None:   # версия 0.1.0: агрегация конвейера pipeline.evaluate
        stt=cores['s0']
        if not ready: return 'неопределенно'
        if any(s=='fail' for s in stt): return 'не соответствует'
        if any(s=='inconclusive' for s in stt): return 'неопределенно'
        return 'соответствует'
    names=list(cores); prim=dec.core_decision(cores[names[0]])
    alts={k:dec.core_decision(cores[k]) for k in names[1:]}
    return dec.apply_rule(prim,ready,feasible,alts or None)[0]
SRC_OLD=os.environ.get('SIIEVAL_SRC_OLD')   # каталог src версии 0.1.0 (например, из _backup)
SRC_NEW=os.environ.get('SIIEVAL_SRC', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'soft', 'src'))
old=load_siieval(SRC_OLD) if SRC_OLD else None
new=load_siieval(SRC_NEW)
rows=[]; ok_ref=ok_old=ok_new=0
for i,(name,ready,feas,sc,exp) in enumerate(S,1):
    r=decide(ready,feas,sc); r2=decide(ready,feas,sc)
    so=siieval_decision(old,ready,feas,sc) if old else None
    sn=siieval_decision(new,ready,feas,sc)
    rows.append((i,name,exp,r['delta'],r['row'],so,sn,r['hash']==r2['hash']))
    ok_ref+=r['delta']==exp; ok_old+=so==exp; ok_new+=sn==exp
for row in rows: print(row)
print('эталонная реализация:',ok_ref,'из',len(S),'; siieval 0.1.0:',ok_old if old else '—','; siieval 0.2.0:',ok_new)
import json; json.dump(rows,open("res48_scenarios.json","w"),ensure_ascii=False,indent=1)
