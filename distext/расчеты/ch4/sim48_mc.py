"""Сквозное моделирование ошибок правила 3.7.9 (раздел 4.8.6) и межцентровые сценарии (4.7).
Проверки: Se (n_pos=254, порог 0,90), Sp (n_neg=324, порог 0,85) и Se в трех подтверждающих центрах
(по 85 положительных случаев каждый, те же случаи, что и общая Se) — k_R = 5 односторонних условий.
Accept — Уилсон 95%; Reject — Клоппер — Пирсон уровня 1-0,05/k_R (или Уилсон для сравнения).
Допустимый альтернативный сценарий σ1: 3% положительных случаев с неопределенным эталоном
исключены в σ0 и засчитаны как ошибки системы в σ1."""
import numpy as np
from ci_lib import wilson, cp
rng=np.random.default_rng(48)
NPOS=255; NNEG=324; C=3; KR=5; R=40000
def run(se_c, sp, reject='cp', unc=0.0, sens=False, kr=KR):
    se_c=np.asarray(se_c); npc=NPOS//C
    x=np.stack([rng.binomial(npc,s,R) for s in se_c],1)             # TP по центрам
    xs=rng.binomial(NNEG,sp,R)
    nu=rng.binomial(npc,unc,(R,C)) if unc>0 else np.zeros((R,C),int)  # неопределенные эталоны (система права с вер. se)
    xu=rng.binomial(nu,np.broadcast_to(se_c,(R,C)))
    def statuses(tp,n,xsp):
        st=[]
        rj=cp if reject=='cp' else wilson
        def chk(k,m,thr):
            lo,_=wilson(k,m,0.05); _,ur=rj(k,m,0.05/kr)
            return np.where(lo>=thr,1,np.where(ur<thr,-1,0))
        st.append(chk(tp.sum(1),n.sum(1),0.90))
        st.append(chk(xsp,NNEG,0.85))
        for c in range(C): st.append(chk(tp[:,c],n[:,c],0.90))
        st=np.stack(st,1)
        return np.where((st==-1).any(1),-1,np.where((st==1).all(1),1,0))
    n0=np.full((R,C),npc)
    d0=statuses(x,n0,xs)
    if sens:
        d1=statuses(x+xu*0,n0+nu,xs)       # σ1: неопределенные засчитаны как ошибки (TP не растет)
        d0=np.where(d0==d1,d0,0)
    return {'С':np.mean(d0==1),'НС':np.mean(d0==-1),'НО':np.mean(d0==0)}
def fmt(d): return ' / '.join(f"{d[k]*100:.1f}" for k in ('С','НС','НО'))
print('Ошибки решения (утверждение 3.1: каждая ≤ 2,5%)')
cases=[('все требования на пороге',[0.90]*3,0.85),
       ('Se на пороге, Sp высокая',[0.90]*3,0.95),
       ('Se чуть ниже порога (0,895), Sp высокая',[0.895]*3,0.95),
       ('Sp чуть ниже порога (0,845), Se высокая',[0.97]*3,0.845),
       ('ожидаемые значения (Se 0,95, Sp 0,92)',[0.95]*3,0.92)]
for lab,se,sp in cases:
    print(f'  {lab}: Reject КП {fmt(run(se,sp))} | Reject Уилсон {fmt(run(se,sp,"wilson"))} | без поправки (КП 95%) {fmt(run(se,sp,kr=1))}')
print('С проверкой устойчивости (3% неопределенных эталонов, σ1 — как ошибки)')
for lab,se,sp in cases:
    print(f'  {lab}: без S_sens {fmt(run(se,sp,unc=0.03))} | с S_sens {fmt(run(se,sp,unc=0.03,sens=True))}')
print('Межцентровые сценарии (общая Se 0,95 при однородности)')
for lab,se in (('однородные центры',[0.95,0.95,0.95]),('центр C: Se 0,85',[0.975,0.975,0.85]),('центр C: Se 0,75',[0.99,0.99,0.75]),('центр C: Se 0,90 (на пороге)',[0.975,0.975,0.90])):
    r=run(se,0.92); 
    # только глобальная проверка
    rr={}
    print(f'  {lab}: правило 3.7.9 {fmt(r)}')
