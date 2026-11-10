"""4.7: межцентровые сценарии. Три подтверждающих центра по n_c положительных случаев; требование Se ≥ 0,90
глобально и в каждом центре (k_R = 4: глобальная + 3 центра); Sp не моделируется.
Сравниваются: только глобальная проверка (интервал Уилсона по объединенным данным) и правило 3.7.9
с локальной приемкой (Accept — Уилсон 95%, Reject — Клоппер — Пирсон 1-0,05/k_R)."""
import numpy as np
from ci_lib import wilson, cp
rng=np.random.default_rng(47); R=40000; KR=4
def chk(k,m,thr=0.90):
    lo,_=wilson(k,m,0.05); _,ur=cp(k,m,0.05/KR); return np.where(lo>=thr,1,np.where(ur<thr,-1,0))
def run(se,nc):
    x=np.stack([rng.binomial(nc,s,R) for s in se],1)
    g=chk(x.sum(1),3*nc)
    st=np.stack([g]+[chk(x[:,c],nc) for c in range(3)],1)
    d=np.where((st==-1).any(1),-1,np.where((st==1).all(1),1,0))
    f=lambda a:' / '.join(f'{np.mean(a==v)*100:.1f}' for v in (1,-1,0))
    return f(g), f(d)
print('сценарий | n_c | только глобальная: С/НС/НО | правило 3.7.9: С/НС/НО')
for lab,se in (('однородные, Se 0,95',[0.95]*3),('центр C на пороге (0,90)',[0.975,0.975,0.90]),('центр C: 0,85',[0.975,0.975,0.85]),('центр C: 0,80',[0.99,0.99,0.80]),('центр C: 0,75',[0.99,0.99,0.75])):
    for nc in (85,255):
        g,d=run(se,nc); print(f'{lab} | {nc} | {g} | {d}')
