"""4.2: модельная проверка метода формирования выборки (положение 1).
Роль «диагностика»: Se_req 0,90 (ожид. 0,95), Sp_req 0,85 (ожид. 0,92), совместная мощность 0,80.
Выбывание при формировании эталона: неопределенный эталон u=5%, неверифицированные v=4%."""
import numpy as np
from scipy.stats import norm, binom
from ci_lib import wilson
rng=np.random.default_rng(42); R=100_000
def wl(p,n,z=norm.ppf(0.975)):
    den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den; return c-h
naive_pos=next(n for n in range(5,5000) if wl(0.95,n)>=0.90)
naive_neg=next(n for n in range(5,5000) if wl(0.92,n)>=0.85)
U,V=0.05,0.04
plans={'«граница в ожидаемой точке», без запаса':(naive_pos,naive_neg,False),
       'по совместной мощности (равное распределение), без запаса':(315,231,False),
       'по совместной мощности, запас на выбывание (метод 2.2–2.3)':(315,231,True)}
def accept(x,n,thr): lo,_=wilson(x,n,0.05); return lo>=thr
print('плановые объемы «граница»:',naive_pos,naive_neg)
for lab,(npos,nneg,infl) in plans.items():
    cp_=int(np.ceil(npos/(1-U-V))) if infl else npos; cn=int(np.ceil(nneg/(1-U-V))) if infl else nneg
    # фактическое число подтвержденных случаев после выбывания
    ap=rng.binomial(cp_,1-U-V,R); an=rng.binomial(cn,1-U-V,R)
    for tag,se,sp in (('ожидаемые',0.95,0.92),('Se на пороге',0.90,0.92)):
        xs=rng.binomial(ap,se); xn=rng.binomial(an,sp)
        p=np.mean(accept(xs,ap,0.90)&accept(xn,an,0.85))
        print(f'{lab} | кандидатов {cp_}/{cn}, подтверждено в среднем {ap.mean():.0f}/{an.mean():.0f} | {tag}: P(соответствует)={p:.3f}')
