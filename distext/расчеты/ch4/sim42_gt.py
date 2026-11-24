"""4.2: влияние надежности эталона и количественного индикатора I_GT (раздел 2.3.8).
Консенсусный эталон: два независимых эксперта с точностью q, при расхождении — третий (большинство).
Система: истинные Se 0,95, Sp 0,92; выборка 316 / 231 случаев по эталонной метке (план 4.2.x);
подвыборка двойной разметки 65 случаев (доля класса 50%), κ_min = 0,60, нижняя граница 95% (одностор.).
Без I_GT решение принимается всегда; с I_GT при κ_low < κ_min выборка не готова → «неопределенно»."""
import numpy as np
from scipy.stats import norm
from ci_lib import wilson, cp
def kappa_se(t):
    # Флейс — Коэн — Эверитт (1969), асимптотическая дисперсия каппы для таблицы 2x2
    n=t.sum(); p=(t/n).reshape(2,2); pr=p.sum(1); pc=p.sum(0)
    po=np.trace(p); pe=(pr*pc).sum()
    if pe>=1: return np.nan,np.nan
    k=(po-pe)/(1-pe)
    A=sum(p[i,i]*(1-(pr[i]+pc[i])*(1-k))**2 for i in range(2))
    B=(1-k)**2*sum(p[i,j]*(pc[i]+pr[j])**2 for i in range(2) for j in range(2) if i!=j)
    C=(k-pe*(1-k))**2
    return k,np.sqrt(max((A+B-C)/(n*(1-pe)**2),0))
rng=np.random.default_rng(421); R=40000; NP,NN=316,231; NDBL=65; KR=2
def acc_rej(x,n,thr):
    lo,_=wilson(x,n,0.05); _,ur=cp(x,n,0.05/KR); return np.where(lo>=thr,1,np.where(ur<thr,-1,0))
print('q | κ (истин.) | ошибка эталона | видимые Se/Sp | без I_GT: С/НС/НО | с I_GT: С/НС/НО | P(I_agreement=1)')
for q in (0.95,0.90,0.85,0.80):
    po=q*q+(1-q)**2; kap=(po-0.5)/0.5; err=(1-q)**3+3*(1-q)**2*q
    se_a=0.95*(1-err)+0.08*err; sp_a=0.92*(1-err)+0.05*err
    xs=rng.binomial(NP,se_a,R); xn=rng.binomial(NN,sp_a,R)
    st=np.stack([acc_rej(xs,NP,0.90),acc_rej(xn,NN,0.85)],1)
    d=np.where((st==-1).any(1),-1,np.where((st==1).all(1),1,0))
    # κ на подвыборке двойной разметки: таблица 2x2 двух экспертов при доле класса 0,5
    # клетки: оба «+», (+,-), (-,+), оба «-»
    p_pp=0.5*q*q+0.5*(1-q)**2; p_pm=q*(1-q); pr=np.array([p_pp,p_pm,p_pm,p_pp]); assert abs(pr.sum()-1)<1e-12
    t=rng.multinomial(NDBL,pr,size=R).astype(float)
    ok=np.zeros(R,bool)
    for i in range(R):
        k,se=kappa_se(t[i]); ok[i]= np.isfinite(k) and (k-norm.ppf(0.95)*se>=0.60)
    dg=np.where(ok,d,0)
    f=lambda a:' / '.join(f'{np.mean(a==v)*100:.1f}' for v in (1,-1,0))
    print(f'{q} | {kap:.2f} | {err*100:.1f}% | {se_a:.3f}/{sp_a:.3f} | {f(d)} | {f(dg)} | {ok.mean():.3f}')
