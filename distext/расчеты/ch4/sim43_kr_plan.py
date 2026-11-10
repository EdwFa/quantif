import numpy as np
from scipy.stats import binom, norm
from ci_lib import *
# (c) ложное «не соответствует» по совокупности k независимых проверок на пороге
def q_fail(f,n,p,level_alpha):
    x=np.arange(n+1); lo,up=f(x,n,level_alpha); return (binom.pmf(x,n,p)*(up<p)).sum()
print('(c) k проверок Se на пороге, n=254 на проверку')
for preq in (0.80,0.90,0.95):
  for k in (1,5,11):
    for name,f in (('Уилсон',wilson),('Клоппер — Пирсон',cp)):
        q0=q_fail(f,254,preq,0.05); q1=q_fail(f,254,preq,0.05/k)
        # худший случай по p в [preq, preq+0.01] (пилообразность)
        ps=np.round(np.arange(preq,preq+0.0101,0.001),3)
        q0m=max(q_fail(f,254,p,0.05) for p in ps); q1m=max(q_fail(f,254,p,0.05/k) for p in ps)
        print(f'  P_req={preq} k={k:2d} {name:17s}: без поправки {100*(1-(1-q0)**k):5.2f}% (худш. {100*(1-(1-q0m)**k):5.2f}%), с k_R {100*(1-(1-q1)**k):5.2f}% (худш. {100*(1-(1-q1m)**k):5.2f}%)  [номинал {2.5:.1f}%]')
# (d) планирование
def wl(p,n,z=norm.ppf(0.975)):
    den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den; return c-h
def power(n,preq,pexp,f=wilson):
    x=np.arange(n+1); lo,_=f(x,n,0.05); return (binom.pmf(x,n,pexp)*(lo>=preq)).sum()
print('(d) планирование')
for preq,pexp in ((0.80,0.85),(0.85,0.90),(0.90,0.95),(0.95,0.98),(0.70,0.80)):
    nn=next(n for n in range(5,20000) if wl(pexp,n)>=preq)
    npow=next(n for n in range(5,20000) if all(power(m,preq,pexp)>=0.8 for m in range(n,n+30)))
    print(f'  P_req={preq} P_exp={pexp}: «нижняя граница в ожидаемой точке» n={nn}, мощность {power(nn,preq,pexp):.3f}; по мощности n={npow}, мощность {power(npow,preq,pexp):.3f}, мин. в окне {min(power(m,preq,pexp) for m in range(npow,npow+30)):.3f}')
