import numpy as np
from scipy.stats import binom
from ci_lib import *
n=254
for p in (0.80,0.85,0.88):
    for k in (1,11):
        r=[]
        for f in (wilson,cp):
            x=np.arange(n+1); lo,up=f(x,n,0.05/k); r.append((binom.pmf(x,n,p)*(up<0.90)).sum())
        print(f'Se={p} k_R={k}: P(доказано нарушение) Уилсон {r[0]*100:.1f}%  Клоппер — Пирсон {r[1]*100:.1f}%')
