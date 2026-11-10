import numpy as np, json
from scipy.stats import binom
from ci_lib import *
A=0.05; N=[20,50,100,200,500,1000]; PG=np.round(np.arange(0.600,0.9901,0.001),3)
out={}
for m,f in METHODS.items():
    out[m]={}
    for n in N:
        x=np.arange(n+1); lo,up=f(x,n,A)
        W=binom.pmf(x[None,:],n,PG[:,None])
        cov=(W*((lo<=PG[:,None])&(PG[:,None]<=up))).sum(1)
        el=(W*(lo>PG[:,None])).sum(1); eu=(W*(up<PG[:,None])).sum(1); wid=(W*(up-lo)).sum(1)
        out[m][n]=dict(cov_mean=cov.mean(),cov_min=cov.min(),cov_lt93=(cov<0.93).mean(),
            el_mean=el.mean(),el_max=el.max(),el_gt=(el>0.03).mean(),eu_mean=eu.mean(),eu_max=eu.max(),eu_gt=(eu>0.03).mean(),
            p_eu_max=float(PG[eu.argmax()]),wid=wid.mean())
json.dump(out,open('res43_fine.json','w'),ensure_ascii=False,indent=0)
for m in out:
    print(m)
    for n in N:
        r=out[m][n]; print(f"  n={n:5d} cov mean {r['cov_mean']:.4f} min {r['cov_min']:.4f} <93%: {r['cov_lt93']:.3f} | низ>p mean {r['el_mean']*100:.2f}% max {r['el_max']*100:.2f}% | верх<p mean {r['eu_mean']*100:.2f}% max {r['eu_max']*100:.2f}% at p={r['p_eu_max']} | width {r['wid']:.4f}")
