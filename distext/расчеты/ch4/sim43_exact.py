import numpy as np, json
from scipy.stats import binom, norm
from ci_lib import *
A=0.05
P=[0.60,0.70,0.80,0.85,0.90,0.95,0.97,0.99]; N=[20,50,100,200,500,1000]
res={}
for m,f in METHODS.items():
    rows=[]
    for n in N:
        x=np.arange(n+1); lo,up=f(x,n,A)
        for p in P:
            w=binom.pmf(x,n,p)
            cov=(w*((lo<=p)&(p<=up))).sum(); el=(w*(lo>p)).sum(); eu=(w*(up<p)).sum()
            wid=(w*(up-lo)).sum(); pt=(w*(x/n>=p)).sum()
            rows.append(dict(n=n,p=p,cov=cov,el=el,eu=eu,wid=wid,point=pt))
    res[m]=rows
json.dump(res,open('res43_grid.json','w'),ensure_ascii=False)
print('метод | ср.покрытие | мин.покрытие | доля сценариев с покрытием<0.93 | ср. P(низ>p) | макс P(низ>p) | макс P(верх<p)')
for m,rows in res.items():
    c=np.array([r['cov'] for r in rows]); el=np.array([r['el'] for r in rows]); eu=np.array([r['eu'] for r in rows])
    print(m, round(c.mean(),4), round(c.min(),4), round((c<0.93).mean(),3), round(el.mean(),4), round(el.max(),4), round(eu.max(),4))
pt=np.array([r['point'] for r in res['Уилсон']]); print('точечное правило P(p_hat>=p): ср',pt.mean().round(3),'мин',pt.min().round(3),'макс',pt.max().round(3))
# по n: ложное «соответствует» на пороге (P(low>p)) для p=0.90, 0.95
for p in (0.90,0.95):
    print('p=',p)
    for m,rows in res.items():
        print(' ',m,[ (r['n'],round(r['el']*100,2)) for r in rows if r['p']==p])
    print('  point',[ (r['n'],round(r['point']*100,1)) for r in res['Уилсон'] if r['p']==p])
