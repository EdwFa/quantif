import numpy as np
from scipy.stats import norm
from ci_lib import wilson
rng=np.random.default_rng(2027)
A=0.05; zl,zu=norm.ppf(A/2),norm.ppf(1-A/2)
def bca_from(boot,theta,jack):
    z0=norm.ppf(np.clip((boot<theta).mean()+0.5*(boot==theta).mean(),1e-9,1-1e-9))
    d=jack.mean()-jack; s2=(d**2).sum(); acc=(d**3).sum()/(6*s2**1.5) if s2>0 else 0
    q=[norm.cdf(z0+(z0+z)/(1-acc*(z0+z))) for z in (zl,zu)]
    return np.quantile(boot,q[0]),np.quantile(boot,q[1])
def cluster_sim(rho,R=1000,B=1000,npat=100,se=0.90):
    res={k:[0,0] for k in ('Уилсон без учета кластеров','Уилсон с эффектом дизайна','кластерный перцентильный','кластерный BCa')}
    for _ in range(R):
        m=rng.integers(1,5,npat)                       # 1–4 очага у пациента
        if rho>0:
            a=se*(1-rho)/rho; b=(1-se)*(1-rho)/rho; pp=rng.beta(a,b,npat)
        else: pp=np.full(npat,se)
        x=rng.binomial(m,pp); X=x.sum(); M=m.sum(); th=X/M
        def rec(k,lo,up): res[k][0]+= (lo<=se<=up); res[k][1]+= (lo>se)
        lo,up=wilson(X,M,A); rec('Уилсон без учета кластеров',lo,up)
        # эффект дизайна по оценке ICC (ANOVA-оценка)
        mbar=M/npat; resid=x-m*th; s=np.sum(resid**2)/(npat-1)/mbar
        var_cl=s/(M); var_bin=th*(1-th)/M; de=max(var_cl/var_bin,1.0) if var_bin>0 else 1.0
        ne=M/de; lo,up=wilson(th*ne,ne,A); rec('Уилсон с эффектом дизайна',lo,up)
        idx=rng.integers(0,npat,(B,npat)); boot=x[idx].sum(1)/m[idx].sum(1)
        rec('кластерный перцентильный',np.quantile(boot,A/2),np.quantile(boot,1-A/2))
        jack=(X-x)/(M-m)
        lo,up=bca_from(boot,th,jack); rec('кластерный BCa',lo,up)
    return {k:(v[0]/R,v[1]/R) for k,v in res.items()}
# Brier: верхняя граница
def brier_sim(n,R=3000,B=1000):
    out={'нормальное приближение':[0,0],'перцентильный бутстрап':[0,0],'BCa':[0,0]}
    # истинное значение по большой выборке
    def gen(N):
        p=rng.beta(2,5,N); y=rng.binomial(1,np.clip(p*1.3,0,1)); return (p-y)**2
    true=gen(2_000_000).mean()
    for _ in range(R):
        l=gen(n); th=l.mean()
        se=l.std(ddof=1)/np.sqrt(n); 
        def rec(k,lo,up): out[k][0]+=(lo<=true<=up); out[k][1]+=(up<true)
        rec('нормальное приближение',th+zl*se,th+zu*se)
        boot=l[rng.integers(0,n,(B,n))].mean(1)
        rec('перцентильный бутстрап',np.quantile(boot,A/2),np.quantile(boot,1-A/2))
        jack=(l.sum()-l)/(n-1); rec('BCa',*bca_from(boot,th,jack))
    return true,{k:(v[0]/R,v[1]/R) for k,v in out.items()}
for n in (50,100,300):
    t,r=brier_sim(n); print('Brier n',n,'true',round(t,4),{k:(round(a,3),round(b*100,2)) for k,(a,b) in r.items()})
