import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(1)
def cells(pi,k):
    v=pi*(1-pi)
    return np.array([pi*pi+k*v, v*(1-k), v*(1-k), (1-pi)**2+k*v])
def kappa_se(t):
    # t: counts a,b,c,d ; Fleiss-Cohen-Everitt 1969 large-sample variance
    n=t.sum(); p=t/n; p=p.reshape(2,2)
    pr=p.sum(1); pc=p.sum(0)
    po=np.trace(p); pe=(pr*pc).sum()
    if pe>=1: return np.nan,np.nan
    k=(po-pe)/(1-pe)
    A=sum(p[i,i]*(1-(pr[i]+pc[i])*(1-k))**2 for i in range(2))
    B=(1-k)**2*sum(p[i,j]*(pc[i]+pr[j])**2 for i in range(2) for j in range(2) if i!=j)
    C=(k-pe*(1-k))**2
    var=(A+B-C)/(n*(1-pe)**2)
    return k,np.sqrt(max(var,0))
def power(n,pi,kexp,kmin,alpha=0.05,R=4000):
    pr=cells(pi,kexp); z=norm.ppf(1-alpha); ok=0
    for _ in range(R):
        t=rng.multinomial(n,pr).astype(float)
        k,se=kappa_se(t)
        if np.isfinite(k) and k-z*se>=kmin: ok+=1
    return ok/R
def nmin(pi,kexp,kmin,pw=0.8):
    lo=10
    for n in range(20,3000,10):
        if power(n,pi,kexp,kmin,R=1500)>=pw:
            # refine
            for m in range(n-10,n+1):
                if power(m,pi,kexp,kmin,R=4000)>=pw: return m
            return n
for pi in (0.5,0.3,0.1,0.05):
    for kexp,kmin in ((0.8,0.6),(0.85,0.7)):
        print(pi,kexp,kmin,nmin(pi,kexp,kmin))
