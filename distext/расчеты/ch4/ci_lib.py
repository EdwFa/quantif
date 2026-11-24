import numpy as np
from scipy.stats import norm, beta, binom
def wald(x,n,a):
    p=x/n; z=norm.ppf(1-a/2); h=z*np.sqrt(p*(1-p)/n); return np.clip(p-h,0,1),np.clip(p+h,0,1)
def wilson(x,n,a):
    p=x/n; z=norm.ppf(1-a/2); den=1+z*z/n; c=(p+z*z/(2*n))/den
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den; return c-h,c+h
def cp(x,n,a):
    x=np.asarray(x); lo=np.where(x==0,0.0,beta.ppf(a/2,np.maximum(x,1),n-x+1))
    up=np.where(x==n,1.0,beta.ppf(1-a/2,x+1,np.maximum(n-x,1))); return lo,up
def bca(x,n,a):
    """точный (идеальный) BCa-бутстрап для доли: p* = Bin(n, p_hat)/n"""
    x=np.atleast_1d(x); lo=np.empty(len(x)); up=np.empty(len(x))
    for k,xi in enumerate(x):
        ph=xi/n
        if xi==0 or xi==n: lo[k]=up[k]=ph; continue
        cdf_lt=binom.cdf(xi-1,n,ph); pm=binom.pmf(xi,n,ph)
        z0=norm.ppf(cdf_lt+0.5*pm)
        # jackknife acceleration
        d1=ph-(xi-1)/(n-1); d0=ph-xi/(n-1)   # theta_(.)≈ph
        s2=xi*d1**2+(n-xi)*d0**2; s3=xi*d1**3+(n-xi)*d0**3
        acc=s3/(6*s2**1.5) if s2>0 else 0.0
        out=[]
        for za in (norm.ppf(a/2),norm.ppf(1-a/2)):
            q=norm.cdf(z0+(z0+za)/(1-acc*(z0+za)))
            out.append(binom.ppf(q,n,ph)/n)
        lo[k],up[k]=out
    return lo,up
METHODS={'Вальд':wald,'Клоппер — Пирсон':cp,'Уилсон':wilson,'BCa':bca}
