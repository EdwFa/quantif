"""Д-4: последовательный план с трехзначным правилом.
Показатель Se (higher is better), P_req=0.90, P_exp=0.95, 1-beta=0.80,
alpha/2=0.025 на сторону Accept, alpha/(2 k_R) на сторону Reject (k_R=11).
Статистика — score (Уилсон): Z = (p_hat - p_req)/sqrt(p_req(1-p_req)/n).
Accept на просмотре r: Z_r >= u_r; Reject: Z_r <= -l_r; бесперспективность — по условной мощности.
"""
import numpy as np
from scipy.stats import norm, binom, multivariate_normal
rng=np.random.default_rng(7)
PREQ,PEXP=0.90,0.95; A=0.025; KR=11; AR=A/KR; K=3
def obf_const(alpha,K):
    t=np.arange(1,K+1)/K
    cov=np.sqrt(np.minimum.outer(t,t)/np.maximum.outer(t,t))
    lo,hi=1.0,6.0
    for _ in range(60):
        c=(lo+hi)/2; b=c/np.sqrt(t)
        p=1-multivariate_normal(mean=np.zeros(K),cov=cov).cdf(b)
        lo,hi=(lo,c) if p<alpha else (c,hi)
    return c/np.sqrt(t)
U=obf_const(A,K); L=obf_const(AR,K)
z1=norm.ppf(1-A); zR=norm.ppf(1-AR)
def Zs(x,n): return (x/n-PREQ)/np.sqrt(PREQ*(1-PREQ)/n)
# fixed n: exact power of Wilson/score rule at PEXP, first n with power>=0.8 over window 30
def pw_fixed(n):
    x=np.arange(n+1); acc=Zs(x,n)>=z1
    return binom.pmf(x[acc],n,PEXP).sum()
nf=next(n for n in range(50,2000) if all(pw_fixed(m)>=0.8 for m in range(n,n+30)))
def run(p,nmax,seq,fut_rule,R=40000,gamma=0.10):
    looks=[int(round(nmax*(r+1)/K)) for r in range(K)] if seq else [nmax]
    ub=U if seq else [z1]; lb=L if seq else [zR]
    out={'pass':0,'fail':0,'inc':0,'fut':0}; nsum=0
    theta=(PEXP-PREQ)/np.sqrt(PREQ*(1-PREQ))   # дрейф на sqrt(n)
    for _ in range(R):
        y=rng.random(nmax)<p; cs=np.cumsum(y); res=None
        for r,n in enumerate(looks):
            z=Zs(cs[n-1],n)
            if z>=ub[r]: res='pass';break
            if z<=-lb[r]: res='fail';break
            if seq and fut_rule and r<len(looks)-1:
                N=looks[-1]; B=z*np.sqrt(n)
                cp=1-norm.cdf((ub[-1]*np.sqrt(N)-B-theta*(N-n))/np.sqrt(N-n))
                if cp<gamma: res='fut';break
        else: n=looks[-1]
        if res is None: res='inc'
        out[res]+=1; nsum+=n
    return {k:v/R for k,v in out.items()}, nsum/R
print('U',U.round(3),'L',L.round(3),'fixed n',nf, 'fixed power',round(pw_fixed(nf),3))
# max n of sequential: inflate until power>=0.8 at PEXP
for nmax in range(nf, int(nf*1.3), 6):
    r,_=run(PEXP,nmax,True,True,R=8000)
    if r['pass']>=0.80: break
print('nmax',nmax)
print('p | fixed: pass fail inc | seq: pass fail fut inc E[n] | old rule (fut=fail): P(не соотв.)')
for p in (0.85,0.88,0.90,0.92,0.95):
    f,_=run(p,nf,False,False)
    s,en=run(p,nmax,True,True)
    print(p,'|',round(f['pass'],3),round(f['fail'],3),round(f['inc'],3),'|',
          round(s['pass'],3),round(s['fail'],3),round(s['fut'],3),round(s['inc'],3),round(en,1),'|',
          round(s['fail']+s['fut'],3))
print('без правила бесперспективности: p | pass fail inc E[n]')
for p in (0.85,0.88,0.90,0.92,0.95):
    s,en=run(p,nmax,True,False)
    print(p,'|',round(s['pass'],3),round(s['fail'],3),round(s['inc'],3),round(en,1))
