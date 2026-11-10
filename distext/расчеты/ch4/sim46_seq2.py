"""4.6: последовательный план для двух показателей (Se, Sp) по правилу 3.5.9.2.
Пример 3.5.6.2: Se_req .90 (exp .95), Sp_req .85 (exp .92), n_max 254/324, стоимость c_pos=5, c_neg=1.
3 равноотстоящих просмотра, границы О'Брайена — Флеминга: U — расходование alpha/2=0,025, L — 0,025/k_R, k_R=2."""
import numpy as np
from scipy.stats import norm, multivariate_normal
rng=np.random.default_rng(462)
K=3; A=0.025; KR=2
def obf(alpha):
    t=np.arange(1,K+1)/K; cov=np.sqrt(np.minimum.outer(t,t)/np.maximum.outer(t,t)); lo,hi=1,7
    for _ in range(60):
        c=(lo+hi)/2; p=1-multivariate_normal(np.zeros(K),cov).cdf(c/np.sqrt(t)); lo,hi=(lo,c) if p<alpha else (c,hi)
    return c/np.sqrt(t)
U=obf(A); L=obf(A/KR)
CH=[dict(req=0.90,exp=0.95,n=254,c=5),dict(req=0.85,exp=0.92,n=324,c=1)]
def run(true,R=40000,fut=True,eta=0.10):
    out=dict(pass_=0,fail=0,fut=0,inc=0); cost=0.0
    data=[rng.random((R,ch['n']))<p for ch,p in zip(CH,true)]
    cs=[np.cumsum(d,1) for d in data]
    for r_ in range(R):
        st=['inc','inc']; res=None
        for r in range(K):
            ns=[int(round(ch['n']*(r+1)/K)) for ch in CH]
            cps=[]
            for j,ch in enumerate(CH):
                n=ns[j]; x=cs[j][r_,n-1]; z=(x/n-ch['req'])/np.sqrt(ch['req']*(1-ch['req'])/n)
                if st[j]=='inc':
                    if z>=U[r]: st[j]='pass'
                    elif z<=-L[r]: st[j]='fail'
                if st[j]=='pass': cps.append(1.0)
                elif st[j]=='fail': cps.append(0.0)
                else:
                    N=ch['n']; th=(ch['exp']-ch['req'])/np.sqrt(ch['req']*(1-ch['req']))
                    cps.append(1-norm.cdf((U[-1]*np.sqrt(N)-z*np.sqrt(n)-th*(N-n))/np.sqrt(N-n)) if n<N else 0.0)
            if 'fail' in st: res='fail'; break
            if all(s=='pass' for s in st): res='pass_'; break
            if fut and r<K-1 and np.prod(cps)<eta: res='fut'; break
        else: res='inc'
        out[res]+=1; cost+=sum(ch['c']*n for ch,n in zip(CH,ns))
    return {k:v/R for k,v in out.items()}, cost/R
if __name__=="__main__": print("U",U.round(2),"L",L.round(2))
if __name__=='__main__':
    fixed_cost=5*254+324
    for lab,t in (('ожидаемые (0,95; 0,92)',(0.95,0.92)),('Se на пороге (0,90; 0,92)',(0.90,0.92)),('Sp на пороге (0,95; 0,85)',(0.95,0.85)),('Se нарушена (0,85; 0,92)',(0.85,0.92)),('Sp нарушена (0,95; 0,80)',(0.95,0.80))):
        a,ca=run(t); b,cb=run(t,fut=False)
        print(f'{lab}: с бесп.: С {a["pass_"]*100:.1f} НС {a["fail"]*100:.1f} НО {(a["fut"]+a["inc"])*100:.1f} (бесп. {a["fut"]*100:.1f}) ср.стоим {ca:.0f} | без бесп.: С {b["pass_"]*100:.1f} НС {b["fail"]*100:.1f} НО {b["inc"]*100:.1f} ср.стоим {cb:.0f} | фикс. стоим {fixed_cost}')
