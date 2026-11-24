"""4.6: проверка примеров 3.5.6.2 и 3.5.6.3 моделированием."""
import numpy as np
from scipy.stats import norm, binom
from ci_lib import wilson
rng=np.random.default_rng(46)
R=200_000
def acc(x,n,preq,a=0.05): lo,_=wilson(x,n,a); return lo>=preq
print('Пример 1: Se_req .90 Sp_req .85')
for name,(npos,nneg) in {'равное':(315,231),'оптимальное c=5/20':(254,324)}.items():
    for lab,se,sp in (('ожидаемые значения',0.95,0.92),('Se на пороге',0.90,0.92),('Sp на пороге',0.95,0.85)):
        xs=rng.binomial(npos,se,R); xp=rng.binomial(nneg,sp,R)
        p=np.mean(acc(xs,npos,0.90)&acc(xp,nneg,0.85))
        # exact
        ex=(binom.pmf(np.arange(npos+1),npos,se)*acc(np.arange(npos+1),npos,0.90)).sum()*(binom.pmf(np.arange(nneg+1),nneg,sp)*acc(np.arange(nneg+1),nneg,0.85)).sum()
        print(f'  {name:20s} {lab:20s} моделирование {p:.4f}  точно {ex:.4f}')
print('Пример 2: скрининг, Se_req .90, NPV_req .993, Se .95, Sp .85')
def npv(se,sp,pr): return (1-pr)*sp/((1-pr)*sp+pr*(1-se))
z1=norm.ppf(1-0.0125)
def enriched(se,sp,pr_true,pr_assumed,npos=256,nneg=190,R=R,pr_range=None):
    xs=rng.binomial(npos,se,R); xn=rng.binomial(nneg,sp,R)
    lse,_=wilson(xs,npos,0.025); lsp,_=wilson(xn,nneg,0.025)
    lse_a,_=wilson(xs,npos,0.05)
    if pr_range is None: nl=npv(lse,lsp,pr_assumed)
    else: nl=np.minimum(npv(lse,lsp,pr_range[0]),npv(lse,lsp,pr_range[1]))
    return np.mean((lse_a>=0.90)&(nl>=0.993)), npv(se,sp,pr_true)
def stream(se,sp,pr,n=4800,R=40_000):
    pos=rng.binomial(n,pr,R); tp=rng.binomial(pos,se); neg=n-pos; tn=rng.binomial(neg,sp)
    fn=pos-tp; # NPV = TN/(TN+FN)
    lse,_=wilson(tp,pos,0.05); lnpv,_=wilson(tn,tn+fn,0.05)
    return np.mean((lse>=0.90)&(lnpv>=0.993))
for pr in (0.05,0.08,0.12):
    p_en,tn=enriched(0.95,0.85,pr,0.05)
    p_rng,_=enriched(0.95,0.85,pr,None,pr_range=(0.03,0.12))
    p_st=stream(0.95,0.85,pr)
    print(f'  Prev факт {pr}: истинная NPV {tn:.4f} | обогащ.(Prev=0,05) P(соотв) {p_en:.4f} | обогащ.(Prev∈[0,03;0,12]) {p_rng:.4f} | поток n=4800 {p_st:.4f}')
# стоимость/мощность обогащенного при диапазоне Prev: подобрать n
def power_range(npos,nneg,R=40_000):
    return enriched(0.95,0.85,0.05,None,npos,nneg,R,pr_range=(0.03,0.08))[0]
for npos,nneg in ((256,190),(256,800)):
    print('  диапазон Prev [0,03;0,08], n',npos,nneg,'мощность',round(power_range(npos,nneg),3),'стоимость',5*npos+nneg)
print('подбор объема при Prev ∈ [0,03; 0,08]')
for npos,nneg in ((600,300),(800,300),(1000,300),(1000,500),(1200,400)):
    print('  n',npos,nneg,'мощность',round(power_range(npos,nneg),3),'стоимость',5*npos+nneg)
