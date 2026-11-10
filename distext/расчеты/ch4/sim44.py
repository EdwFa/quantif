import numpy as np, json
from paired_lib import METHODS
rng=np.random.default_rng(44)
SEB=0.90; DEL=0.05; R=20000
def cells(D,psi):
    q12=(psi+D)/2; q21=(psi-D)/2; q11=SEB-q21; q22=1-q11-q12-q21; return [q11,q12,q21,q22]
out=[]
for n in (100,254,500):
  for psi in (0.06,0.12):
    row={'n':n,'psi':psi}
    for name,f in METHODS.items():
        r={}
        for D,key in ((-DEL,'ni'),(DEL,'sup_eq'),(0.0,'zero')):
            t=rng.multinomial(n,cells(D,psi),size=R); a,b,c,d=t.T
            L,U=f(a,b,c,d)
            if key=='ni': r['ложн_неухудш']=np.mean(L>-DEL); r['покр_ni']=np.mean((L<=D)&(D<=U))
            if key=='sup_eq': r['ложн_превосх']=np.mean(L>DEL); r['ложн_неразл']=np.mean((L>-DEL)&(U<DEL)); r['покр_sup']=np.mean((L<=D)&(D<=U))
            if key=='zero': r['ложн_стат_разл']=np.mean((L>0)|(U<0)); r['покр_0']=np.mean((L<=0)&(0<=U))
        row[name]=r
    out.append(row)
    print(n,psi,{k:{kk:round(vv*100,2) for kk,vv in v.items()} for k,v in row.items() if isinstance(v,dict)})
json.dump(out,open('res44.json','w'),ensure_ascii=False,indent=1)
