"""Смещение сравнения при разной доле отказов.
A и B имеют одинаковую чувствительность 0,85 (независимые ошибки). A отказывается от решения
в 60% случаев своих ошибок и в 5% правильных (доля отказов ≈ 13%). n_pos = 254, δ = 0,05."""
import numpy as np
from paired_lib import newcombe_paired
rng=np.random.default_rng(45)
n=254; R=20000; SE=0.85; DEL=0.05
def decide(L,U):
    return np.select([L>DEL, U<-DEL, (L>-DEL)&(U<DEL), L>-DEL, U<DEL],['A≻B','B≻A','A≈B','A⪰B','B⪰A'],'неопр.')
res={}
cntA=[];cntSeA=[]
for analysis in ('общее покрытое подмножество','все случаи, отказ = ошибка'):
    tally={}
    for _ in range(1):
        okA=rng.random((R,n))<SE; okB=rng.random((R,n))<SE
        ab=np.where(okA, rng.random((R,n))<0.05, rng.random((R,n))<0.60)
        if analysis=='общее покрытое подмножество':
            m=~ab; A_=okA&m; B_=okB&m
            a=(A_&B_).sum(1); b=(A_&~okB&m).sum(1); c=(~okA&okB&m).sum(1); d=(~okA&~okB&m).sum(1)
        else:
            A_=okA&~ab
            a=(A_&okB).sum(1); b=(A_&~okB).sum(1); c=(~A_&okB).sum(1); d=(~A_&~okB).sum(1)
        L,U=newcombe_paired(a,b,c,d); dec=decide(L,U)
        for k in np.unique(dec): tally[k]=np.mean(dec==k)
        seA=(a+b)/(a+b+c+d); seB=(a+c)/(a+b+c+d)
        tally['Se_A']=seA.mean(); tally['Se_B']=seB.mean(); tally['отказы_A']=ab.mean()
    res[analysis]=tally
    print(analysis,{k:round(v*100,1) for k,v in tally.items()})
