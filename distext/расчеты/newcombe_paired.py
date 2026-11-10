import math
from scipy.stats import norm, binomtest
def wilson(x,n,z):
    p=x/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return c-h,c+h
def newcombe_paired(a,b,c,d,alpha=0.05):
    n=a+b+c+d; z=norm.ppf(1-alpha/2)
    p1=(a+b)/n; p2=(a+c)/n; th=p1-p2
    l1,u1=wilson(a+b,n,z); l2,u2=wilson(a+c,n,z)
    A=a*d-b*c
    if A>0: A=max(A-n/2,0)
    den=math.sqrt((a+b)*(c+d)*(a+c)*(b+d))
    phi=A/den if den>0 else 0
    L=th-math.sqrt((p1-l1)**2-2*phi*(p1-l1)*(u2-p2)+(u2-p2)**2)
    U=th+math.sqrt((u1-p1)**2-2*phi*(u1-p1)*(p2-l2)+(p2-l2)**2)
    return p1,p2,th,L,U
a,b,c,d=210,20,8,16
print(newcombe_paired(a,b,c,d))
print('mcnemar exact p', binomtest(b,b+c,0.5).pvalue)
# wald paired
n=254; th=(b-c)/n; se=math.sqrt(b+c-(b-c)**2/n)/n; print('wald',th-1.96*se,th+1.96*se)
