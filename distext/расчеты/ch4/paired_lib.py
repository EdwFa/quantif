import numpy as np
from scipy.stats import norm
def _wilson(x,n,z):
    p=x/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*np.sqrt(np.maximum(p*(1-p)/n+z*z/(4*n*n),0))/den; return c-h,c+h
def wald_paired(a,b,c,d,alpha=0.05):
    n=a+b+c+d; z=norm.ppf(1-alpha/2); th=(b-c)/n; se=np.sqrt(np.maximum(b+c-(b-c)**2/n,0))/n
    return th-z*se, th+z*se
def newcombe_paired(a,b,c,d,alpha=0.05):
    a,b,c,d=[np.asarray(v,float) for v in (a,b,c,d)]
    n=a+b+c+d; z=norm.ppf(1-alpha/2)
    p1=(a+b)/n; p2=(a+c)/n; th=p1-p2
    l1,u1=_wilson(a+b,n,z); l2,u2=_wilson(a+c,n,z)
    A=a*d-b*c; A=np.where(A>0,np.maximum(A-n/2,0),A)
    den=np.sqrt((a+b)*(c+d)*(a+c)*(b+d)); phi=np.where(den>0,A/np.where(den>0,den,1),0)
    L=th-np.sqrt(np.maximum((p1-l1)**2-2*phi*(p1-l1)*(u2-p2)+(u2-p2)**2,0))
    U=th+np.sqrt(np.maximum((u1-p1)**2-2*phi*(u1-p1)*(p2-l2)+(p2-l2)**2,0))
    return L,U
def _tango_z(b,c,n,D):
    B=b*(1-D)+c*(1-3*D)-2*D*(n-b-c)
    x=(B+np.sqrt(np.maximum(B*B+8*n*c*D*(1-D),0)))/(4*n)
    x=np.clip(x,np.maximum(0,-D)+1e-12,(1-D)/2)
    v=(2*x+D-D*D)/n
    return ((b-c)/n-D)/np.sqrt(np.maximum(v,1e-15))
def tango_paired(a,b,c,d,alpha=0.05,it=60):
    b=np.asarray(b,float); c=np.asarray(c,float); n=np.asarray(a,float)+b+c+np.asarray(d,float)
    z=norm.ppf(1-alpha/2); th=(b-c)/n
    lo=np.full_like(th,-1+1e-9); hi=th.copy()          # lower: Z(D)=+z, Z decreasing in D
    for _ in range(it):
        m=(lo+hi)/2; f=_tango_z(b,c,n,m)>z; lo=np.where(f,m,lo); hi=np.where(f,hi,m)
    L=(lo+hi)/2
    lo=th.copy(); hi=np.full_like(th,1-1e-9)
    for _ in range(it):
        m=(lo+hi)/2; f=_tango_z(b,c,n,m)>-z; lo=np.where(f,m,lo); hi=np.where(f,hi,m)
    U=(lo+hi)/2
    return L,U
METHODS={'Вальд':wald_paired,'Ньюкомб':newcombe_paired,'Танго':tango_paired}
