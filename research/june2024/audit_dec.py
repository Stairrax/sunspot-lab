from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial import Delaunay
from scipy.optimize import least_squares
root=Path('data/full')
def read(name):return pd.read_csv(root/(name+'.csv'))
t=read('train').query('radius==45 and threshold==0.16').dropna(subset=['B'])
p=read('predictions').set_index('key')
r=read('rates')
def f(d):return np.column_stack([np.ones(len(d)),np.log(d.A/20),1-d.mu,d.S])
for n in [1,3,4]:
    X=t.A.to_numpy()[:,None]*f(t)[:,:n]
    print(n,np.linalg.cond(X),np.linalg.matrix_rank(X))
    if n>1:
        inside=pd.Series(Delaunay(f(t)[:,1:n]).find_simplex(f(p)[:,1:n])>=0,index=p.index)
        both=r['first'].map(inside)&r['last'].map(inside)
        print(inside.sum(),both.sum())
        for part in (r[both],r[~both]):
            print(part.group.nunique(),part[['M0','M1','M2']].sub(part.B,axis=0).abs().mean().values)
print(p[['A','M0','M1','M2']].sub(p.B,axis=0).abs().div(p.B,axis=0).mean()*100)
links=dict(zip(r['first'],r['last']))
rows=[]
for start in sorted(set(links)-set(links.values())):
    keys=[start]
    while keys[-1] in links:keys.append(links[keys[-1]])
    if len(keys)<3:continue
    q=p.loc[keys]
    time=pd.to_datetime(q.time,format='mixed')
    x=(time-time.iloc[0]).dt.total_seconds().to_numpy()/86400
    for m in ['B','M0','M1','M2']:
        y=q[m].to_numpy()
        lin=np.polyval(np.polyfit(x,y,1),x)
        fit=least_squares(lambda ab:np.exp(ab[0]+ab[1]*x)-y,np.polyfit(x,np.log(y),1)[::-1])
        assert fit.success
        exp=fit.fun+y
        def score(z):return 1-((y-z)**2).sum()/((y-y.mean())**2).sum()
        rows.append([start,m,len(q),score(lin),score(exp),(lin[0]-lin[-1])/x[-1],(exp[0]-exp[-1])/x[-1]])
d=pd.DataFrame(rows,columns=['start','m','n','linR','expR','linear','exp'])
a=d.query('m=="B"')
print(a.n.value_counts(),(a.linR-a.expR).abs().median(),(a.linR-a.expR).abs().max(),(a.linear*a.exp<0).sum())
for col in ['linear','exp']:
    z=d.pivot(index='start',columns='m',values=col)
    print(z.sub(z.B,axis=0).abs().mean())
d.to_csv('trend_audit.csv',index=False)
part=r[both].copy()
delta=((part.M2-part.B).abs()-(part.M1-part.B).abs()).groupby(part.group).mean().to_numpy()
print('M2 inside, group mean and CI',delta.mean(),np.quantile(np.random.default_rng(42).choice(delta,(10000,len(delta))).mean(1),[.025,.975]))
r['both_inside_M2']=both
r.to_csv('support.csv',index=False)
