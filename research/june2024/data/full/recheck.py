from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root=Path(__file__).parent
def read(n):
    return pd.read_csv(root/(n+'.csv'))
t=read('train').query('radius==45 and threshold==0.16').dropna(subset=['B']).reset_index(drop=True)
p=read('predictions').set_index('key')
r=read('rates')
def features(d):
    return d.A.to_numpy()[:,None]*np.column_stack([np.ones(len(d)),np.log(d.A/20),1-d.mu,d.S])
x=features(t)
y=t.B.to_numpy()
a=p.loc[r['first']].reset_index()
b=p.loc[r['last']].reset_index()
dt=(pd.to_datetime(b.time,format='mixed')-pd.to_datetime(a.time,format='mixed')).dt.total_seconds().to_numpy()/86400
z=(features(a)-features(b))/dt[:,None]
v=(a.B-b.B).to_numpy()/dt
assert np.allclose(v,r.B)
def fit(i,n):
    return np.linalg.lstsq(x[i,:n],y[i],rcond=None)[0]
for n,m in [(1,'M0'),(3,'M1'),(4,'M2')]:
    assert np.allclose(z[:,:n]@fit(slice(None),n),r[m])
def avg(d):
    return np.abs(d[['A','M0','M1','M2']].sub(d.B,axis=0)).mean().round(4).to_list()
for d in [p,r,r[r.B>0],read('slopes')]: print(len(d),avg(d))
r['before']=a.visual
r['after']=b.visual
r['change']=a.visual!=b.visual
r['delta']=(r.M2-r.B).abs()-(r.M1-r.B).abs()
print(pd.crosstab(a.visual,b.visual))
for c,d in r.groupby('change'):print(c,len(d),d.group.nunique(),avg(d),d.groupby('group').delta.mean().mean())
r.to_csv(root/'transitions.csv',index=False)
rng=np.random.default_rng(12612)
groups=list(t.groupby('group').indices.values())
G=pd.get_dummies(r.group,dtype=float).to_numpy().T
G = G / G.sum(axis=1, keepdims=True)
print(len(groups),G.shape)
def trial():
    i=np.concatenate([groups[k] for k in rng.integers(len(groups),size=len(groups))])
    if np.linalg.matrix_rank(x[i])<4:return np.nan
    diff=np.abs(z@fit(i,4)-v)-np.abs(z[:,:3]@fit(i,3)-v)
    return rng.choice(G@diff,len(G)).mean()
dist=np.array([trial() for _ in range(10000)])
print(np.isfinite(dist).sum(),np.nanquantile(dist,[.025,.5,.975]))
g=r.groupby('group').delta.mean().sort_values()
fig,ax=plt.subplots(figsize=(8,3.1))
ax.bar(range(len(g)),g,color=np.where(g<0,'#00796b','#b55329'))
ax.axhline(0,color='#173347',lw=.8)
ax.set_xticks(range(len(g)),g.index,fontsize=8)
ax.set_xlabel('Номер группы по каталогу')
ax.set_ylabel('Разность ошибок, MSH/сут')
ax.spines[['right','top']].set_visible(False)
fig.tight_layout()
fig.savefig(root/'delta.png',dpi=180)
u=r[r.change].copy()
u['without_group']=(u.delta.sum()-u.delta)/(len(u)-1)
u.to_csv(root/'eight.csv',index=False)
s=read('sensitivity')
row=s[s['first']=='2024-06-02_214-1'].iloc[0]
fig,ax=plt.subplots(figsize=(8,3))
rad=[39,42,45,48,54]
for k,col,sym in [(14,'#14617a','o'),(16,'#763f86','s'),(18,'#ae4f20','^')]:
    ax.plot(rad,[row[f'b{i}_{k}'] for i in rad],marker=sym,color=col,label='0,'+str(k))
ax.axhline(0,color='black',lw=.8)
ax.set_xticks(rad)
ax.set_xlabel('Радиус диска, пиксели')
ax.set_ylabel('D, MSH/сут')
ax.legend(title='Порог',bbox_to_anchor=(1,1))
ax.spines[['right','top']].set_visible(False)
fig.tight_layout()
fig.savefig(root/'radius.png',dpi=180)
