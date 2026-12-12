from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
def read(name):
    return pd.read_csv(root / 'data' / 'full' / (name + '.csv'))

p = read('predictions').set_index('key')
r = read('transitions').set_index('first')
c = read('tracks').sort_values('date')
peaks = c[c.area_msh == c.groupby('track').area_msh.transform('max')].groupby('track').date.max()
a = p.loc[r.index]
b = p.loc[r['last']].set_axis(r.index)
assert a.track.eq(b.track).all() and a.track.eq(r.track).all()
assert r.index.is_unique and r['last'].is_unique
models = ['M0','M1','M2']
for m in ['A','B'] + models:
    np.testing.assert_allclose((a[m]-b[m])/r.days_elapsed, r[m])
r['peak'] = r.track.map(peaks)
r['start_date'] = a.date
r['central'] = (a.mu > .8) & (b.mu > .8)
r['visible'] = a.visual.isin(['partial','clear']) & b.visual.isin(['partial','clear'])
r['post'] = a.date > r.peak
r['from_peak'] = a.date >= r.peak
r['interior_peak'] = r.peak > r.track.map(c.groupby('track').date.min())
r['area_start'] = a.area_msh
r['strict'] = r.central & r.visible & r.post
r.to_csv(root / 'phase_intervals.csv')
for name, keep in [('all',r.days_elapsed>0),('central',r.central),('visible central',r.central & r.visible),
                   ('from peak central visible',r.central & r.visible & r.from_peak),
                   ('strict',r.strict),('interior strict',r.strict & r.interior_peak)]:
    q = r[keep]
    print(name,len(q),q.group.nunique(), 'mean A,B',q[['A','B']].mean().round(4).tolist(),
          'MAE',q[models].sub(q.B,axis=0).abs().mean().round(4).tolist())
print(r.loc[r.strict,['track','group','peak','area_start','days_elapsed','A','B']].reset_index().to_string(index=False))
trends = pd.read_csv(root/'trend_audit.csv')
rows = []
for start,q in trends.groupby('start'):
    keys = []
    key = start
    while key in r.index:
        keys.append(key)
        key = r.at[key,'last']
        assert len(keys) <= len(r)
    assert q.n.eq(len(keys)+1).all()
    pairs = r.loc[keys]
    row = dict(start=start,group=pairs.group.iloc[0],n_pairs=len(keys))
    for m in models:
        row['daily_'+m] = (pairs[m]-pairs.B).abs().mean()
    for fit in ['linear','exp']:
        values = q.set_index('m')[fit]
        for m in models:
            row[fit+'_'+m] = abs(values[m]-values.B)
    rows.append(row)
z = pd.DataFrame(rows)
z.to_csv(root/'matched_trends.csv',index=False)
print('series, groups, intervals',len(z),z.group.nunique(),z.n_pairs.sum())
for fit in ['daily','linear','exp']:
    w = z[[fit+'_'+m for m in models]]
    diff = w.iloc[:,2]-w.iloc[:,1]
    g = diff.groupby(z.group).mean().to_numpy()
    ci = np.quantile(np.random.default_rng(42).choice(g,(10000,len(g))).mean(1),[.025,.975])
    print(fit,w.mean().round(5).tolist(),'wins',(diff<0).sum(),'group delta',round(g.mean(),5),ci)
daily = z.daily_M2-z.daily_M1
linear = z.linear_M2-z.linear_M1
g = (linear-daily).groupby(z.group).mean().to_numpy()
print('change in contrast',g.mean(),np.quantile(np.random.default_rng(42).choice(g,(10000,len(g))).mean(1),[.025,.975]))
for source in ['area_msh','A','B']:
    area = a[source]
    subset = r.strict & area.between(50,150)
    q = r[subset]
    print('50–150',source,len(q),q.group.nunique(),q[['A','B']].mean().tolist(),(11*area[subset]**.15).mean())
