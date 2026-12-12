from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

root = Path(__file__).resolve().parent
data = root / 'data/full'
train = pd.read_csv(data / 'train.csv').query('radius == 45 and threshold == 0.16').dropna(subset=['B'])
test = pd.read_csv(data / 'predictions.csv').set_index('key')
pairs = pd.read_csv(data / 'rates.csv')
coef = pd.read_csv(data / 'coefficients.csv').query('model == "M2"')
print(coef[['r','t','train_n','k3']].to_string(index=False))
print('corr', test.S.corr(np.log(test.A)))
print(test.groupby('visual').S.median())
u = test.S[test.visual == 'clear']
v = test.S[test.visual == 'partial']
print('AUC', mannwhitneyu(u, v).statistic / (len(u)*len(v)))
weights = pd.get_dummies(pairs.group, dtype=float).to_numpy().T
weights = weights / weights.sum(axis=1, keepdims=True)
draw = np.random.default_rng(20261212).integers(len(weights), size=(10000,len(weights)))

def rate(y):
    return (y.loc[pairs['first']].to_numpy() - y.loc[pairs['last']].to_numpy()) / pairs.days_elapsed.to_numpy()

for source, target in [('A','B'),('B','A')]:
    a, b = [np.log(d[source].to_numpy()/20) for d in [train,test]]
    slope, intercept = np.polyfit(a, train.S, 1)
    def features(d, log_area):
        return d[source].to_numpy()[:,None] * np.column_stack([
            np.ones(len(d)), log_area, 1-d.mu, d.S, log_area**2,
            d.S - slope*log_area - intercept])
    x, z = features(train,a), features(test,b)
    estimates = {}
    errors = {}
    for model, cols in {'M0':[0], 'M1':[0,1,2], 'M2':[0,1,2,3], 'resid':[0,1,2,5],
                        'Q1':[0,1,2,4], 'Q2':[0,1,2,4,3]}.items():
        beta = np.linalg.lstsq(x[:,cols],train[target],rcond=None)[0]
        estimates[model] = pd.Series(z[:,cols] @ beta, index=test.index)
        errors[model] = np.abs(rate(estimates[model])-rate(test[target]))
        if source=='A' and model.startswith('M'):
            np.testing.assert_allclose(estimates[model],test[model])
    delta = (estimates['M2']-estimates['resid']).abs().max()
    assert delta < 1e-8
    print(source, 'to',target,'max residualization difference',delta)
    print(pd.DataFrame(errors).mean())
    for m,n in [('M2','M1'),('Q2','Q1')]:
        diff = weights @ (errors[m]-errors[n])
        print(m,n,diff.mean(),np.quantile(diff[draw].mean(axis=1),[.025,.975]))

grid = pd.read_csv(data / 'train.csv').dropna(subset=['B'])
grid = grid.merge(coef[['r','t']].assign(threshold=coef.t/100),left_on=['radius','threshold'],right_on=['r','threshold'])
common = grid.groupby('id').size()
grid = grid[grid.id.isin(common[common == len(coef)].index)]
assert not grid.duplicated(['id','r','t']).any()
print('common training rows per setting',grid.id.nunique())
for (radius, threshold), d in grid.groupby(['r','t']):
    x = d.A.to_numpy()[:,None] * np.column_stack([np.ones(len(d)), np.log(d.A/20), 1-d.mu, d.S])
    assert np.linalg.matrix_rank(x) == 4
    print(radius, threshold, round(np.linalg.lstsq(x,d.B,rcond=None)[0][-1],6))
