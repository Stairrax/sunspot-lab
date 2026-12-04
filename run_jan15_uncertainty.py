import argparse
import csv
import json
from pathlib import Path

import numpy as np
from astropy.time import Time
from scipy.stats import linregress, t

ROOT = Path(__file__).resolve().parent


def estimate(days, longitude, indices):
    fit = linregress(days[indices], longitude[indices])
    return dict(n=len(indices),span_days=float(np.ptp(days[indices])),speed=float(fit.slope+14.1844),formal_se=float(fit.stderr))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--coordinates',type=Path,default=ROOT/'docs/jan15_track/coordinates.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'results_jan15_uncertainty.json')
    args=parser.parse_args()
    with args.coordinates.open() as stream:
        rows=[r for r in csv.DictReader(stream) if r['method']=='darkness' and float(r['threshold'])==.65]
    times=Time([r['reference_time'] for r in rows])
    days=np.asarray((times-times[0]).value)
    longitude=np.rad2deg(np.unwrap(np.deg2rad([float(r['carrington_longitude_deg']) for r in rows])))
    n=len(days)
    if n!=13 or np.any(np.diff(days)<=0):
        raise ValueError('Expected 13 ordered observations')
    all_indices=np.arange(n)
    baseline=estimate(days,longitude,all_indices)
    fit=linregress(days,longitude)
    residual=longitude-(fit.intercept+fit.slope*days)
    cases={'first_24h':all_indices[:7],'last_24h':all_indices[6:],'without_first_last':all_indices[1:-1],'every_8h_start_0h':all_indices[::2],'every_8h_start_4h':all_indices[1::2]}
    sensitivity={name:estimate(days,longitude,indices) for name,indices in cases.items()}
    deleted={}
    for block in [1,2,3]:
        values=[]
        for start in range(n-block+1):
            keep=np.array([i for i in all_indices if not start<=i<start+block])
            values.append(dict(start_frame=start+1,end_frame=start+block,**estimate(days,longitude,keep)))
        deleted[str(block)]=values
    loo=np.array([r['speed'] for r in deleted['1']])
    jackknife=float(np.sqrt((n-1)/n*np.sum((loo-loo.mean())**2)))
    x=np.column_stack([np.ones(n),days-days.mean()])
    bread=np.linalg.inv(x.T@x)
    scores=x*residual[:,None]
    hac=[]
    for lag in range(5):
        meat=scores.T@scores
        for k in range(1,lag+1):
            cross=scores[k:].T@scores[:-k]
            meat+=(1-k/(lag+1))*(cross+cross.T)
        covariance=bread@meat@bread*n/(n-2)
        hac.append(dict(max_lag=lag,se=float(np.sqrt(covariance[1,1]))))
    result=dict(baseline=baseline,conditional_ols_95_interval=[baseline['speed']-t.ppf(.975,n-2)*baseline['formal_se'],baseline['speed']+t.ppf(.975,n-2)*baseline['formal_se']],residual_adjacent_correlation=float(np.corrcoef(residual[:-1],residual[1:])[0,1]),durbin_watson=float(np.sum(np.diff(residual)**2)/np.sum(residual**2)),jackknife_se=jackknife,hac_bartlett_df_corrected=hac,time_window_sensitivity=sensitivity,contiguous_deletions=deleted,note='Exploratory diagnostics on one selected track. OLS, HAC and jackknife are not calibrated total physical uncertainty; deletion ranges are not confidence intervals.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='contiguous_deletions'},indent=2))
    for block,values in deleted.items():
        print('Delete block',block,'range',min(r['speed'] for r in values),max(r['speed'] for r in values))


if __name__=='__main__':
    main()
