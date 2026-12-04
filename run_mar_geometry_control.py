import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from feb_mar_diagnostics import TABLES, GEOMETRY_KEYS, sphere, rms

PARAMETERS = {'CRPIX1': 1., 'CRPIX2': 1., 'CROTA2': .01, 'scale': .001,
              'CRLT_OBS': .01, 'CRLN_OBS': .01, 'DSUN_OBS': .001, 'RSUN_REF': .001}
MODELS = [('CRPIX1',), ('CRLN_OBS',), ('CRPIX1', 'CRPIX2'), ('CROTA2',), ('scale',),
          ('CRPIX1', 'CRPIX2', 'CROTA2', 'scale'),
          ('CRPIX1', 'CRPIX2', 'CROTA2', 'scale', 'CRLT_OBS', 'CRLN_OBS')]


def analyze(metadata, matches):
    h = metadata.query('month == 3').set_index('frame')
    m = matches[(matches.template == 21) & matches.candidate.isin([2, 4, 5])
                & matches.accepted].copy()

    def headers(group):
        return {key: h.loc[group.frame, key].to_numpy() for key in GEOMETRY_KEYS}

    original = sphere(m.x.to_numpy(), m.y.to_numpy(), headers(m))
    if not np.allclose(original, np.array([m.lon, m.lat]), rtol=0, atol=1e-7):
        raise ValueError('Stored coordinates did not reproduce')
    m = m[m.frame <= 12].sort_values(['candidate', 'frame']).reset_index(drop=True)
    for candidate in (2, 4, 5):
        if m.loc[m.candidate == candidate, 'frame'].tolist() != list(range(1, 13)):
            raise ValueError('Expected 12 common frames')
    H = headers(m)
    t = (m.frame.to_numpy()-7)/6
    base = sphere(m.x.to_numpy(), m.y.to_numpy(), H)

    def detrend(a):
        result = a.copy()
        for candidate in (2, 4, 5):
            ix = m.candidate.to_numpy() == candidate
            X = np.c_[np.ones(ix.sum()), t[ix]]
            result[..., ix] = a[..., ix]-(X @ np.linalg.lstsq(X, a[..., ix].T, rcond=None)[0]).T
        return result

    def perturb(parameter, amplitude, shape):
        hh = {k: v.copy() for k, v in H.items()}
        if parameter == 'scale':
            for key in ('CDELT1', 'CDELT2'):
                hh[key] *= 1+amplitude*shape
        elif parameter in ('DSUN_OBS', 'RSUN_REF'):
            hh[parameter] *= 1+amplitude*shape
        else:
            hh[parameter] += amplitude*shape
        return sphere(m.x.to_numpy(), m.y.to_numpy(), hh)

    residual = detrend(base)
    J = {p: detrend((perturb(p, a, t*t)-perturb(p, -a, t*t))/2)
         for p, a in PARAMETERS.items()}
    mask5 = m.candidate.to_numpy() == 5
    sensitivity = []
    for p, a in PARAMETERS.items():
        v = J[p]
        vc, rc = v[0, mask5], residual[0, mask5]
        gain = vc @ rc/(vc @ vc)
        joint = v.ravel() @ residual.ravel()/(v.ravel() @ v.ravel())
        delta = (perturb(p, a, np.ones_like(t))-base)[0]
        slopes = {f'constant_speed_change_{c}': np.polyfit(t[m.candidate == c], delta[m.candidate == c], 1)[0]
                  for c in (2, 4, 5)}
        sensitivity.append(dict(parameter=p, unit=a, mar5_lon_rms_unit=rms(vc),
            mar5_lat_rms_unit=rms(v[1, mask5]), mar5_amplitude=gain*a,
            mar5_lon_rms_after=rms(rc-gain*vc), joint_amplitude=joint*a,
            joint_lon_rms_after=rms((residual-joint*v)[0]),
            joint_lat_rms_after=rms((residual-joint*v)[1]), **slopes))

    holdout = []
    for model in MODELS:
        A = np.stack([J[p] for p in model], axis=-1)
        X = A[:, ~mask5, :].reshape(-1, len(model))
        coeff = np.linalg.lstsq(X, residual[:, ~mask5].ravel(), rcond=None)[0]
        r = residual-A@coeff
        holdout.append(dict(parameters='+'.join(model),
            amplitudes=';'.join(f'{v:.10g}' for v in coeff*np.array([PARAMETERS[p] for p in model])),
            lon_before=rms(residual[0, mask5]), lat_before=rms(residual[1, mask5]),
            lon_after=rms(r[0, mask5]), lat_after=rms(r[1, mask5]),
            ctrl_lon_after=rms(r[0, ~mask5]), ctrl_lat_after=rms(r[1, ~mask5]),
            condition=np.linalg.cond(X)))
    return pd.DataFrame(sensitivity), pd.DataFrame(holdout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, default=TABLES)
    parser.add_argument('--matches', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results_mar_geometry'))
    args = parser.parse_args()
    metadata = pd.read_csv(args.tables/'feb_mar_fits_verified.csv')
    matches = pd.read_csv(args.matches or args.tables/'mar_neighbor_matches.csv')
    sensitivity, holdout = analyze(metadata, matches)
    args.output.mkdir(parents=True, exist_ok=False)
    sensitivity.to_csv(args.output/'mar_geometry_sensitivity.csv', index=False)
    holdout.to_csv(args.output/'mar_geometry_holdout.csv', index=False)
    print(holdout.to_string(index=False))


if __name__ == '__main__':
    main()
