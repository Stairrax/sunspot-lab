import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.stats import linregress

from feb_mar_diagnostics import (TABLES, CARRINGTON_RATE, GEOMETRY_KEYS, find_fits,
                                 read_fits, verify_header, coords, unwrap, rms)

TRACKS = ('feb49', 'feb57', 'mar5', 'mar2')
THRESHOLDS = (.60, .625, .65, .675, .70)


def radial_profile(image, header):
    cx, cy = header['CRPIX1']-1, header['CRPIX2']-1
    rx = header['RSUN_OBS']/abs(header['CDELT1'])
    ry = header['RSUN_OBS']/abs(header['CDELT2'])
    sy, sx = np.mgrid[0:image.shape[0]:4, 0:image.shape[1]:4]
    radius = np.sqrt(((sx-cx)/rx)**2+((sy-cy)/ry)**2)
    sample = image[::4, ::4]
    edges = np.linspace(0, .75, 76)
    profile = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        values = sample[(radius >= lo) & (radius < hi) & np.isfinite(sample) & (sample > 0)]
        profile.append(np.median(values) if len(values) >= 8 else np.nan)
    return cx, cy, rx, ry, (edges[:-1]+edges[1:])/2, np.array(profile)


def normalized_patch(image, profile, row):
    cx, cy, rx, ry, mid, values = profile
    yy, xx = np.mgrid[row.y0:row.y1, row.x0:row.x1]
    rr = np.sqrt(((xx-cx)/rx)**2+((yy-cy)/ry)**2)
    valid = np.isfinite(values) & (values > 0)
    if valid.sum() < 60:
        raise ValueError('Insufficient radial background')
    return np.where(rr < .65, image[row.y0:row.y1, row.x0:row.x1]/
                    np.interp(rr, mid[valid], values[valid]), np.nan).astype(np.float32)


def measure(patch, threshold):
    if not np.isfinite(patch).all():
        return None, 'invalid'
    labels, _ = label(patch < threshold)
    ids = np.flatnonzero(np.bincount(labels.ravel())[1:] >= 12)+1
    if len(ids) != 1:
        return None, 'component_count'
    mask = labels == ids[0]
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return None, 'boundary'
    y, x = np.nonzero(mask)
    weights = 1-patch[mask].astype(float)
    return (mask.sum(), x.mean(), y.mean(), np.average(x, weights=weights),
            np.average(y, weights=weights), mask), 'ok'


def statistics(group):
    g = group.sort_values('frame')
    t = (g.ref_t-g.ref_t.iloc[0]).dt.total_seconds().to_numpy()/86400
    y = unwrap(g.lon.to_numpy())
    f = linregress(t, y)
    residual = y-f.intercept-f.slope*t
    X = np.column_stack([np.ones(len(t)), t-t.mean()])
    bread = np.linalg.inv(X.T@X)
    scores = X*residual[:, None]
    meat = scores.T@scores
    frames = g.frame.to_numpy()
    for i in range(len(g)):
        for j in range(i):
            lag = frames[i]-frames[j]
            if lag <= 2:
                q = np.outer(scores[i], scores[j])
                meat += (1-lag/3)*(q+q.T)
    hac = np.sqrt(max(0., (bread@meat@bread)[1, 1]*len(t)/(len(t)-2)))
    pairs = np.diff(frames) == 1
    corr = np.corrcoef(residual[:-1][pairs], residual[1:][pairs])[0, 1] if pairs.sum() > 2 else np.nan
    loo = [linregress(np.delete(t, i), np.delete(y, i)).slope+CARRINGTON_RATE for i in range(len(t))]
    gap = g.ref_t.diff().dt.total_seconds().max()
    return dict(n=len(t), span=24*t[-1], gap=gap/3600, speed=f.slope+CARRINGTON_RATE,
                se=f.stderr, hac2=hac, rms=rms(residual), adj_corr=corr,
                dw=np.sum(np.diff(residual)**2)/np.sum(residual**2),
                lat=g.lat.mean(), lat_drift=linregress(t, g.lat).slope,
                loo_min=min(loo), loo_max=max(loo), radius_max=g.radius.max()), residual


def analyze(metadata, tracks, files, reader=read_fits):
    rows, boundary, checks, accepted, rejects = [], [], [], [], []
    for h in metadata.itertuples(index=False):
        frame_tracks = tracks[(tracks.month == h.month) & (tracks.frame == h.frame)]
        image, header = reader(files[h.month, h.frame])
        verify_header(header, h._asdict())
        checks.append(dict(month=h.month, frame=h.frame, sha256=h.sha256, quality=header['QUALITY'],
                           date_obs=header['DATE-OBS'], t_rec=header['T_REC'],
                           **{key: header[key] for key in GEOMETRY_KEYS}))
        ref_t = pd.to_datetime(header['T_OBS'].replace('_TAI', ''), format='%Y.%m.%d_%H:%M:%S')
        profile = radial_profile(image, header)
        for row in frame_tracks.itertuples():
            patch = normalized_patch(image, profile, row)
            base, status = measure(patch, .65)
            if base is None or base[0] != row.area_px:
                raise ValueError(f'Baseline mask mismatch: {row.track}, {row.frame}, {status}')
            _, _, _, x, y, mask = base
            if np.hypot(x+row.x0-row.x_px, y+row.y0-row.y_px) > .001:
                raise ValueError('Baseline center did not reproduce')
            yy, xx = np.nonzero(mask)
            rad = np.hypot((xx+row.x0+1-header['CRPIX1'])*header['CDELT1'],
                           (yy+row.y0+1-header['CRPIX2'])*header['CDELT2'])/header['RSUN_OBS']
            boundary.append(dict(track=row.track, frame=row.frame, max_component_radius=rad.max()))
            lon, lat, tx, ty, radius = coords(row.x_px, row.y_px, header)
            rows.append(dict(track=row.track, frame=row.frame, ref_t=ref_t, lon=lon, lat=lat,
                             radius=radius, area_px=row.area_px,
                             txerr=tx-row.Tx_arcsec, tyerr=ty-row.Ty_arcsec))
            for threshold in THRESHOLDS:
                result, status = measure(patch, threshold)
                if result is None:
                    rejects.append(dict(track=row.track, frame=row.frame, threshold=threshold, reason=status))
                    continue
                area, mx, my, x, y, _ = result
                for method, xx, yy in [('mask', mx, my), ('darkness', x, y)]:
                    lon, lat, _, _, radius = coords(xx+row.x0, yy+row.y0, header)
                    accepted.append(dict(track=row.track, frame=row.frame, threshold=threshold,
                                         method=method, ref_t=ref_t, lon=lon, lat=lat,
                                         radius=radius, area_px=area))
    co = pd.DataFrame(rows)
    cc = pd.DataFrame(accepted)
    co = co[co.track.isin(TRACKS)].copy().sort_values(['track', 'frame'])
    for _, g in co.groupby('track'):
        co.loc[g.index, 'residual_deg'] = statistics(g)[1]
    summary = []
    for (track, threshold, method), g in cc[cc.track.isin(TRACKS)].groupby(['track', 'threshold', 'method']):
        if len(g) < 3:
            continue
        base = cc[(cc.track == track) & (cc.threshold == .65) & (cc.method == 'darkness') & cc.frame.isin(g.frame)]
        stats, _ = statistics(g)
        baseline, _ = statistics(base)
        summary.append(dict(track=track, threshold=threshold, method=method, **stats,
                            paired_delta=stats['speed']-baseline['speed'],
                            time_pass=stats['n'] >= 7 and stats['gap'] <= 8 and stats['span'] >= 24))
    co = co.rename(columns={'ref_t': 'reference_time_TAI', 'lon': 'carrington_longitude_deg',
                            'lat': 'latitude_deg', 'radius': 'radius_fraction'})
    return (co, pd.DataFrame(summary), pd.DataFrame(checks), pd.DataFrame(boundary),
            pd.DataFrame(rejects), cc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('hmi_data'))
    parser.add_argument('--tables', type=Path, default=TABLES)
    parser.add_argument('--output', type=Path, default=Path('results_feb_mar_replay'))
    args = parser.parse_args()
    metadata = pd.read_csv(args.tables/'feb_mar_fits_verified.csv')
    tracks = pd.read_csv(args.tables/'feb_mar_provisional_tracks.csv')
    files = find_fits(args.data, metadata)
    results = analyze(metadata, tracks, files)
    args.output.mkdir(parents=True, exist_ok=False)
    names = ('spherical_coordinates', 'spherical_summary', 'fits_verified', 'boundary_check',
             'rejections', 'method_coordinates')
    for name, table in zip(names, results):
        table.to_csv(args.output/f'feb_mar_{name}.csv', index=False)
    print(results[1].query('threshold == 0.65 and method == "darkness"').to_string(index=False))


if __name__ == '__main__':
    main()
