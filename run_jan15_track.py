import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import astropy.units as u
import numpy as np
import sunpy.map
from astropy.coordinates import SkyCoord
from astropy.time import Time

from core import measure_centers
from run_hmi_pilot import normalize_disk, sha256
from solar_motion import solar_coordinates, fit_rotation

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'hmi_data')
    parser.add_argument('--output', type=Path, default=ROOT / 'results_jan15_track')
    args = parser.parse_args()
    seeds = json.loads((ROOT / 'jan15_track_seeds.json').read_text())
    wanted = {s['sha256'] for s in seeds}
    files = {}
    for path in args.data.rglob('*'):
        if path.is_file() and (path.name.endswith('.fits') or path.name.endswith('.fits.gz')):
            digest = sha256(path)
            if digest in wanted:
                files[digest] = path
    if wanted - files.keys():
        raise ValueError(f'Missing {len(wanted - files.keys())} required FITS checksums')
    out = args.output / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    rows, rejected, checks = [], [], []
    for index, seed in enumerate(seeds):
        print(f'Frame {index + 1}/{len(seeds)}', flush=True)
        solar_map = sunpy.map.Map(str(files[seed['sha256']]))
        if int(solar_map.meta.get('quality', -1)) != 0:
            raise ValueError('QUALITY is not zero')
        if abs((solar_map.date.utc - Time(seed['time_utc'])).to_value(u.s)) > .01:
            raise ValueError('Unexpected observation time')
        center = solar_map.world_to_pixel(SkyCoord(0*u.arcsec, 0*u.arcsec, frame=solar_map.coordinate_frame))
        rx = solar_map.rsun_obs.to_value(u.arcsec) / abs(solar_map.scale.axis1.to_value(u.arcsec/u.pix))
        ry = solar_map.rsun_obs.to_value(u.arcsec) / abs(solar_map.scale.axis2.to_value(u.arcsec/u.pix))
        norm, allowed, _, _ = normalize_disk(np.asarray(solar_map.data, dtype=np.float32), center.x.value, center.y.value, rx, ry)
        x0,y0,x1,y1 = seed['box']
        patch = norm[y0:y1,x0:x1]
        baseline, _, _ = measure_centers(patch, .65)
        restored = np.array(baseline['darkness']) + [x0,y0]
        discrepancy = float(np.linalg.norm(restored - seed['expected_darkness']))
        if discrepancy > .001:
            raise ValueError(f'Recomputed baseline center differs by {discrepancy} px')
        checks.append(dict(frame=index+1,sha256=seed['sha256'],center_reproduction_error_px=discrepancy,reference_time=solar_map.reference_date.utc.isot))
        for threshold in [.60,.625,.65,.675,.70]:
            try:
                centers, area, reason = measure_centers(patch, threshold)
            except ValueError as error:
                rejected.append(dict(frame=index+1,threshold=threshold,method='all',reason=str(error)))
                continue
            if reason:
                rejected.append(dict(frame=index+1,threshold=threshold,method='ellipse',reason=reason))
            for method,(x,y) in centers.items():
                x,y = x+x0,y+y0
                radius = float(np.hypot((x-center.x.value)/rx,(y-center.y.value)/ry))
                if radius >= .60:
                    raise ValueError('Center outside allowed radial range')
                lon,lat,error = solar_coordinates(solar_map,x,y)
                rows.append(dict(frame=index+1,time_utc=solar_map.date.utc.isot,reference_time=solar_map.reference_date.utc.isot,threshold=threshold,method=method,x_px=x,y_px=y,area_px=area,radius_fraction=radius,carrington_longitude_deg=lon,latitude_deg=lat,roundtrip_error_px=error))
    summary, loo = [], []
    for threshold in [.60,.625,.65,.675,.70]:
        for method in ['mask','darkness','ellipse']:
            selected=[r for r in rows if r['threshold']==threshold and r['method']==method]
            if len(selected)!=len(seeds):
                continue
            times=Time([r['reference_time'] for r in selected])
            days=(times-times[0]).to_value(u.day)
            lon=np.array([r['carrington_longitude_deg'] for r in selected])
            lat=np.array([r['latitude_deg'] for r in selected])
            fit=fit_rotation(days,lon)
            drift=float(np.polyfit(days,lat,1)[0])
            summary.append(dict(threshold=threshold,method=method,n=len(selected),sidereal_deg_day=fit['sidereal_deg_day'],formal_se_deg_day=fit['formal_se_deg_day'],residual_rms_deg=fit['residual_rms_deg'],mean_latitude_deg=float(lat.mean()),latitude_drift_deg_day=drift))
            for omitted in range(len(selected)):
                keep=np.arange(len(selected))!=omitted
                reduced=fit_rotation(days[keep],lon[keep])
                loo.append(dict(threshold=threshold,method=method,omitted_frame=omitted+1,sidereal_deg_day=reduced['sidereal_deg_day']))
    write_csv(out/'coordinates.csv',rows)
    write_csv(out/'summary.csv',summary)
    write_csv(out/'leave_one_out.csv',loo)
    write_csv(out/'rejections.csv',rejected)
    import importlib.metadata
    protocol=dict(checks=checks,versions={name:importlib.metadata.version(name) for name in ['numpy','scipy','astropy','sunpy','scikit-image']},source_sha256={name:sha256(ROOT/name) for name in ['run_jan15_track.py','jan15_track_seeds.json','core.py','solar_motion.py','run_hmi_pilot.py']},note='Fixed manually reviewed boxes; strict single-component segmentation. Only complete 13-frame groups fitted. Formal regression errors exclude systematics.')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('Rejections:',len(rejected))
    print('Results:',out)


if __name__ == '__main__':
    main()
