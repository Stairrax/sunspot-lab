import argparse
import csv
import hashlib
import importlib.metadata
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sunpy.map
from scipy.ndimage import label

from component_centers import measure_component
from run_hmi_pilot import normalize_disk
from solar_motion import solar_coordinates, fit_rotation


ROOT = Path(__file__).resolve().parent
THRESHOLDS = (.60, .625, .65, .675, .70)
METHODS = ('mask', 'darkness', 'ellipse')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, nargs='+', default=[ROOT / 'hmi_data'])
    parser.add_argument('--output', type=Path, default=ROOT / 'results_jan08_track')
    args = parser.parse_args()
    out = args.output / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    configs = json.loads((ROOT / 'jan08_track_seeds.json').read_text())
    rows, checks = [], []
    start = None
    fig, axes = plt.subplots(2, 4, figsize=(16,8))
    axes = axes.ravel()
    axes[-1].set_visible(False)
    for number, config in enumerate(configs, 1):
        paths = {p.resolve() for directory in args.input for p in directory.rglob(config['file'])}
        if len(paths) != 1:
            raise ValueError(f'Expected exactly one file: {config["file"]}')
        path = paths.pop()
        if hashlib.sha256(path.read_bytes()).hexdigest() != config['sha256']:
            raise ValueError('Input hash mismatch')
        solar_map = sunpy.map.Map(path)
        h = solar_map.meta
        if int(h['quality']) != 0:
            raise ValueError('Nonzero QUALITY')
        time = solar_map.reference_date
        if start is None:
            start = time
        days = float((time - start).to_value('day'))
        norm, _, _, _ = normalize_disk(np.asarray(solar_map.data, dtype=np.float32),h['crpix1']-1,h['crpix2']-1,
                                       h['rsun_obs']/abs(h['cdelt1']),h['rsun_obs']/abs(h['cdelt2']))
        labels, _ = label(norm < .65)
        sx, sy = config['seed_x'], config['seed_y']
        component = labels[sy,sx]
        if component == 0:
            raise ValueError('Baseline seed is on background')
        yy, xx = np.nonzero(labels == component)
        x0,x1 = max(0,int(xx.min())-16),min(norm.shape[1],int(xx.max())+17)
        y0,y1 = max(0,int(yy.min())-16),min(norm.shape[0],int(yy.max())+17)
        patch = norm[y0:y1,x0:x1]
        base_labels = labels[y0:y1,x0:x1]
        base_mask = base_labels == component
        ax = axes[number-1]
        ax.imshow(patch,origin='lower',cmap='gray',vmin=.2,vmax=1.15)
        ax.contour(base_mask,levels=[.5],colors='red',linewidths=.8)
        ax.set_title(f'{time.utc.isot[:16]} UTC\ncandidate {config["candidate"]}')
        checks.append(dict(file=config['file'],sha256=config['sha256'],quality=int(h['quality']),
                           date_obs_utc=solar_map.date.utc.isot,reference_time_utc=time.utc.isot))
        for threshold in THRESHOLDS:
            local_labels, _ = label(patch < threshold)
            target = local_labels[sy-y0,sx-x0]
            selected = local_labels == target if target else np.zeros_like(base_mask)
            overlap = np.bincount(base_labels[selected].ravel())
            merged = int(np.count_nonzero(overlap[1:] >= 12)) > 1
            split_labels = local_labels[base_mask]
            split_counts = np.bincount(split_labels)
            split = int(np.count_nonzero(split_counts[1:] >= 12)) > 1
            iou = np.count_nonzero(base_mask & selected) / np.count_nonzero(base_mask | selected)
            try:
                centers, area, info = measure_component(patch,(sx-x0,sy-y0),threshold)
                status = info['ellipse_status'] or 'ok'
            except ValueError as error:
                centers,area,info,status = {},None,{},str(error)
            for method in METHODS:
                row = dict(frame=number,candidate=config['candidate'],time_utc=time.utc.isot,days=days,
                           threshold=threshold,method=method,available=method in centers,area_px=area,
                           status='ok' if method in centers else status,
                           merged_baseline_components=merged,split_baseline_component=split,iou_vs065=iou,
                           neighbor_areas=json.dumps(info.get('neighbor_areas_px',[])),
                           x_px=None,y_px=None,carrington_lon_deg=None,latitude_deg=None,round_trip_error_px=None)
                if method in centers:
                    x,y = centers[method]
                    x,y = x+x0,y+y0
                    lon,lat,error = solar_coordinates(solar_map,x,y)
                    row.update(x_px=x,y_px=y,carrington_lon_deg=lon,latitude_deg=lat,round_trip_error_px=error)
                    if threshold == .65:
                        ax.plot(x-x0,y-y0,'+',label=method)
                rows.append(row)
        ax.legend(fontsize=7)
        print(f'Frames: {number}/7',flush=True)
    fig.suptitle('Visually associated dark region; threshold 0.65; identity is not independently established')
    fig.tight_layout()
    fig.savefig(out/'track_review.png',dpi=140)
    plt.close(fig)
    summary=[]
    for threshold in THRESHOLDS:
        for method in METHODS:
            group=[r for r in rows if r['threshold']==threshold and r['method']==method and r['available']]
            baseline=[r for r in rows if r['threshold']==.65 and r['method']==method and r['available']]
            if len(group)<3:
                continue
            days=[r['days'] for r in group]
            rotation=fit_rotation(days,[r['carrington_lon_deg'] for r in group])
            latitude=fit_rotation(days,[r['latitude_deg'] for r in group])
            common_frames={r['frame'] for r in group}&{r['frame'] for r in baseline}
            common=[r for r in group if r['frame'] in common_frames]
            reference=[r for r in baseline if r['frame'] in common_frames]
            delta=None
            if len(common)>=3:
                a=fit_rotation([r['days'] for r in common],[r['carrington_lon_deg'] for r in common])
                b=fit_rotation([r['days'] for r in reference],[r['carrington_lon_deg'] for r in reference])
                delta=a['sidereal_deg_day']-b['sidereal_deg_day']
            summary.append(dict(threshold=threshold,method=method,n=len(group),n_common=len(common),
                                sidereal_deg_day=rotation['sidereal_deg_day'],formal_se_deg_day=rotation['formal_se_deg_day'],
                                latitude_drift_deg_day=latitude['carrington_drift_deg_day'],
                                latitude_formal_se_deg_day=latitude['formal_se_deg_day'],
                                delta_vs065_common_deg_day=delta,
                                frames_with_merge=sum(r['merged_baseline_components'] for r in group),
                                frames_with_split=sum(r['split_baseline_component'] for r in group)))
    write_csv(out/'coordinates.csv',rows)
    write_csv(out/'summary.csv',summary)
    (out/'input_checks.json').write_text(json.dumps(checks,indent=2))
    (out/'seeds.json').write_text(json.dumps(configs,indent=2))
    provenance=dict(packages={name:importlib.metadata.version(name) for name in ('numpy','scipy','astropy','sunpy','scikit-image')},
                    source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                        ('run_jan08_track.py','jan08_track_seeds.json','solar_motion.py','component_centers.py','core.py','run_hmi_pilot.py')})
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    for row in summary:
        if row['threshold']==.65:
            print(row)
    print(out)


if __name__ == '__main__':
    main()
