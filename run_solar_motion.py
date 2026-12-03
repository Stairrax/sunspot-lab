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


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=ROOT / 'hmi_data')
    parser.add_argument('--output', type=Path, default=ROOT / 'results_solar_motion')
    args = parser.parse_args()
    out = args.output / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    configs = json.loads((ROOT / 'coordinate_seeds.json').read_text())
    rows, rejected, checks = [], [], []
    start = None
    for number, config in enumerate(configs, 1):
        paths = list(args.input.rglob(config['file']))
        if len(paths) != 1:
            raise ValueError(f'Expected exactly one file: {config["file"]}')
        if hashlib.sha256(paths[0].read_bytes()).hexdigest() != config['sha256']:
            raise ValueError('Input hash mismatch')
        solar_map = sunpy.map.Map(paths[0])
        header = solar_map.meta
        if int(header['quality']) != 0:
            raise ValueError('Nonzero QUALITY')
        time = solar_map.reference_date
        if start is None:
            start = time
        days = float((time - start).to_value('day'))
        norm, _, _, _ = normalize_disk(np.asarray(solar_map.data, dtype=np.float32),
            header['crpix1']-1, header['crpix2']-1,
            header['rsun_obs']/abs(header['cdelt1']), header['rsun_obs']/abs(header['cdelt2']))
        labels, _ = label(norm < .65)
        center_lon, center_lat, _ = solar_coordinates(solar_map, header['crpix1']-1, header['crpix2']-1)
        lon_error = float((center_lon-header['crln_obs']+180) % 360-180)
        lat_error = float(center_lat-header['crlt_obs'])
        if max(abs(lon_error), abs(lat_error)) > 1e-6:
            raise ValueError('Disk-center geometry check failed')
        checks.append(dict(file=config['file'],sha256=config['sha256'],date_obs_utc=solar_map.date.utc.isot,
                           reference_time_utc=time.utc.isot,reference_scale=time.scale,
                           disk_center_lon_error_deg=lon_error,disk_center_lat_error_deg=lat_error))
        for region, (sx, sy) in config['regions'].items():
            component = labels[sy,sx]
            if component == 0:
                raise ValueError('Seed is on background')
            yy, xx = np.nonzero(labels == component)
            x0,x1 = max(0,int(xx.min()-16)), min(norm.shape[1],int(xx.max()+17))
            y0,y1 = max(0,int(yy.min()-16)), min(norm.shape[0],int(yy.max()+17))
            patch = norm[y0:y1,x0:x1]
            for threshold in THRESHOLDS:
                try:
                    centers, area, info = measure_component(patch,(sx-x0,sy-y0),threshold)
                except ValueError as error:
                    rejected.append(dict(frame=number,region=region,threshold=threshold,reason=str(error)))
                    continue
                selected_labels, _ = label(patch < threshold)
                selected_mask = selected_labels == selected_labels[sy-y0,sx-x0]
                baseline_labels = labels[y0:y1,x0:x1]
                baseline_mask = baseline_labels == component
                overlap = np.bincount(baseline_labels[selected_mask].ravel())
                merged = int(np.count_nonzero(overlap[1:] >= 12)) > 1
                iou = np.count_nonzero(selected_mask & baseline_mask) / np.count_nonzero(selected_mask | baseline_mask)
                for method in ('mask','darkness'):
                    x,y = centers[method]
                    x,y = x+x0,y+y0
                    longitude, latitude, error = solar_coordinates(solar_map,x,y)
                    rows.append(dict(frame=number,region=region,threshold=threshold,method=method,
                                     days=days,time_utc=time.utc.isot,x_px=x,y_px=y,
                                     carrington_lon_deg=longitude,latitude_deg=latitude,area_px=area,
                                     neighbors=json.dumps(info['neighbor_areas_px']),merged_baseline_components=merged,
                                     iou_vs065=iou,round_trip_error_px=error))
        print(f'Frames: {number}/{len(configs)}',flush=True)
    summaries=[]
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for column,region in enumerate(('first','neighbor')):
        for threshold in THRESHOLDS:
            for method in ('mask','darkness'):
                group=[r for r in rows if r['region']==region and r['threshold']==threshold and r['method']==method]
                if len(group) < 3:
                    continue
                result=fit_rotation([r['days'] for r in group],[r['carrington_lon_deg'] for r in group])
                baseline_group=[r for r in rows if r['region']==region and r['threshold']==.65 and r['method']==method]
                common_frames={r['frame'] for r in group} & {r['frame'] for r in baseline_group}
                common=[r for r in group if r['frame'] in common_frames]
                reference=[r for r in baseline_group if r['frame'] in common_frames]
                common_result=fit_rotation([r['days'] for r in common],[r['carrington_lon_deg'] for r in common])
                reference_result=fit_rotation([r['days'] for r in reference],[r['carrington_lon_deg'] for r in reference])
                summaries.append(dict(region=region,threshold=threshold,method=method,n=len(group),n_common=len(common),
                                      delta_vs065_common_deg_day=common_result['sidereal_deg_day']-reference_result['sidereal_deg_day'],
                                      frames_with_baseline_merge=sum(r['merged_baseline_components'] for r in group),
                                      latitude_mean_deg=float(np.mean([r['latitude_deg'] for r in group])),
                                      **{k:v for k,v in result.items() if not isinstance(v,list)}))
                if threshold == .65:
                    days=[r['days'] for r in group]
                    axes[0,column].plot(days,result['longitude_unwrapped'],'o-',label=method)
                    residual=np.array(result['longitude_unwrapped'])-result['prediction']
                    axes[1,column].plot(days,residual,'o-',label=method)
        axes[0,column].set_title(region+' region; threshold 0.65')
        axes[0,column].set_ylabel('Carrington longitude, deg')
        axes[1,column].set_ylabel('Linear-fit residual, deg')
        for ax in axes[:,column]:
            ax.set_xlabel('Days since first reference time')
            ax.grid(alpha=.3)
            ax.legend()
    fig.suptitle('One-day motion of selected dark regions; morphology remains a source of error')
    fig.tight_layout()
    fig.savefig(out/'solar_motion.png',dpi=150)
    plt.close(fig)
    write_csv(out/'coordinates.csv',rows)
    write_csv(out/'rotation_summary.csv',summaries)
    (out/'rejected.json').write_text(json.dumps(rejected,indent=2))
    (out/'input_checks.json').write_text(json.dumps(checks,indent=2))
    provenance=dict(packages={name:importlib.metadata.version(name) for name in ('numpy','scipy','astropy','sunpy','scikit-image')},
                    source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                        ('solar_motion.py','run_solar_motion.py','coordinate_seeds.json','component_centers.py','core.py','run_hmi_pilot.py')})
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    for row in summaries:
        if row['threshold']==.65:
            print(f'{row["region"]} {row["method"]}: {row["sidereal_deg_day"]:.6f} deg/day; formal SE {row["formal_se_deg_day"]:.6f}')
    print('Formal SE does not include segmentation, evolution, or tracking errors.')
    print(out)


if __name__ == '__main__':
    main()
