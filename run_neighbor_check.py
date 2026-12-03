import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.ndimage import label

from component_centers import measure_component
from core import measure_centers
from run_hmi_pilot import normalize_disk


ROOT = Path(__file__).resolve().parent
THRESHOLDS = (.60, .625, .65, .675, .70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=ROOT / 'hmi_data')
    parser.add_argument('--output', type=Path, default=ROOT / 'results_neighbor_check')
    args = parser.parse_args()
    out = args.output / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    seeds = json.loads((ROOT / 'neighbor_seeds.json').read_text())
    records = []
    fig, axes = plt.subplots(2, 4, figsize=(16,8))
    for ax in axes.flat:
        ax.set_visible(False)
    for index, config in enumerate(seeds):
        paths = list(args.input.rglob(config['file']))
        if len(paths) != 1:
            raise ValueError(f'Expected exactly one file: {config["file"]}')
        path = paths[0]
        if hashlib.sha256(path.read_bytes()).hexdigest() != config['sha256']:
            raise ValueError(f'File hash mismatch: {path.name}')
        with fits.open(path) as hdus:
            hdu = next(h for h in hdus if h.data is not None and h.data.ndim == 2)
            data = np.asarray(hdu.data, dtype=np.float32)
            header = hdu.header.copy()
        if int(header['QUALITY']) != 0:
            raise ValueError('Nonzero QUALITY')
        norm, _, _, _ = normalize_disk(data, header['CRPIX1']-1, header['CRPIX2']-1,
                                       header['RSUN_OBS']/abs(header['CDELT1']), header['RSUN_OBS']/abs(header['CDELT2']))
        sx, sy = config['seed_x'], config['seed_y']
        labels, _ = label(norm < .65)
        component = int(labels[sy,sx])
        if component == 0:
            raise ValueError('Baseline seed is on background')
        yy, xx = np.nonzero(labels == component)
        x0,x1,y0,y1 = int(xx.min()-16),int(xx.max()+17),int(yy.min()-16),int(yy.max()+17)
        patch = norm[y0:y1,x0:x1]
        seed = (sx-x0,sy-y0)
        base_mask = labels[y0:y1,x0:x1] == component
        baseline, _, _ = measure_component(patch,seed)
        ax = axes.flat[index]
        ax.set_visible(True)
        ax.imshow(patch,origin='lower',cmap='gray',vmin=.2,vmax=1.15)
        ax.contour(base_mask,levels=[.5],colors='red',linewidths=.8)
        ax.plot(*seed,'+',color='cyan',label='Fixed seed')
        ax.set_title(header['DATE-OBS'][:16]+' UTC',fontsize=10)
        ax.set_xlabel('Local x, px')
        ax.set_ylabel('Local y, px')
        for threshold in THRESHOLDS:
            current_labels, _ = label(patch < threshold)
            selected = current_labels[seed[1],seed[0]]
            current_mask = current_labels == selected if selected else np.zeros_like(base_mask)
            iou = np.count_nonzero(current_mask & base_mask) / np.count_nonzero(current_mask | base_mask)
            try:
                old, _, old_reason = measure_centers(patch,threshold)
            except ValueError as error:
                old, old_reason = {},str(error)
            try:
                centers, area, info = measure_component(patch,seed,threshold)
                reason = info['ellipse_status']
                neighbors = info['neighbor_areas_px']
            except ValueError as error:
                centers,area,reason,neighbors = {},None,str(error),[]
            for method in ('mask','darkness','ellipse'):
                delta = np.array(centers[method])-baseline[method] if method in centers and method in baseline else None
                if method in old and method in centers:
                    assert np.allclose(old[method],centers[method],atol=1e-12,rtol=0)
                records.append(dict(frame=index+1,time_utc=header['DATE-OBS'],threshold=threshold,method=method,
                                    old_available=method in old,new_available=method in centers,old_status=old_reason or 'ok',
                                    new_status=reason or 'ok',area_px=area,neighbor_areas=json.dumps(neighbors),iou_vs065=iou,
                                    seed_x=seed[0],seed_y=seed[1],crop_x0=x0,crop_y0=y0,
                                    local_x=centers[method][0] if method in centers else None,
                                    local_y=centers[method][1] if method in centers else None,
                                    delta_norm_px=float(np.linalg.norm(delta)) if delta is not None else None))
    fig.suptitle('Second region: fixed seeds, original threshold rules; not an independent time series')
    fig.tight_layout()
    fig.savefig(out/'neighbor_review.png',dpi=150)
    plt.close(fig)
    with (out/'measurements.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary=[]
    for threshold in THRESHOLDS:
        for method in ('mask','darkness','ellipse'):
            group=[r for r in records if r['threshold']==threshold and r['method']==method]
            deltas=[r['delta_norm_px'] for r in group if r['delta_norm_px'] is not None]
            summary.append(dict(threshold=threshold,method=method,old_available=sum(r['old_available'] for r in group),
                                new_available=sum(r['new_available'] for r in group),paired=len(deltas),
                                median_delta_px=float(np.median(deltas)) if deltas else None,
                                max_delta_px=max(deltas) if deltas else None))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'seeds.json').write_text(json.dumps(seeds,indent=2))
    print(json.dumps(summary,indent=2))
    print(out)


if __name__ == '__main__':
    main()
