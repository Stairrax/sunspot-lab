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
from astropy.wcs import WCS
from scipy.ndimage import find_objects, label

from core import measure_centers
from pilot_preprocessing import normalize_disk


ROOT = Path(__file__).resolve().parent
THRESHOLDS = (.60, .625, .65, .675, .70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    expected_hashes = {}
    for name in ('manifest.json', 'manifest(2).json'):
        manifest = json.loads((args.input / name).read_text(encoding='utf-8'))
        for row in manifest['frames']:
            expected_hashes[row['file'].replace('\\', '/').split('/')[-1]] = row['sha256']
    paths = sorted(args.input.glob('hmi.ic_45s.2023.01.*.fits'))
    if len(paths) != 7:
        raise ValueError(f'Expected seven frames, found {len(paths)}')
    records, checks, proposals = [], [], []
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for axis in axes.flat:
        axis.set_visible(False)
    for index, path in enumerate(paths):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_hashes[path.name]:
            raise ValueError(f'Hash mismatch: {path.name}')
        with fits.open(path) as hdus:
            hdu = next(h for h in hdus if h.data is not None and h.data.ndim == 2)
            data = np.asarray(hdu.data, dtype=np.float32)
            header = hdu.header.copy()
        if int(header['QUALITY']) != 0:
            raise ValueError('Nonzero QUALITY')
        time = datetime.fromisoformat(header['DATE-OBS'])
        hours = (time - datetime(2023, 1, 1, 0, 0, 22, 100000)).total_seconds() / 3600
        norm, allowed, _, _ = normalize_disk(data, header['CRPIX1']-1, header['CRPIX2']-1,
                                              header['RSUN_OBS']/abs(header['CDELT1']), header['RSUN_OBS']/abs(header['CDELT2']))
        predicted = np.array([2915.8634686346863, 2574.391143911439]) * (1-hours/24) + np.array([2519.4683840749412, 2570.7704918032787]) * (hours/24)
        labels, _ = label(allowed & (norm < .65))
        boxes = find_objects(labels)
        areas = np.bincount(labels.ravel())
        options = []
        for candidate, box in enumerate(boxes, 1):
            if box is None or areas[candidate] < 100:
                continue
            ys, xs = box
            yy, xx = np.nonzero(labels[box] == candidate)
            center = np.array([xx.mean()+xs.start, yy.mean()+ys.start])
            distance = np.linalg.norm(center-predicted)
            if distance <= 40:
                options.append((candidate, box, center, distance))
        if len(options) != 1:
            raise ValueError(f'{path.name}: {len(options)} candidates in search gate; manual review required')
        candidate, (ys, xs), center, distance = options[0]
        x0, x1 = max(0, xs.start-16), min(4096, xs.stop+16)
        y0, y1 = max(0, ys.start-16), min(4096, ys.stop+16)
        patch = norm[y0:y1, x0:x1]
        np.save(out / f'frame_{index+1:02d}_patch.npy', patch)
        ax, ay = np.rint(center).astype(int)
        context = norm[ay-90:ay+91, ax-90:ax+91]
        np.savez_compressed(out / f'frame_{index+1:02d}_context.npz', intensity=context, x0=ax-90, y0=ay-90)
        axis = axes.flat[index]
        axis.set_visible(True)
        axis.imshow(context, origin='lower', cmap='gray', vmin=.2, vmax=1.15,
                    extent=(ax-90.5, ax+90.5, ay-90.5, ay+90.5))
        target = labels[ay-90:ay+91, ax-90:ax+91] == candidate
        axis.contour(np.arange(ax-90, ax+91), np.arange(ay-90,ay+91), target, levels=[.5], colors='red', linewidths=.7)
        axis.set_title(f'{time:%d Jan %H:%M} UTC; id {candidate}\nArea {areas[candidate]} px', fontsize=10)
        axis.set_xlabel('Native x, pixels')
        axis.set_ylabel('Native y, pixels')
        wcs = WCS(header)
        for threshold in THRESHOLDS:
            local_labels, _ = label(patch < threshold)
            component_count = int(np.count_nonzero(np.bincount(local_labels.ravel())[1:] >= 12))
            try:
                centers, area, status = measure_centers(patch, threshold)
            except ValueError as error:
                centers, area, status = {}, None, str(error)
            for method in ('mask', 'darkness', 'ellipse'):
                point = centers.get(method)
                full = np.array(point)+(x0,y0) if point is not None else None
                world = wcs.all_pix2world([full], 0)[0] if full is not None else None
                records.append({'frame':index+1,'file':path.name,'time_utc':time.isoformat(), 'hours':hours,
                                'candidate':candidate, 'threshold':threshold, 'method':method,
                                'available':point is not None, 'status':status or 'ok', 'components_ge12':component_count,
                                'area_px':area,'x_px':float(full[0]) if full is not None else None,
                                'y_px':float(full[1]) if full is not None else None,
                                'Tx_arcsec':float(((world[0]+180)%360-180)*3600) if full is not None else None,
                                'Ty_arcsec':float(world[1]*3600) if full is not None else None})
        checks.append({'file':path.name,'sha256':digest,'time_utc':time.isoformat(),'quality':int(header['QUALITY']),
                       'shape':list(data.shape),'crop_box':[x0,x1,y0,y1]})
        proposals.append({'frame':index+1,'candidate':candidate,'mask_area_px':int(areas[candidate]),
                          'mask_x_px':float(center[0]),'mask_y_px':float(center[1]),'gate_distance_px':float(distance)})
        print(f'Frame {index+1}: candidate {candidate}, area {areas[candidate]}, gate distance {distance:.2f} px')
    fig.suptitle('Proposed seven-frame correspondence; native grid, threshold 0.65; manual review required')
    fig.tight_layout()
    fig.savefig(out / 'sequence_review.png', dpi=150)
    plt.close(fig)
    with (out / 'measurements.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out / 'input_checks.json').write_text(json.dumps(checks,indent=2))
    (out / 'proposals.json').write_text(json.dumps(proposals,indent=2))
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    summary=[]
    for threshold in THRESHOLDS:
        group=[r for r in records if r['method']=='darkness' and r['threshold']==threshold]
        shifts=[]
        for row in group:
            base=next(r for r in records if r['method']=='darkness' and r['threshold']==.65 and r['frame']==row['frame'])
            shifts.append(row['x_px']-base['x_px'] if row['available'] and base['available'] else np.nan)
        axes[0].plot([r['hours'] for r in group],shifts,'o-',label=str(threshold))
        axes[1].plot([r['hours'] for r in group],[r['area_px'] if r['available'] else np.nan for r in group],'o-',label=str(threshold))
        summary.append({'threshold':threshold,'available_darkness':sum(r['available'] for r in group),
                        'x_delta_vs065_px':[float(s) if np.isfinite(s) else None for s in shifts]})
    axes[0].set(ylabel='x center relative to threshold 0.65, px',title='Same frame, different threshold')
    axes[1].set(ylabel='Selected mask area, pixels',title='Projected threshold area; not physical area')
    for axis in axes:
        axis.set_xlabel('Hours from first frame')
        axis.legend(title='Threshold')
        axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'threshold_diagnostics.png',dpi=150)
    plt.close(fig)
    (out / 'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
