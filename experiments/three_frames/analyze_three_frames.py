import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import label

from core import measure_centers
from pilot_preprocessing import normalize_disk


ROOT = Path(__file__).resolve().parent
TARGETS = [('2023.01.01_00_01_30', '36'), ('2023.01.01_12_01_30', '33'), ('2023.01.02_00_01_30', '32')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    output = ROOT / 'results'
    output.mkdir(exist_ok=True)
    source_rows = []
    for path in sorted(args.input.glob('candidates*.csv')):
        source_rows.extend(csv.DictReader(path.open(encoding='utf-8-sig')))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    records, manifest = [], []
    for index, (tag, candidate) in enumerate(TARGETS):
        path = next(args.input.glob(f'*{tag}*.fits'))
        row = next(r for r in source_rows if tag in r['file'] and r['candidate'] == candidate)
        with fits.open(path) as hdus:
            hdu = next(h for h in hdus if h.data is not None and h.data.ndim == 2)
            data = np.asarray(hdu.data, dtype=np.float32)
            header = hdu.header.copy()
        if int(header['QUALITY']) != 0:
            raise ValueError('Nonzero QUALITY')
        if header['CRVAL1'] != 0 or header['CRVAL2'] != 0:
            raise ValueError('This pilot requires zero WCS reference longitude/latitude')
        cx, cy = header['CRPIX1'] - 1, header['CRPIX2'] - 1
        norm, _, _, _ = normalize_disk(data, cx, cy, header['RSUN_OBS'] / abs(header['CDELT1']), header['RSUN_OBS'] / abs(header['CDELT2']))
        x0, x1, y0, y1 = [int(row[k]) for k in ('x0', 'x1', 'y0', 'y1')]
        patch = norm[y0:y1, x0:x1]
        centers, area, reason = measure_centers(patch, .65)
        for method in ('mask', 'darkness'):
            calculated = np.array(centers[method]) + (x0, y0)
            expected = np.array([float(row[f'{method}_x_px']), float(row[f'{method}_y_px'])])
            if not np.allclose(calculated, expected, atol=1e-6, rtol=0):
                raise ValueError(f'Normalization/measurement mismatch {path.name}, {method}')
        px, py = float(row['mask_x_px']), float(row['mask_y_px'])
        ax, ay = round(px), round(py)
        context = norm[ay-100:ay+101, ax-100:ax+101]
        np.savez_compressed(output / f'frame_{index+1:02d}_context.npz', intensity=context, x0=ax-100, y0=ay-100)
        axes[0,index].imshow(context, origin='lower', cmap='gray', vmin=.2, vmax=1.15,
                              extent=(ax-100.5, ax+100.5, ay-100.5, ay+100.5))
        axes[0,index].plot(px, py, '+', color='cyan', markersize=12)
        axes[0,index].set_title(f'{row["time_utc"][:16]} UTC\nCandidate {candidate}; native orientation')
        axes[0,index].set_xlabel('Native x, pixels')
        axes[1,index].imshow(patch, origin='lower', cmap='gray', vmin=.2, vmax=1.15)
        labels, _ = label(patch < .65)
        ids = np.flatnonzero(np.bincount(labels.ravel())[1:] >= 12) + 1
        assert len(ids) == 1
        mask = labels == ids[0]
        axes[1,index].contour(mask, levels=[.5], colors='red', linewidths=1)
        for method, point in centers.items():
            axes[1,index].plot(*point, '+' if method == 'mask' else 'x', label=method)
        axes[1,index].set_title(f'Area {area} px; {reason or "ok"}')
        axes[1,index].legend(fontsize=8)
        axes[1,index].set_xlabel('Local x, pixels')
        wcs = WCS(header)
        for threshold in (.60, .625, .65, .675, .70):
            try:
                current, current_area, status = measure_centers(patch, threshold)
            except ValueError as error:
                current, current_area, status = {}, None, str(error)
            for method in ('mask', 'darkness', 'ellipse'):
                point = current.get(method)
                full = np.array(point) + (x0,y0) if point is not None else None
                world = wcs.all_pix2world([full], 0)[0] if full is not None else None
                tx = ((world[0] + 180) % 360 - 180) * 3600 if world is not None else None
                ty = world[1] * 3600 if world is not None else None
                if threshold == .65 and full is not None:
                    assert abs(tx-float(row[f'{method}_Tx_arcsec'])) < 1e-5
                    assert abs(ty-float(row[f'{method}_Ty_arcsec'])) < 1e-5
                delta = np.array(point)-centers[method] if point is not None and method in centers else None
                records.append({'frame':index+1,'time_utc':row['time_utc'],'candidate':candidate,'threshold':threshold,
                                'method':method,'status':status or 'ok','available':point is not None,'area_px':current_area,
                                'x_px':float(full[0]) if full is not None else None,'y_px':float(full[1]) if full is not None else None,
                                'Tx_arcsec':tx,'Ty_arcsec':ty,'delta_x_vs065_px':float(delta[0]) if delta is not None else None,
                                'delta_y_vs065_px':float(delta[1]) if delta is not None else None})
        manifest.append({'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'time_utc':row['time_utc'],'candidate':candidate,'quality':int(header['QUALITY']),
                         'header':{k:header[k] for k in ('DATE-OBS','T_OBS','CRPIX1','CRPIX2','CDELT1','CDELT2','CROTA2','RSUN_OBS')},
                         'original_box': [x0,x1,y0,y1]})
    for axis in axes[:,0]:
        axis.set_ylabel('y, pixels')
    fig.suptitle('Provisional correspondence 36 → 33 → 32; morphology review, not a rotation measurement')
    fig.tight_layout()
    fig.savefig(output / 'three_frame_review.png', dpi=150)
    plt.close(fig)
    with (output / 'measurements.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / 'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Saved {len(records)} measurements to {output}')


if __name__ == '__main__':
    main()
