import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import shift

from core import measure_centers


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'input'
OUT = ROOT / 'results'
METHODS = ('mask', 'darkness', 'ellipse')


def main():
    OUT.mkdir(exist_ok=True)
    source_rows = []
    for path in sorted(DATA.glob('candidates*.csv')):
        with path.open(encoding='utf-8-sig') as stream:
            source_rows.extend(csv.DictReader(stream))
    cases = []
    for dx in (-2., 0., 2.):
        for dy in (-2., 0., 2.):
            cases.append(('integer', 0, dx, dy))
    for order in (1, 3):
        for dx in (-.75, -.5, -.25, 0., .25, .5, .75):
            for dy in (-.75, -.5, -.25, 0., .25, .5, .75):
                if dx or dy:
                    cases.append(('fractional', order, dx, dy))
    records, mapping = [], []
    for path in sorted(DATA.glob('candidate_*normalized*.npy')):
        patch = np.load(path, allow_pickle=False)
        baseline, area, reason = measure_centers(patch, .65)
        matches = []
        for row in source_rows:
            if not row['mask_x_px'] or int(row['area_mask_px']) != area:
                continue
            expected = (float(row['mask_x_px']) - int(row['x0']), float(row['mask_y_px']) - int(row['y0']))
            shape = (int(row['y1']) - int(row['y0']), int(row['x1']) - int(row['x0']))
            if shape == patch.shape and np.allclose(baseline['mask'], expected, atol=1e-8, rtol=0):
                matches.append(row)
        if len(matches) != 1:
            raise ValueError(f'Ambiguous source mapping: {path.name}, {len(matches)} matches')
        source = matches[0]
        if reason != ('' if source['status'] == 'ok' else source['status']):
            raise ValueError(f'Baseline status mismatch: {path.name}')
        for method, point in baseline.items():
            expected = (float(source[f'{method}_x_px']) - int(source['x0']), float(source[f'{method}_y_px']) - int(source['y0']))
            if not np.allclose(point, expected, atol=1e-7, rtol=0):
                raise ValueError(f'Baseline center mismatch: {path.name}, {method}')
        mapping.append({'file': path.name, 'time_utc': source['time_utc'], 'candidate': source['candidate'],
                        'area_px': area, 'baseline_status': reason or 'ok',
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        for kind, order, dx, dy in cases:
            moved = shift(patch, (dy, dx), order=order, mode='constant', cval=1., prefilter=order > 1)
            try:
                centers, moved_area, status = measure_centers(moved, .65)
            except (ValueError, np.linalg.LinAlgError) as error:
                centers, moved_area, status = {}, None, str(error)
            for method in METHODS:
                record = {'file': path.name, 'time_utc': source['time_utc'], 'candidate': source['candidate'],
                          'kind': kind, 'order': order, 'dx': dx, 'dy': dy, 'method': method,
                          'baseline_available': method in baseline, 'shifted_available': method in centers,
                          'status': status or 'ok', 'shifted_area_px': moved_area,
                          'error_x_px': '', 'error_y_px': '', 'error_norm_px': ''}
                if method in baseline and method in centers:
                    error = np.array(centers[method]) - baseline[method] - (dx, dy)
                    record.update(error_x_px=float(error[0]), error_y_px=float(error[1]), error_norm_px=float(np.linalg.norm(error)))
                records.append(record)
    with (OUT / 'measurements.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (OUT / 'mapping.json').write_text(json.dumps(mapping, indent=2), encoding='utf-8')
    summary = []
    for kind, order in [('integer', 0), ('fractional', 1), ('fractional', 3)]:
        for method in METHODS:
            group = [r for r in records if r['kind'] == kind and r['order'] == order and r['method'] == method]
            eligible = [r for r in group if r['baseline_available']]
            paired = [r for r in eligible if r['shifted_available']]
            errors = np.array([r['error_norm_px'] for r in paired])
            summary.append({'kind': kind, 'order': order, 'method': method, 'attempts': len(group),
                            'baseline_eligible': len(eligible), 'shifted_available_all': sum(r['shifted_available'] for r in group),
                            'paired_available': len(paired), 'paired_failures': len(eligible)-len(paired),
                            'median_error_px': float(np.median(errors)), 'max_error_px': float(errors.max()),
                            'rms_vector_error_px': float(np.sqrt(np.mean(errors**2)))})
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Mapped {len(mapping)} patches. No independent statistical sample is implied.')


if __name__ == '__main__':
    main()
