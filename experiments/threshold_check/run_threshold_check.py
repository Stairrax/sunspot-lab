import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label

from core import measure_centers


ROOT = Path(__file__).resolve().parent
THRESHOLDS = (.55, .60, .625, .65, .675, .70, .75)
METHODS = ('mask', 'darkness', 'ellipse')


def components(patch, threshold):
    labels, _ = label(patch < threshold)
    areas = np.bincount(labels.ravel())
    indices = np.flatnonzero(areas[1:] >= 12) + 1
    return labels, indices


def main():
    output = ROOT / 'results'
    output.mkdir(exist_ok=True)
    source_rows = []
    for path in sorted((ROOT / 'input').glob('candidates*.csv')):
        source_rows.extend(csv.DictReader(path.open(encoding='utf-8-sig')))
    records, mapping = [], []
    for path in sorted((ROOT / 'input').glob('candidate_*normalized*.npy')):
        patch = np.load(path, allow_pickle=False)
        base_centers, base_area, base_reason = measure_centers(patch, .65)
        labels, indices = components(patch, .65)
        assert len(indices) == 1
        base_mask = labels == indices[0]
        matches = []
        for row in source_rows:
            if not row['mask_x_px'] or int(row['area_mask_px']) != base_area:
                continue
            expected = (float(row['mask_x_px']) - int(row['x0']), float(row['mask_y_px']) - int(row['y0']))
            shape = (int(row['y1']) - int(row['y0']), int(row['x1']) - int(row['x0']))
            if shape == patch.shape and np.allclose(base_centers['mask'], expected, atol=1e-8, rtol=0):
                matches.append(row)
        if len(matches) != 1:
            raise ValueError(f'Cannot map {path.name} to a unique observation')
        source = matches[0]
        mapping.append({'file': path.name, 'time_utc': source['time_utc'], 'candidate': source['candidate'],
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        for threshold in THRESHOLDS:
            labels, indices = components(patch, threshold)
            mask = labels == indices[0] if len(indices) == 1 else None
            overlap = int(np.count_nonzero(mask & base_mask)) if mask is not None else 0
            iou = float(overlap / np.count_nonzero(mask | base_mask)) if mask is not None else None
            try:
                centers, area, reason = measure_centers(patch, threshold)
            except (ValueError, np.linalg.LinAlgError) as error:
                centers, area, reason = {}, None, str(error)
            for method in METHODS:
                base = base_centers.get(method)
                current = centers.get(method)
                eligible = base is not None and current is not None and overlap > 0
                delta = np.array(current) - base if eligible else None
                records.append({'file': path.name, 'time_utc': source['time_utc'], 'candidate': source['candidate'],
                                'threshold': threshold, 'method': method, 'components_ge12': len(indices),
                                'baseline_area_px': base_area, 'area_px': area, 'status': reason or 'ok',
                                'baseline_available': base is not None, 'available': current is not None,
                                'overlap_baseline_px': overlap, 'iou': iou, 'paired': eligible,
                                'center_x_px': current[0] if current else None,
                                'center_y_px': current[1] if current else None,
                                'delta_x_px': float(delta[0]) if eligible else None,
                                'delta_y_px': float(delta[1]) if eligible else None,
                                'delta_norm_px': float(np.linalg.norm(delta)) if eligible else None})
    with (output / 'measurements.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = []
    for threshold in THRESHOLDS:
        for method in METHODS:
            group = [r for r in records if r['threshold'] == threshold and r['method'] == method]
            deltas = [r['delta_norm_px'] for r in group if r['paired']]
            summary.append({'threshold': threshold, 'method': method, 'attempts': len(group),
                            'available': sum(r['available'] for r in group), 'paired': len(deltas),
                            'median_delta_px': float(np.median(deltas)) if deltas else None,
                            'max_delta_px': max(deltas) if deltas else None})
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (output / 'mapping.json').write_text(json.dumps(mapping, indent=2), encoding='utf-8')
    versions = {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-image', 'matplotlib')}
    versions.update(core_sha256=hashlib.sha256((ROOT / 'core.py').read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output / 'environment.json').write_text(json.dumps(versions, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for method in METHODS:
        group = [r for r in summary if r['method'] == method]
        axes[0].plot(THRESHOLDS, [r['available'] for r in group], 'o-', label=method)
        axes[1].plot(THRESHOLDS, [r['median_delta_px'] if r['median_delta_px'] is not None else np.nan for r in group], 'o-', label=method)
    axes[0].set(ylabel='Accepted patches out of 12', ylim=(-.5, 12.5), title='Availability')
    axes[1].set(ylabel='Median center displacement, px', title='Relative to threshold 0.65; paired only')
    for axis in axes:
        axis.set_xlabel('Intensity threshold')
        axis.axvline(.65, color='gray', linestyle='--', linewidth=1)
        axis.legend()
        axis.grid(alpha=.2)
    fig.suptitle('12 selected HMI patches; changing subsets, not independent samples')
    fig.tight_layout()
    fig.savefig(output / 'threshold_sensitivity.png', dpi=150)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    reference = [r for r in records if r['threshold'] == .65 and r['paired']]
    assert len(reference) == 31
    assert all(r['delta_norm_px'] == 0 for r in reference)
    assert len(records) == 252
    print('Checks passed: 12 unique mappings, 252 records, 31 zero reference displacements.')


if __name__ == '__main__':
    main()
