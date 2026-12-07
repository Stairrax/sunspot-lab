import argparse
import csv
import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from area_methods import measure_areas
from run_area_pilot import read_patch


def marker(shape, center, radius):
    y, x = np.indices(shape)
    return (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2


def main():
    parser = argparse.ArgumentParser(description='Semi-automatic marker sensitivity; no physical decay estimate.')
    parser.add_argument('--input-dir', type=Path, default=Path('hmi_data'))
    parser.add_argument('--config', type=Path, default=Path('area_marker_pilot.json'))
    parser.add_argument('--output', type=Path, default=Path('results_area_markers'))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    out = args.output / datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    report = {'config': config, 'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
              'status': 'technical_pilot_only', 'physical_area_measured': False, 'decay_measured': False,
              'versions': {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-image', 'sunpy', 'astropy')},
              'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in ('area_methods.py', 'run_area_pilot.py', 'run_area_marker_check.py')},
              'frames': []}
    rows = []
    summaries = []
    for index, frame in enumerate(config['frames'], 1):
        paths = list(args.input_dir.rglob(frame['file']))
        if len(paths) != 1:
            raise ValueError(f'Expected exactly one {frame["file"]}, found {len(paths)}')
        path = paths[0]
        if hashlib.sha256(path.read_bytes()).hexdigest() != frame['sha256']:
            raise ValueError(f'Input checksum mismatch: {path.name}')
        patch, seed, info = read_patch(path, frame['x'], frame['y'], config['half_width'])
        report['frames'].append(dict(frame, **info))
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for ax in axes:
            ax.imshow(patch, origin='lower', cmap='gray', vmin=0.2, vmax=1.1)
        axes[0].set_title('Input / fixed foreground marker')
        axes[1].set_title('Threshold: same for all variants')
        axes[2].set_title('Watershed: baseline marker')
        axes[3].set_title('Watershed: all marker variants')
        frame_masks = {}
        baseline = None
        for radius in config['marker_radii']:
            for dx, dy in config['marker_shifts']:
                center = (seed[0] + config['marker_center_offset'][0] + dx,
                          seed[1] + config['marker_center_offset'][1] + dy)
                foreground = marker(patch.shape, center, radius)
                row = {'frame': index, 'time_utc': info['time_utc'], 'radius': radius, 'dx': dx, 'dy': dy}
                try:
                    masks, metrics, flags = measure_areas(patch, seed, config['threshold'], config['sigma'], foreground_mask=foreground)
                    row.update(status='needs_review', reason='', flags=';'.join(flags), **metrics)
                    key = f'r{radius}_dx{dx}_dy{dy}'
                    frame_masks[key] = masks['watershed']
                    axes[3].contour(masks['watershed'], levels=[0.5], colors='orange', alpha=0.3, linewidths=0.7)
                    if radius == config['baseline_radius'] and dx == dy == 0:
                        baseline = masks['watershed']
                        axes[0].contour(foreground, levels=[0.5], colors='cyan', linewidths=0.8)
                        axes[1].contour(masks['threshold'], levels=[0.5], colors='red', linewidths=0.8)
                        axes[2].contour(baseline, levels=[0.5], colors='red', linewidths=0.8)
                        np.save(out / f'frame_{index:02d}_foreground.npy', foreground)
                        np.save(out / f'frame_{index:02d}_threshold.npy', masks['threshold'])
                except ValueError as error:
                    row.update(status='rejected', reason=str(error), flags='')
                rows.append(row)
        values = [row['watershed_area_px'] for row in rows if row['frame'] == index and row['status'] == 'needs_review']
        summary = {'frame': index, 'time_utc': info['time_utc'], 'successful_variants': len(values),
                   'total_variants': len(config['marker_radii']) * len(config['marker_shifts'])}
        if baseline is not None and values:
            summary.update(baseline_area_px=int(baseline.sum()), min_area_px=min(values), max_area_px=max(values),
                           range_over_baseline=(max(values) - min(values)) / baseline.sum(),
                           min_iou_with_baseline=min(float((mask & baseline).sum() / (mask | baseline).sum()) for mask in frame_masks.values()))
        summaries.append(summary)
        fig.tight_layout()
        fig.savefig(out / f'frame_{index:02d}_contours.png', dpi=140)
        plt.close(fig)
        np.savez_compressed(out / f'frame_{index:02d}_masks.npz', **frame_masks)
        np.save(out / f'frame_{index:02d}_normalized.npy', patch)
        plt.imsave(out / f'frame_{index:02d}_structure.png', patch, origin='lower', cmap='gray', vmin=0.2, vmax=1.1)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / 'measurements.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report['summary'] = summaries
    (out / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summaries, indent=2))
    print('Results:', out)


if __name__ == '__main__':
    main()
