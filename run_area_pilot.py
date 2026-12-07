import argparse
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


def read_patch(path, x, y, half_width):
    if path.suffix.lower() == '.npy':
        return np.load(path, allow_pickle=False), (x, y), {'normalization': 'user_supplied_I_over_Iqs'}
    import astropy.units as u
    import sunpy.map
    from astropy.coordinates import SkyCoord
    from run_hmi_pilot import normalize_disk
    solar_map = sunpy.map.Map(str(path))
    meta = solar_map.meta
    description = ' '.join(str(meta.get(key, '')) for key in ('content', 'btype', 'observable'))
    if 'HMI' not in str(meta.get('instrume', '')).upper() or 'continuum' not in description.lower():
        raise ValueError('Expected HMI continuum FITS')
    if 'quality' not in meta or int(meta['quality']) != 0:
        raise ValueError('Missing or nonzero QUALITY')
    center = solar_map.world_to_pixel(SkyCoord(0 * u.arcsec, 0 * u.arcsec, frame=solar_map.coordinate_frame))
    rx = solar_map.rsun_obs.to_value(u.arcsec) / abs(solar_map.scale.axis1.to_value(u.arcsec / u.pix))
    ry = solar_map.rsun_obs.to_value(u.arcsec) / abs(solar_map.scale.axis2.to_value(u.arcsec / u.pix))
    norm, _, _, _ = normalize_disk(np.asarray(solar_map.data, dtype=np.float32), center.x.value, center.y.value, rx, ry)
    x0, x1 = x - half_width, x + half_width + 1
    y0, y1 = y - half_width, y + half_width + 1
    if min(x0, y0) < 0 or x1 > norm.shape[1] or y1 > norm.shape[0]:
        raise ValueError('Requested patch extends beyond image')
    info = {'time_utc': solar_map.date.utc.isot, 'normalization': 'run_hmi_pilot.normalize_disk',
            'x0': x0, 'y0': y0, 'quality': int(meta['quality'])}
    return norm[y0:y1, x0:x1], (half_width, half_width), info


def main():
    parser = argparse.ArgumentParser(description='Review two area contours; does not measure decay or physical area.')
    parser.add_argument('input', type=Path)
    parser.add_argument('--x', type=int, required=True)
    parser.add_argument('--y', type=int, required=True)
    parser.add_argument('--half-width', type=int, default=64)
    parser.add_argument('--threshold', type=float, default=0.9)
    parser.add_argument('--sigma', type=float, default=1.0)
    parser.add_argument('--marker-radius', type=int, default=2)
    parser.add_argument('--foreground', type=Path, help='Boolean NPY marker in patch coordinates; semi-automatic mode')
    parser.add_argument('--output', type=Path, default=Path('results_area_pilot'))
    args = parser.parse_args()
    if args.half_width < 4:
        parser.error('--half-width must be at least 4')
    out = args.output / datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    report = {'input_name': args.input.name, 'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
              'parameters': {'x': args.x, 'y': args.y, 'half_width': args.half_width,
                             'threshold': args.threshold, 'sigma': args.sigma, 'marker_radius': args.marker_radius},
              'versions': {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-image')},
              'status': 'not_measured', 'physical_area_measured': False, 'decay_measured': False}
    try:
        patch, seed, info = read_patch(args.input, args.x, args.y, args.half_width)
        report.update(info)
        np.save(out / 'normalized.npy', patch)
        plt.imsave(out / 'structure.png', patch, origin='lower', cmap='gray', vmin=0.2, vmax=1.1)
        foreground = None
        if args.foreground is not None:
            foreground = np.load(args.foreground, allow_pickle=False)
            report['foreground_sha256'] = hashlib.sha256(args.foreground.read_bytes()).hexdigest()
            report['foreground_name'] = args.foreground.name
            np.save(out / 'foreground.npy', foreground)
        masks, metrics, flags = measure_areas(patch, seed, args.threshold, args.sigma, args.marker_radius, foreground)
        report.update(status='needs_review', metrics=metrics, flags=flags)
        np.savez_compressed(out / 'masks.npz', **masks)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax in axes:
            ax.imshow(patch, origin='lower', cmap='gray', vmin=0.2, vmax=1.1)
            ax.plot(*seed, '+', color='cyan')
        axes[0].set_title('Input / foreground marker')
        if foreground is not None:
            axes[0].contour(foreground, levels=[0.5], colors='cyan', linewidths=0.8)
        for ax, (name, mask) in zip(axes[1:], masks.items()):
            ax.contour(mask, levels=[0.5], colors='red', linewidths=0.8)
            ax.set_title(f'{name}: {metrics[name + "_area_px"]} px')
        fig.tight_layout()
        fig.savefig(out / 'contours.png', dpi=150)
        plt.close(fig)
    except ValueError as error:
        report.update(status='rejected', reason=str(error))
    (out / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(report['status'], out)


if __name__ == '__main__':
    main()
