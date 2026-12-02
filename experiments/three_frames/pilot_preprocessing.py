import argparse
import csv
import hashlib
import importlib.metadata
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import find_objects, label

from core import measure_centers


ROOT = Path(__file__).resolve().parent


def normalize_disk(data, cx, cy, rx, ry):
    if data.ndim != 2 or min(rx, ry) <= 0:
        raise ValueError('Invalid disk geometry')
    sy, sx = np.mgrid[0:data.shape[0]:4, 0:data.shape[1]:4]
    radius = np.sqrt(((sx - cx) / rx) ** 2 + ((sy - cy) / ry) ** 2)
    sample = data[::4, ::4]
    edges = np.linspace(0, 0.75, 76)
    profile = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        selected = sample[(radius >= lo) & (radius < hi) & np.isfinite(sample) & (sample > 0)]
        profile.append(float(np.median(selected)) if selected.size >= 8 else np.nan)
    profile = np.array(profile)
    valid = np.isfinite(profile) & (profile > 0)
    if valid.sum() < 60:
        raise ValueError('Not enough valid pixels for radial normalization')
    mid = (edges[:-1] + edges[1:]) / 2
    normalized = np.full(data.shape, np.nan, dtype=np.float32)
    allowed = np.zeros(data.shape, dtype=bool)
    x = np.arange(data.shape[1])[None, :]
    for start in range(0, data.shape[0], 256):
        stop = min(start + 256, data.shape[0])
        y = np.arange(start, stop)[:, None]
        rr = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
        background = np.interp(rr, mid[valid], profile[valid])
        block = data[start:stop] / background
        inside = rr < 0.65
        normalized[start:stop] = np.where(inside, block, np.nan)
        allowed[start:stop] = (rr < 0.60) & np.isfinite(block)
    return normalized, allowed, mid, profile


def candidates(normalized, allowed, threshold=0.65):
    labels, _ = label(allowed & (normalized < threshold))
    counts = np.bincount(labels.ravel())
    boxes = find_objects(labels)
    for index, box in enumerate(boxes, 1):
        if box is None or counts[index] < 12:
            continue
        ys, xs = box
        row = {'candidate': index, 'area_candidate_px': int(counts[index]),
               'x0': max(0, xs.start - 16), 'x1': min(normalized.shape[1], xs.stop + 16),
               'y0': max(0, ys.start - 16), 'y1': min(normalized.shape[0], ys.stop + 16)}
        patch = normalized[row['y0']:row['y1'], row['x0']:row['x1']]
        if counts[index] > 10000:
            yield row, None, {}, 'candidate_too_large'
            continue
        if not np.isfinite(patch).all():
            yield row, None, {}, 'invalid_pixels_or_radial_boundary'
            continue
        try:
            centers, area, reason = measure_centers(patch, threshold)
            row['area_mask_px'] = area
            yield row, patch, centers, reason or 'ok'
        except ValueError as error:
            yield row, patch, {}, str(error)


def download_frames(start, frames, step, directory):
    from sunpy.net import Fido, attrs as a
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(frames):
        moment = start + timedelta(hours=index * step)
        slot = directory / moment.strftime('%Y%m%d_%H%M%S')
        slot.mkdir(exist_ok=True)
        cached = list(slot.glob('*.fits')) + list(slot.glob('*.fits.gz'))
        if len(cached) == 1:
            print('Cached:', cached[0].name, flush=True)
            paths.append(cached[0])
            continue
        print(f'Searching HMI continuum: {moment.isoformat()} UTC', flush=True)
        query = Fido.search(a.Time(moment.isoformat(), (moment + timedelta(seconds=60)).isoformat()),
                            a.Instrument('HMI'), a.Physobs('intensity'))
        if query.file_num == 0:
            raise RuntimeError(f'No HMI intensity records at {moment}. Send the console output.')
        block = next(block for block in query if len(block))
        print(block[:1], flush=True)
        (slot / 'selected_record.txt').write_text(str(block[:1]), encoding='utf-8')
        result = Fido.fetch(block[:1], path=str(slot / '{file}'), max_conn=1, progress=True)
        if len(result) != 1 or result.errors:
            raise RuntimeError(f'Download incomplete: {result.errors}. Run again to reuse completed files.')
        paths.append(Path(result[0]))
    return paths


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def analyze(path, out, threshold):
    import astropy.units as u
    import sunpy.map
    from astropy.coordinates import SkyCoord
    solar_map = sunpy.map.Map(str(path))
    meta = solar_map.meta
    description = ' '.join(str(meta.get(key, '')) for key in ('content', 'btype', 'observable'))
    if 'HMI' not in str(meta.get('instrume', '')).upper() or 'continuum' not in description.lower():
        raise ValueError('Expected HMI continuum FITS; instrument/content not confirmed')
    if 'quality' not in meta:
        raise ValueError('QUALITY keyword missing; manual review required')
    if int(meta['quality']) != 0:
        raise ValueError(f'Nonzero QUALITY={meta["quality"]}; frame excluded')
    center = solar_map.world_to_pixel(SkyCoord(0 * u.arcsec, 0 * u.arcsec,
                                               frame=solar_map.coordinate_frame))
    rx = float(solar_map.rsun_obs.to_value(u.arcsec) / abs(solar_map.scale.axis1.to_value(u.arcsec / u.pix)))
    ry = float(solar_map.rsun_obs.to_value(u.arcsec) / abs(solar_map.scale.axis2.to_value(u.arcsec / u.pix)))
    data = np.asarray(solar_map.data, dtype=np.float32)
    norm, allowed, radii, profile = normalize_disk(data, center.x.value, center.y.value, rx, ry)
    rows = []
    pictures = []
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(norm, origin='lower', cmap='gray', vmin=0.2, vmax=1.15)
    for row, patch, centers, status in candidates(norm, allowed, threshold):
        row.update(file=path.name, time_utc=solar_map.date.utc.isot, status=status,
                   threshold=threshold, quality=int(meta['quality']))
        if centers:
            for method, (x, y) in centers.items():
                full_x, full_y = x + row['x0'], y + row['y0']
                world = solar_map.pixel_to_world(full_x * u.pix, full_y * u.pix)
                row[f'{method}_x_px'] = full_x
                row[f'{method}_y_px'] = full_y
                row[f'{method}_Tx_arcsec'] = world.Tx.to_value(u.arcsec)
                row[f'{method}_Ty_arcsec'] = world.Ty.to_value(u.arcsec)
            ax.text(row['mask_x_px'], row['mask_y_px'], str(row['candidate']), color='red', fontsize=7)
            if len(pictures) < 12:
                pictures.append((row.copy(), patch.copy(), centers.copy()))
        rows.append(row)
    ax.set(title=f'HMI continuum {solar_map.date.utc.isot}\nNative pixel orientation; central disk only',
           xlabel='Native x, pixels', ylabel='Native y, pixels')
    fig.tight_layout()
    fig.savefig(out / 'overview.png', dpi=150)
    plt.close(fig)
    if pictures:
        fig, axes = plt.subplots(int(np.ceil(len(pictures) / 3)), 3, figsize=(12, 4 * int(np.ceil(len(pictures) / 3))), squeeze=False)
        colors = {'mask': 'tab:blue', 'darkness': 'tab:orange', 'ellipse': 'tab:green'}
        markers = {'mask': '+', 'darkness': 'x', 'ellipse': 'o'}
        for axis in axes.flat:
            axis.set_visible(False)
        for axis, (row, patch, centers) in zip(axes.flat, pictures):
            axis.set_visible(True)
            axis.imshow(patch, origin='lower', cmap='gray', vmin=0.2, vmax=1.15)
            axis.contour(patch < threshold, levels=[0.5], colors='red', linewidths=0.7)
            for method, (x, y) in centers.items():
                axis.plot(x, y, marker=markers[method], color=colors[method], fillstyle='none', linestyle='none', markersize=10, label=method)
            axis.set_title(f'Candidate {row["candidate"]}: {row["status"]}', fontsize=9)
            axis.legend(fontsize=7)
            np.save(out / f'candidate_{row["candidate"]}_normalized.npy', patch)
        fig.tight_layout()
        fig.savefig(out / 'centers.png', dpi=150)
        plt.close(fig)
    fields = ['file', 'time_utc', 'candidate', 'status', 'quality', 'threshold', 'area_candidate_px', 'area_mask_px', 'x0', 'x1', 'y0', 'y1']
    fields += [f'{method}_{value}' for method in ('mask', 'darkness', 'ellipse') for value in ('x_px', 'y_px', 'Tx_arcsec', 'Ty_arcsec')]
    with (out / 'candidates.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / 'radial_profile.json').write_text(json.dumps({'radius_fraction': radii.tolist(), 'median_intensity': [float(v) if np.isfinite(v) else None for v in profile]}, indent=2), encoding='utf-8')
    return {'file': str(path.resolve()), 'sha256': sha256(path), 'time_utc': solar_map.date.utc.isot,
            'shape': list(data.shape), 'quality': int(meta['quality']), 'content': description,
            'candidate_count': len(rows), 'measured_count': sum('mask_x_px' in row for row in rows),
            'note': 'Independent candidates in each frame; IDs are not track IDs; no velocities measured.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', default='2023-01-01T00:00:00')
    parser.add_argument('--frames', type=int, default=3)
    parser.add_argument('--step-hours', type=float, default=12)
    parser.add_argument('--fits', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'results_hmi_pilot')
    args = parser.parse_args()
    if not 1 <= args.frames <= 6 or args.step_hours <= 0:
        parser.error('Use 1..6 frames and a positive time step')
    settings = json.loads((ROOT / 'settings.json').read_text(encoding='utf-8'))
    threshold = float(settings['threshold'])
    args.output = args.output / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    args.output.mkdir(parents=True, exist_ok=False)
    versions = {name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-image', 'matplotlib', 'astropy', 'sunpy')}
    manifest = {'threshold': threshold, 'versions': versions, 'core_sha256': sha256(ROOT / 'core.py'),
                'script_sha256': sha256(Path(__file__)), 'frames': []}
    manifest_path = args.output / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    paths = args.fits or download_frames(datetime.fromisoformat(args.start), args.frames, args.step_hours, ROOT / 'hmi_data')
    for index, path in enumerate(paths):
        out = args.output / f'frame_{index + 1:02d}'
        out.mkdir(exist_ok=True)
        print(f'Analyzing {index + 1}/{len(paths)}: {path.name}', flush=True)
        try:
            record = analyze(path, out, threshold)
            print(f'Measured candidates: {record["measured_count"]}; {out}', flush=True)
        except (ValueError, OSError, KeyError) as error:
            record = {'file': str(path), 'error': str(error)}
            print('FRAME REJECTED:', error, flush=True)
        manifest['frames'].append(record)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Finished. Send manifest.json and frame_01/overview.png; centers.png if created.')
    print('This pilot does not identify tracks or measure solar rotation.')


if __name__ == '__main__':
    main()
