import csv
import json
import platform
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from core import Spot, fit_speed, measure_centers, render


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parent
    settings = json.loads((root / 'settings.json').read_text(encoding='utf-8'))
    output = root / 'results'
    output.mkdir(exist_ok=True)
    duration = settings['duration_days']
    cadence = settings['cadence_hours'] / 24
    if duration <= 0 or cadence <= 0 or settings['repeats'] < 1:
        raise ValueError('Duration, cadence and repeats must be positive')
    times = np.arange(int(np.floor(duration / cadence)) + 1) * cadence
    if len(times) < 5:
        raise ValueError('Choose at least five frames')
    patterns = {'stable': {}, 'symmetric_growth': {'growth': 0.5},
                'asymmetric_decay': {'asymmetry': 0.7},
                'reverse_decay': {'asymmetry': -0.7}}
    truth, observations, fits, failures = [], [], [], []
    previews = []
    for size_index, radius in enumerate(settings['radii_px']):
        for repeat in range(settings['repeats']):
            seed = settings['seed'] + size_index * 10000 + repeat
            for pattern, changes in patterns.items():
                rng = np.random.default_rng(seed)
                spot = replace(Spot(radius=radius, speed=settings['speed_px_day'],
                                    duration=duration), **changes)
                track_id = f'{pattern}_r{radius}_n{repeat}'
                measured = {method: [] for method in ('mask', 'darkness', 'ellipse')}
                for frame, time in enumerate(times):
                    image, center = render(spot, time, rng,
                                           samples=settings['samples_per_pixel'],
                                           blur=settings['blur_sigma_px'], noise=settings['noise'])
                    truth.append(dict(track_id=track_id, frame=frame, time_days=time,
                                      x_true=center[0], y_true=center[1],
                                      speed_true_px_day=spot.speed, radius_scale_px=radius))
                    try:
                        centers, area, reason = measure_centers(image, settings['threshold'])
                    except ValueError as error:
                        failures.append(dict(track_id=track_id, frame=frame,
                                             method='all', reason=str(error)))
                        continue
                    if reason:
                        failures.append(dict(track_id=track_id, frame=frame,
                                             method='ellipse', reason=reason))
                    for method, (x, y) in centers.items():
                        measured[method].append((time, x, y))
                        observations.append(dict(track_id=track_id, frame=frame, time_days=time,
                                                 method=method, x_px=x, y_px=y,
                                                 umbra_area_px=area))
                    if size_index == 1 and repeat == 0 and frame == len(times) - 1:
                        previews.append((pattern, image, center, centers))
                for method, points in measured.items():
                    try:
                        data = np.asarray(points)
                        result = fit_speed(data[:, 0], data[:, 1]) if len(points) else None
                        if result is None:
                            raise ValueError('No accepted frames')
                    except ValueError as error:
                        failures.append(dict(track_id=track_id, frame=-1,
                                             method=method, reason=str(error)))
                        continue
                    fits.append(dict(track_id=track_id, pattern=pattern, radius_scale_px=radius,
                                     repeat=repeat, method=method, speed_true_px_day=spot.speed,
                                     error_px_day=result['speed'] - spot.speed, **result))
    save_csv(output / 'truth.csv', truth)
    save_csv(output / 'measurements.csv', observations)
    save_csv(output / 'speeds.csv', fits)
    with (output / 'failures.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=['track_id', 'frame', 'method', 'reason'])
        writer.writeheader()
        writer.writerows(failures)
    metadata = dict(settings=settings, python=platform.python_version(),
                    packages={name: version(name) for name in ['numpy', 'scipy', 'matplotlib', 'scikit-image']},
                    geometry='local Cartesian patch; speeds in pixels/day; synthetic data')
    (output / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True)
    for ax, (pattern, image, center, centers) in zip(axes, previews):
        ax.imshow(image, cmap='gray', vmin=0.2, vmax=1.05, origin='lower')
        ax.plot(*center, '+', color='red', ms=12, label='true anchor')
        for method, point in centers.items():
            ax.plot(*point, 'x', label=method)
        ax.set(xlim=(25, 85), ylim=(35, 95), title=pattern, xlabel='x, pixels')
    axes[0].legend(fontsize=7)
    fig.suptitle('Synthetic images: final frame, radius scale 9 px')
    fig.savefig(output / 'centers.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True, constrained_layout=True)
    for ax, pattern in zip(axes, patterns):
        for method in ('mask', 'darkness', 'ellipse'):
            values = []
            for radius in settings['radii_px']:
                errors = [row['error_px_day'] for row in fits
                          if row['pattern'] == pattern and row['method'] == method
                          and row['radius_scale_px'] == radius]
                values.append(np.mean(errors) if errors else np.nan)
            ax.plot(settings['radii_px'], values, 'o-', label=method)
        ax.axhline(0, color='black', lw=0.7)
        ax.set(title=pattern, xlabel='radius scale, pixels')
    axes[0].set_ylabel('estimated minus true speed, pixels/day')
    axes[0].legend(fontsize=8)
    fig.suptitle('Synthetic demo: mean errors; not a significance test')
    fig.savefig(output / 'speed_errors.png', dpi=160)
    plt.close(fig)
    print(f'Saved {len(fits)} speed estimates; {len(failures)} rejection records')
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
