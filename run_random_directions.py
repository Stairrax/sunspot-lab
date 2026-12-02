import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from core import Spot, fit_speed, measure_centers, render


METHODS = ('mask', 'darkness', 'ellipse')
SCENARIOS = ('stable', 'aligned', 'random_sign')


def save_csv(path, rows, fields=None):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(errors):
    errors = np.asarray(errors, dtype=float)
    if len(errors) < 2 or not np.isfinite(errors).all():
        raise ValueError('At least two finite independent track errors are required')
    mean = float(errors.mean())
    sd = float(errors.std(ddof=1))
    half_width = float(t.ppf(0.975, len(errors) - 1) * sd / np.sqrt(len(errors)))
    return dict(n=len(errors), mean_error=mean, sd_error=sd,
                mean_ci_low=mean - half_width, mean_ci_high=mean + half_width,
                rmse=float(np.sqrt(np.mean(errors ** 2))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=40)
    parser.add_argument('--seed', type=int, default=20261124)
    args = parser.parse_args()
    if args.repeats < 2 or args.seed < 0:
        parser.error('Use repeats >= 2 and seed >= 0')
    root = Path(__file__).resolve().parent
    output = root / 'results_random'
    output.mkdir(exist_ok=True)
    radii = (5, 9, 14)
    times = np.linspace(0, 4, 17)
    settings = dict(repeats=args.repeats, seed=args.seed, radii_px=radii,
                    duration_days=4, cadence_hours=6, true_speed_px_day=2,
                    asymmetry_magnitude=0.7, noise=0.002, blur_sigma_px=0.6,
                    samples_per_pixel=4, threshold=0.65,
                    directions='independent left/right Bernoulli(0.5), fixed within each track')
    measurements, estimates, rejected, scenes = [], [], [], []
    total = len(radii) * args.repeats * len(SCENARIOS)
    completed = 0
    for radius_index, radius in enumerate(radii):
        for repeat in range(args.repeats):
            scene_rng = np.random.default_rng(np.random.SeedSequence([args.seed, radius_index, repeat, 0]))
            start_x, start_y = 45 + scene_rng.random(), 63 + scene_rng.random()
            direction = int(scene_rng.choice([-1, 1]))
            for scenario in SCENARIOS:
                sign = {'stable': 0, 'aligned': 1, 'random_sign': direction}[scenario]
                spot = Spot(radius=radius, speed=2, start_x=start_x,
                            start_y=start_y, duration=4, asymmetry=0.7 * sign)
                track_id = f'{scenario}_r{radius}_n{repeat}'
                scenes.append(dict(track_id=track_id, scenario=scenario, radius_px=radius,
                                   repeat=repeat, sign=sign, start_x=start_x, start_y=start_y,
                                   true_speed_px_day=2))
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, radius_index, repeat, 1]))
                coordinates = {method: [] for method in METHODS}
                for frame, time in enumerate(times):
                    intensity, truth = render(spot, time, rng)
                    try:
                        centers, area, reason = measure_centers(intensity)
                    except ValueError as error:
                        rejected.append(dict(track_id=track_id, frame=frame, method='all', reason=str(error)))
                        continue
                    if reason:
                        rejected.append(dict(track_id=track_id, frame=frame, method='ellipse', reason=reason))
                    for method, (x, y) in centers.items():
                        coordinates[method].append((time, x))
                        measurements.append(dict(track_id=track_id, method=method, frame=frame,
                                                 time_days=time, x_px=x, y_px=y, umbra_area_px=area,
                                                 x_true=truth[0], y_true=truth[1]))
                for method, points in coordinates.items():
                    if len(points) < 5:
                        rejected.append(dict(track_id=track_id, frame=-1, method=method,
                                             reason='fewer_than_five_frames'))
                        continue
                    array = np.asarray(points)
                    result = fit_speed(array[:, 0], array[:, 1])
                    estimates.append(dict(track_id=track_id, scenario=scenario, radius_px=radius,
                                          repeat=repeat, method=method, sign=sign,
                                          error_px_day=result['speed'] - 2, **result))
                completed += 1
                if completed % 12 == 0 or completed == total:
                    print(f'Tracks: {completed}/{total}', flush=True)
    summary = []
    for scenario in SCENARIOS:
        for radius in radii:
            for method in METHODS:
                selected = [row for row in estimates if row['scenario'] == scenario
                            and row['radius_px'] == radius and row['method'] == method]
                if len(selected) < 2:
                    continue
                stats = summarize([row['error_px_day'] for row in selected])
                summary.append(dict(scenario=scenario, radius_px=radius, method=method,
                                    n_attempted=args.repeats,
                                    n_sign_positive=sum(row['sign'] == 1 for row in selected),
                                    accepted_fraction=len(selected) / args.repeats, **stats))
    save_csv(output / 'scenes.csv', scenes)
    save_csv(output / 'measurements.csv', measurements,
             ['track_id', 'method', 'frame', 'time_days', 'x_px', 'y_px', 'umbra_area_px', 'x_true', 'y_true'])
    save_csv(output / 'speeds.csv', estimates,
             ['track_id', 'scenario', 'radius_px', 'repeat', 'method', 'sign', 'error_px_day',
              'speed', 'standard_error', 'formal_ci_low', 'formal_ci_high', 'residual_rms', 'n'])
    save_csv(output / 'summary.csv', summary,
             ['scenario', 'radius_px', 'method', 'n_attempted', 'n_sign_positive', 'accepted_fraction',
              'n', 'mean_error', 'sd_error', 'mean_ci_low', 'mean_ci_high', 'rmse'])
    save_csv(output / 'failures.csv', rejected, ['track_id', 'frame', 'method', 'reason'])
    metadata = dict(settings=settings, python=platform.python_version(),
                    packages={name: version(name) for name in ('numpy', 'scipy', 'matplotlib', 'scikit-image')},
                    geometry='synthetic local Cartesian patch; not solar angular velocities')
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    titles = ('Stable spots', 'Same asymmetry direction', 'Random left/right direction')
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True, sharex=True)
    colors = ('tab:blue', 'tab:orange', 'tab:green')
    for col, scenario in enumerate(SCENARIOS):
        for method, color in zip(METHODS, colors):
            rows = [row for row in summary if row['scenario'] == scenario and row['method'] == method]
            x = [row['radius_px'] for row in rows]
            mean = [row['mean_error'] for row in rows]
            width = [row['mean_ci_high'] - row['mean_error'] for row in rows]
            axes[0, col].errorbar(x, mean, yerr=width, marker='o', capsize=4,
                                 color=color, label=method)
            axes[1, col].plot(x, [row['sd_error'] for row in rows], 'o-', color=color)
        axes[0, col].axhline(0, color='black', linewidth=0.8)
        axes[0, col].set(title=titles[col], ylim=(-0.9, 0.5))
        axes[1, col].set(xlabel='Radius scale, pixels', ylim=(0, 0.9))
        for ax in axes[:, col]:
            ax.set_xticks(radii)
            ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel('Mean speed error and 95% CI, px/day')
    axes[1, 0].set_ylabel('Track-to-track standard deviation, px/day')
    axes[0, 0].legend()
    fig.suptitle(f'Synthetic experiment: {args.repeats} tracks per size and scenario; true speed = 2 px/day')
    fig.savefig(output / 'random_directions.png', dpi=160)
    plt.close(fig)
    print(f'Saved {len(estimates)} speed estimates; {len(rejected)} rejection records')
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
