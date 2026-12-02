import argparse
import hashlib
import json
import os
import platform
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib.metadata import version
from pathlib import Path

import numpy as np

from core import Spot, fit_speed, measure_centers, render
from power_core import render_fast
from run_false_positives import compare_groups, summarize_decisions, write_csv, write_json


METHODS = ('mask', 'darkness', 'ellipse')
EFFECTS = (0.0, 0.1, 0.2, 0.4)
PRIMARY = 'darkness'


def measure_track(trial, group, number, effect, settings):
    radius = 5 if group == 0 else 14
    speed = 2 if group == 0 else 2 + effect
    key = [settings['seed'], trial, group, number]
    scene_rng = np.random.default_rng(np.random.SeedSequence(key + [0]))
    start_x, start_y = 45 + scene_rng.random(), 63 + scene_rng.random()
    sign = int(scene_rng.choice([-1, 1]))
    spot = Spot(radius=radius, speed=speed, start_x=start_x, start_y=start_y,
                duration=4, asymmetry=0.7 * sign)
    rng = np.random.default_rng(np.random.SeedSequence(key + [1]))
    renderer = render if settings['backend'] == 'reference' else render_fast
    coordinates = {method: [] for method in METHODS}
    failures = []
    common = dict(trial=trial, group='small' if group == 0 else 'large', track=number,
                  delta_true=None if group == 0 else effect)
    for frame, moment in enumerate(np.linspace(0, 4, 17)):
        image, _ = renderer(spot, moment, rng)
        try:
            centers, _, reason = measure_centers(image)
        except ValueError as error:
            failures.append(dict(**common, frame=frame, method='all', reason=str(error)))
            continue
        if reason:
            failures.append(dict(**common, frame=frame, method='ellipse', reason=reason))
        for method, (x, y) in centers.items():
            coordinates[method].append((moment, x))
    estimates = []
    for method, points in coordinates.items():
        row = dict(**common, method=method, radius=radius, sign=sign, start_x=start_x,
                   start_y=start_y, true_speed=speed, frames=len(points),
                   status='incomplete_track', speed=None, formal_se=None)
        if len(points) == 17:
            values = np.asarray(points)
            fitted = fit_speed(values[:, 0], values[:, 1])
            row.update(status='ok', speed=fitted['speed'], formal_se=fitted['standard_error'])
        estimates.append(row)
    return estimates, failures


def run_trial(trial, settings):
    tracks, failures, tests = [], [], []
    for group, effect in [(0, 0.0)] + [(1, effect) for effect in EFFECTS]:
        for number in range(settings['per_group']):
            estimates, rejected = measure_track(trial, group, number, effect, settings)
            tracks.extend(estimates)
            failures.extend(rejected)
    for effect in EFFECTS:
        for method in METHODS:
            small = [r['speed'] for r in tracks if r['method'] == method
                     and r['group'] == 'small' and r['status'] == 'ok']
            large = [r['speed'] for r in tracks if r['method'] == method
                     and r['group'] == 'large' and r['delta_true'] == effect and r['status'] == 'ok']
            test = dict(delta_true=effect, method=method,
                        **compare_groups(small, large, settings['per_group']))
            if test['status'] == 'ok':
                test.update(error=test['delta'] - effect,
                            covers_truth=test['ci_low'] <= effect <= test['ci_high'],
                            correct_direction_detected=(test['detected'] and test['delta'] > 0)
                            if effect > 0 else None,
                            wrong_direction_detected=(test['detected'] and test['delta'] < 0)
                            if effect > 0 else None)
            tests.append(test)
    return dict(trial=trial, tracks=tracks, failures=failures, tests=tests)


def detection_summary(tests):
    decisions = [test.get('detected') if test['status'] == 'ok' else None for test in tests]
    result = summarize_decisions(decisions)
    result['detections'] = result.pop('false_detections')
    valid = [test for test in tests if test['status'] == 'ok']
    result.update(mean_delta=None, bias=None, rmse=None, sd_delta=None,
                  coverage=None, coverage_ci_low=None, coverage_ci_high=None,
                  correct_direction_rate=None, correct_direction_ci_low=None,
                  correct_direction_ci_high=None, wrong_direction_count=None)
    if valid:
        estimates = np.array([test['delta'] for test in valid])
        errors = np.array([test['error'] for test in valid])
        coverage = summarize_decisions([test['covers_truth'] for test in valid])
        result.update(mean_delta=float(estimates.mean()), bias=float(errors.mean()),
                      rmse=float(np.sqrt(np.mean(errors ** 2))),
                      sd_delta=float(estimates.std(ddof=1)) if len(valid) > 1 else None,
                      coverage=coverage['rate'], coverage_ci_low=coverage['ci_low'],
                      coverage_ci_high=coverage['ci_high'])
        if valid[0]['delta_true'] > 0:
            direction = summarize_decisions([test['correct_direction_detected'] for test in valid])
            result.update(correct_direction_rate=direction['rate'],
                          correct_direction_ci_low=direction['ci_low'],
                          correct_direction_ci_high=direction['ci_high'],
                          wrong_direction_count=sum(test['wrong_direction_detected'] for test in valid))
    return result


def export_results(output, results, settings):
    comparisons = [dict(trial=result['trial'], **test) for result in results for test in result['tests']]
    summary = [dict(delta_true=effect, method=method,
                    **detection_summary([r for r in comparisons if r['delta_true'] == effect
                                         and r['method'] == method]))
               for effect in EFFECTS for method in METHODS]
    write_csv(output / 'summary.csv', summary, list(summary[0]))
    write_csv(output / 'comparisons.csv', comparisons,
              ['trial', 'delta_true', 'method', 'n_small', 'n_large', 'status', 'delta',
               'standard_error', 'df', 'pvalue', 'ci_low', 'ci_high', 'detected', 'mean_small',
               'mean_large', 'sd_small', 'sd_large', 'error', 'covers_truth',
               'correct_direction_detected', 'wrong_direction_detected'])
    tracks = [row for result in results for row in result['tracks']]
    write_csv(output / 'tracks.csv', tracks, list(tracks[0]))
    write_csv(output / 'failures.csv', [r for result in results for r in result['failures']],
              ['trial', 'group', 'track', 'delta_true', 'frame', 'method', 'reason'])
    lines = ['Проверка обнаружения заданного различия скоростей', '',
             f"Независимых выборок на каждое различие: {len(results)}.",
             f"В каждой группе: {settings['per_group']} пятен; основной метод: darkness.",
             'Истинная скорость мелких пятен: 2 пикселя/сутки.',
             'Различия крупные минус мелкие: 0; 0,1; 0,2; 0,4 пикселя/сутки.',
             'Все изображения формируются с заданной скоростью; готовые оценки не сдвигаются.',
             'Обнаружение: двусторонний критерий Уэлча, p < 0,05.',
             '95%-е интервалы частот: точный биномиальный метод.', '']
    for row in summary:
        if row['method'] != PRIMARY:
            continue
        if not row['valid']:
            lines.append(f"Различие {row['delta_true']}: нет оценимых выборок.")
            continue
        lines.append(f"Различие {row['delta_true']:.1f}: {row['detections']}/{row['valid']} "
                     f"= {row['rate']:.1%}; 95% ДИ [{row['ci_low']:.1%}; {row['ci_high']:.1%}]; "
                     f"смещение оценки {row['bias']:+.4f}; неоценимых {row['invalid']}.")
    lines.extend(['', 'При нулевом различии rate — частота ложных обнаружений.',
                  'При ненулевом различии rate — мощность двустороннего теста.',
                  'correct_direction_rate — обнаружение с правильным знаком.',
                  'coverage — доля интервалов, включивших заданное истинное различие.',
                  '10 выборок — технический пилот; запланированное продолжение: до 200.',
                  'Каждая точка кривой использует те же сцены и шум своей выборки.',
                  'Точки кривой и методы связаны; их нельзя считать независимыми повторениями.',
                  'Новые скорости задаются в генераторе изображений.',
                  'Старые нулевые результаты не перезаписываются и не объединяются с этой серией.',
                  'Результаты относятся только к заданной модели; перевод в градусы/сутки не выполнен.'])
    (output / 'RESULTS.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8-sig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for method in METHODS:
        selected = [r for r in summary if r['method'] == method and r['valid']]
        if not selected:
            continue
        x = np.array([r['delta_true'] for r in selected])
        y = np.array([r['rate'] for r in selected])
        low = np.array([r['ci_low'] for r in selected])
        high = np.array([r['ci_high'] for r in selected])
        axes[0].errorbar(x, 100*y, yerr=100*np.array([y-low, high-y]), marker='o', capsize=3, label=method)
        axes[1].plot(x, [r['bias'] for r in selected], 'o-', label=method)
    axes[0].axhline(80, color='gray', linestyle='--', linewidth=0.8)
    axes[0].set(ylabel='Detection rate, %; exact 95% CI', ylim=(-2, 102))
    axes[1].axhline(0, color='gray', linewidth=0.8)
    axes[1].set_ylabel('Mean estimated difference minus truth, px/day')
    for ax in axes:
        ax.set_xlabel('True large minus small speed, px/day')
        ax.set_xticks(EFFECTS)
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.suptitle(f"Power experiment: {len(results)} samples per effect, {settings['per_group']} tracks/group")
    fig.savefig(output / 'power.png', dpi=160)
    plt.close(fig)
    print('\n'.join(lines[:14]), flush=True)


def identity(root, args):
    return dict(protocol='power_v1', seed=args.seed, per_group=args.per_group, backend=args.backend,
                effects=list(EFFECTS), primary_method=PRIMARY, small_speed=2, radii=[5,14],
                frames=17, duration_days=4, asymmetry=0.7, noise=0.002, blur=0.6,
                samples=4, threshold=0.65, alpha=0.05,
                acceptance='All frames and all tracks; no refills',
                pairing='Shared small group; large positions, signs and noise paired across effects',
                python=platform.python_version(),
                packages={name: version(name) for name in ('numpy','scipy','scikit-image','matplotlib')},
                code_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                             for name in ('core.py','power_core.py','run_false_positives.py','run_power.py')})


def main():
    parser = argparse.ArgumentParser(description='Detection power with a true speed difference in freshly rendered images')
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--per-group', type=int, default=40)
    parser.add_argument('--seed', type=int, default=20261126)
    parser.add_argument('--workers', type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument('--backend', choices=('fast', 'reference'), default='fast')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.trials < 2 or args.per_group < 5 or args.seed < 0 or args.workers < 1:
        parser.error('Use trials >= 2, per-group >= 5, seed >= 0 and workers >= 1')
    root = Path(__file__).resolve().parent
    folder = 'results_power' if args.backend == 'fast' else 'results_power_reference'
    output = args.output if args.output is not None else root / folder
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = identity(root, args)
    metadata = output / 'metadata.json'
    if metadata.exists():
        if json.loads(metadata.read_text(encoding='utf-8')) != settings:
            parser.error('Settings, code or versions changed. Choose a new folder with --output.')
    else:
        write_json(metadata, settings)
    checkpoints = output / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    results, pending = {}, []
    for trial in range(args.trials):
        path = checkpoints / f'trial_{trial:05d}.json'
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved['trial'] != trial:
                raise ValueError(f'Invalid checkpoint: {path}')
            results[trial] = saved
        else:
            pending.append(trial)
    print(f"Completed samples: {len(results)}/{args.trials}; workers: {args.workers}", flush=True)
    print(f"Output: {output}", flush=True)
    started = time.perf_counter()
    initial = len(results)
    iterator = iter(pending)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for _ in range(min(args.workers, len(pending))):
            trial = next(iterator)
            futures[executor.submit(run_trial, trial, settings)] = trial
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED, timeout=30)
            if not done:
                print(f"Working; completed samples: {len(results)}/{args.trials}", flush=True)
            for future in done:
                trial = futures.pop(future)
                result = future.result()
                write_json(checkpoints / f'trial_{trial:05d}.json', result)
                results[trial] = result
                elapsed = time.perf_counter() - started
                remaining = elapsed / (len(results) - initial) * (args.trials - len(results))
                print(f"Samples: {len(results)}/{args.trials}; estimated remaining: {remaining / 60:.1f} min", flush=True)
                following = next(iterator, None)
                if following is not None:
                    futures[executor.submit(run_trial, following, settings)] = following
    ordered = [results[trial] for trial in range(args.trials)]
    export_results(output, ordered, settings)
    print(f"Results: {output}", flush=True)


if __name__ == '__main__':
    main()
