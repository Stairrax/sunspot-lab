import argparse
import csv
import hashlib
import json
import os
import platform
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, t

from core import Spot, fit_speed, measure_centers, render


METHODS = ('mask', 'darkness', 'ellipse')
PRIMARY = 'darkness'
RADII = (5, 14)
ALPHA = 0.05


def compare_groups(small, large, expected_n):
    small = np.asarray(small, dtype=float)
    large = np.asarray(large, dtype=float)
    result = dict(n_small=len(small), n_large=len(large), status='incomplete_sample')
    if len(small) != expected_n or len(large) != expected_n:
        return result
    if expected_n < 2 or not np.isfinite(small).all() or not np.isfinite(large).all():
        result['status'] = 'invalid_values'
        return result
    delta = float(large.mean() - small.mean())
    small_var = float(small.var(ddof=1) / len(small))
    large_var = float(large.var(ddof=1) / len(large))
    variance = small_var + large_var
    if variance <= 0:
        result['status'] = 'zero_variance'
        return result
    se = float(np.sqrt(variance))
    df = variance ** 2 / (small_var ** 2 / (len(small) - 1)
                          + large_var ** 2 / (len(large) - 1))
    statistic = delta / se
    pvalue = float(2 * t.sf(abs(statistic), df))
    width = float(t.ppf(1 - ALPHA / 2, df) * se)
    result.update(status='ok', delta=delta, standard_error=se, df=float(df),
                  pvalue=pvalue, ci_low=delta - width, ci_high=delta + width,
                  detected=pvalue < ALPHA, mean_small=float(small.mean()),
                  mean_large=float(large.mean()), sd_small=float(small.std(ddof=1)),
                  sd_large=float(large.std(ddof=1)))
    return result


def family_decision(tests, adjusted=False):
    if any(tests[method]['status'] != 'ok' for method in METHODS):
        return None
    cutoff = ALPHA / len(METHODS) if adjusted else ALPHA
    return any(tests[method]['pvalue'] < cutoff for method in METHODS)


def summarize_decisions(decisions):
    valid = [value for value in decisions if value is not None]
    count = sum(valid)
    attempted = len(decisions)
    result = dict(attempted=attempted, valid=len(valid), invalid=attempted - len(valid),
                  false_detections=count, rate=None, ci_low=None, ci_high=None)
    if valid:
        interval = binomtest(count, len(valid)).proportion_ci(method='exact')
        result.update(rate=count / len(valid), ci_low=float(interval.low), ci_high=float(interval.high))
    if attempted:
        result.update(all_attempts_lower=count / attempted,
                      all_attempts_upper=(count + result['invalid']) / attempted)
    return result


def run_trial(trial, settings):
    tracks, failures = [], []
    times = np.linspace(0, 4, 17)
    for radius_index, radius in enumerate(RADII):
        for number in range(settings['per_group']):
            key = [settings['seed'], trial, radius_index, number]
            scene_rng = np.random.default_rng(np.random.SeedSequence(key + [0]))
            start_x, start_y = 45 + scene_rng.random(), 63 + scene_rng.random()
            sign = int(scene_rng.choice([-1, 1])) if settings['scenario'] == 'random_sign' else 0
            rng = np.random.default_rng(np.random.SeedSequence(key + [1]))
            spot = Spot(radius=radius, speed=2, start_x=start_x, start_y=start_y,
                        duration=4, asymmetry=0.7 * sign)
            coordinates = {method: [] for method in METHODS}
            for frame, moment in enumerate(times):
                intensity, _ = render(spot, moment, rng)
                try:
                    centers, _, reason = measure_centers(intensity)
                except ValueError as error:
                    failures.append(dict(trial=trial, radius=radius, track=number,
                                         frame=frame, method='all', reason=str(error)))
                    continue
                if reason:
                    failures.append(dict(trial=trial, radius=radius, track=number,
                                         frame=frame, method='ellipse', reason=reason))
                for method, (x, y) in centers.items():
                    coordinates[method].append((moment, x))
            for method, points in coordinates.items():
                row = dict(trial=trial, radius=radius, track=number, method=method, sign=sign,
                           start_x=start_x, start_y=start_y, true_speed=2, frames=len(points),
                           status='incomplete_track', speed=None, formal_se=None)
                if len(points) == len(times):
                    values = np.asarray(points)
                    fitted = fit_speed(values[:, 0], values[:, 1])
                    row.update(status='ok', speed=fitted['speed'], formal_se=fitted['standard_error'])
                tracks.append(row)
    tests = {}
    for method in METHODS:
        groups = [[row['speed'] for row in tracks if row['method'] == method
                   and row['radius'] == radius and row['status'] == 'ok'] for radius in RADII]
        tests[method] = compare_groups(*groups, expected_n=settings['per_group'])
    return dict(trial=trial, tracks=tracks, failures=failures, tests=tests)


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def identity(root, args):
    return dict(protocol='false_positives_v1', seed=args.seed, per_group=args.per_group,
                scenario=args.scenario, radii=list(RADII), true_speed=2, alpha=ALPHA,
                primary_method=PRIMARY, duration_days=4, frames_per_track=17,
                asymmetry=0.7 if args.scenario == 'random_sign' else 0,
                threshold=0.65, noise=0.002, samples=4, blur=0.6,
                acceptance='All 17 frames per track and all tracks per group; no refills',
                test='two-sided Welch; unweighted independent track speeds',
                python=platform.python_version(),
                packages={name: version(name) for name in ('numpy', 'scipy', 'scikit-image', 'matplotlib')},
                code_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                             for name in ('core.py', 'run_false_positives.py')})


def export_results(output, results, settings):
    summaries = []
    for method in METHODS:
        decisions = [r['tests'][method].get('detected') if r['tests'][method]['status'] == 'ok'
                     else None for r in results]
        summaries.append(dict(rule=method, **summarize_decisions(decisions)))
    for adjusted, name in [(False, 'any_unadjusted'), (True, 'any_bonferroni')]:
        summaries.append(dict(rule=name, **summarize_decisions([family_decision(r['tests'], adjusted)
                                                             for r in results])))
    write_csv(output / 'summary.csv', summaries, list(summaries[0]))
    tracks = [row for result in results for row in result['tracks']]
    write_csv(output / 'tracks.csv', tracks, list(tracks[0]))
    comparisons = [dict(trial=result['trial'], method=method, **result['tests'][method])
                   for result in results for method in METHODS]
    fields = ['trial', 'method', 'n_small', 'n_large', 'status', 'delta', 'standard_error', 'df',
              'pvalue', 'ci_low', 'ci_high', 'detected', 'mean_small', 'mean_large', 'sd_small', 'sd_large']
    write_csv(output / 'comparisons.csv', comparisons, fields)
    failures = [row for result in results for row in result['failures']]
    write_csv(output / 'failures.csv', failures,
              ['trial', 'radius', 'track', 'frame', 'method', 'reason'])
    text = ['Проверка ложных обнаружений', '',
            f"Сценарий: {settings['scenario']}; независимых выборок: {len(results)}.",
            f"В каждой выборке: {settings['per_group']} мелких и столько же крупных пятен.",
            'Истинная скорость всех пятен: 2 пикселя/сутки. Истинное различие: 0.',
            'Основной метод выбран заранее: darkness. Двусторонний критерий Уэлча, p < 0,05.',
            'Интервалы частоты: 95%, точный биномиальный метод Клоппера — Пирсона.', '']
    for row in summaries:
        if row['valid']:
            text.append(f"{row['rule']}: {row['false_detections']}/{row['valid']} = {row['rate']:.1%}; "
                        f"95% ДИ [{row['ci_low']:.1%}; {row['ci_high']:.1%}]; "
                        f"неоценимых выборок: {row['invalid']}.")
        else:
            text.append(f"{row['rule']}: нет оценимых выборок.")
    text.extend(['', '5% — заданный номинальный уровень, а не обязательный результат опыта.',
                 '20 выборок — технический пилот; 200 дают ещё довольно широкий интервал.',
                 'Нулевая доля в коротком запуске не доказывает отсутствия ложных обнаружений.',
                 'any_unadjusted: диагностическое правило «значим хотя бы один из трёх методов».',
                 'any_bonferroni: тот же выбор с порогом 0,05/3 для каждого метода.',
                 'Не выбирайте лучший метод по результатам этих же опытов.',
                 'Отказы не считаются отсутствием эффекта: частота рассчитана среди оценимых выборок.',
                 'all_attempts_lower/upper в CSV — границы доли при неизвестном исходе отказов, не ДИ.',
                 'Новые изображения создаются для каждой выборки; старые CSV не пересэмплируются.',
                 'Выводы относятся только к указанной модели и размерам 5 и 14 пикселей.'])
    (output / 'RESULTS.txt').write_text('\n'.join(text) + '\n', encoding='utf-8-sig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for index, row in enumerate(summaries):
        if row['valid']:
            rate = row['rate'] * 100
            axes[0].errorbar(index, rate, yerr=[[rate-row['ci_low']*100], [row['ci_high']*100-rate]],
                             fmt='o', capsize=4, color='tab:orange' if row['rule'] == PRIMARY else 'tab:blue')
    axes[0].axhline(5, color='black', linestyle='--', linewidth=1, label='Nominal 5%')
    axes[0].set_xticks(range(5), ['Mask', 'Darkness\n(primary)', 'Ellipse', 'Any raw', 'Any\nBonferroni'])
    axes[0].set_ylabel('False detections, %; exact 95% interval')
    axes[0].set_ylim(bottom=0)
    axes[0].legend()
    delta = [r['tests'][PRIMARY]['delta'] for r in results if r['tests'][PRIMARY]['status'] == 'ok']
    if delta:
        axes[1].hist(delta, bins=min(20, max(5, int(np.sqrt(len(delta))))), edgecolor='white')
    axes[1].axvline(0, color='black', linestyle='--')
    axes[1].set_xlabel('Mean large minus mean small, px/day (darkness)')
    axes[1].set_ylabel('Independent samples')
    fig.suptitle(f"Null experiment: {len(results)} samples, {settings['per_group']} tracks/group; {settings['scenario']}")
    fig.savefig(output / 'false_positives.png', dpi=160)
    plt.close(fig)
    print('\n'.join(text[:12]), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Fresh-image Monte Carlo calibration under equal true speeds')
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--per-group', type=int, default=40)
    parser.add_argument('--seed', type=int, default=20261125)
    parser.add_argument('--workers', type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument('--scenario', choices=('random_sign', 'stable'), default='random_sign')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.trials < 2 or args.per_group < 5 or args.seed < 0 or args.workers < 1:
        parser.error('Use trials >= 2, per-group >= 5, seed >= 0 and workers >= 1')
    root = Path(__file__).resolve().parent
    folder = 'results_false_positives' if args.scenario == 'random_sign' else 'results_false_positives_stable'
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
