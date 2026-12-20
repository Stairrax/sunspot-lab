import { escape, finite, methods, models, pairKey } from './series.js';
import { COLORS } from './viewer.js';
import { MANUAL_VISUAL, validRateArea } from './tracking.js';

const keys = [...methods, ...models];
export const settingKey = (settings) => JSON.stringify(
  Object.entries(settings).sort(([a], [b]) => a.localeCompare(b)),
);

export function rateStats(values) {
  const valid = values.filter(finite).sort((a, b) => a - b);
  const count = valid.length;
  const mid = Math.floor(count / 2);
  const min = valid[0] ?? null, max = valid.at(-1) ?? null;
  return {
    min, max, median: !count ? null : count % 2 ? valid[mid] : valid[mid - 1] / 2 + valid[mid] / 2,
    spread: count ? max - min : null, positive: valid.filter((v) => v > 0).length,
    negative: valid.filter((v) => v < 0).length, zero: valid.filter((v) => v === 0).length,
    missing: values.length - count, signChange: count > 0 && min < 0 && max > 0,
  };
}

function measurement(run, key, unit) {
  if (!run) return { area: null, reason: 'missing_variant' };
  const method = methods.includes(key);
  const entry = run.methods?.[key] ?? (method ? run[key] : null);
  const value = method ? entry?.[unit] : run.models?.[key];
  const reason = method ? entry?.reason || (entry?.status !== 'ok' ? entry?.status : null) ||
    (unit === 'msh' ? entry?.area_reason || run.area_reason : null) : run.model_reasons?.[key];
  if (!reason && validRateArea(value)) return { area: value, reason: null };
  return { area: null, reason: reason || (value == null ? 'area_unavailable' : 'invalidRateArea'),
    detail: reason === run.area_reason ? run.area_reason_detail : null };
}

export function makeSensitivity(intervals, analyses, variants, trackId, unit) {
  const runs = new Map(Object.entries(analyses).map(([id, analysis]) => [
    id, new Map([analysis, ...analysis.variants].map((run) => [settingKey(run.settings), run])),
  ]));
  const frames = Object.fromEntries(Object.entries(analyses).map(([id, row]) => [
    id, { ...row.observation, observation_id: id, track_id: trackId, spot: row.spot,
      source_spot_id: row.source_spot_id, source_record_id: row.source_record_id,
      catalog_id: row.catalog_id, catalog_record_id: row.catalog_record_id,
      x: row.disk_x, y: row.disk_y,
      source_catalogue_S: row.fraction, geometry: row.geometry },
  ]));
  const output = intervals.filter(({ confirmed, confirmation, dt }) => confirmed && confirmation?.method === MANUAL_VISUAL &&
      confirmation.track_id === trackId && finite(dt) && dt > 0)
    .map(({ previous, current, dt, confirmation }) => {
      const first = previous.frame.id, second = current.frame.id;
      const trials = variants.map((settings, index) => {
        const signature = settingKey(settings);
        const firstRun = runs.get(first)?.get(signature), secondRun = runs.get(second)?.get(signature);
        const rates = Object.fromEntries(keys.map((key) => {
          const method = methods.includes(key);
          const from = measurement(firstRun, key, method ? unit : 'msh');
          const to = measurement(secondRun, key, method ? unit : 'msh');
          const d = from.reason || to.reason ? null : (from.area - to.area) / dt;
          return [key, { from, to, rate: finite(d) ? d : null,
            reason: from.reason || to.reason || (finite(d) ? null : 'rate_numerical') }];
        }));
        return { index, settings, rates };
      });
      return { id: pairKey(previous.frame, current.frame), first, second, dt, confirmation, trials,
        stats: Object.fromEntries(keys.map((key) => [
          key, rateStats(trials.map(({ rates }) => rates[key].rate)),
        ])) };
    });
  const first = Object.values(analyses)[0];
  return { version: first?.version, track_id: trackId, unit: unit === 'px' ? 'px²' : 'MSH',
    calibration: first?.calibration, coefficients: first?.coefficients, frames, intervals: output };
}

export function sensitivityRows(output) {
  return output.intervals.flatMap((interval) => interval.trials.flatMap((trial) =>
    Object.entries(trial.rates).map(([name, row]) => {
      const from = output.frames[interval.first], to = output.frames[interval.second];
      const unit = models.includes(name) ? 'MSH' : output.unit;
      return {
        version: output.version, track_id: output.track_id, series: name, trial: trial.index,
        observation_first_id: interval.first, observation_second_id: interval.second,
        source_spot_first_id: from?.source_spot_id, source_spot_second_id: to?.source_spot_id,
        catalog_first_id: from?.catalog_id, catalog_second_id: to?.catalog_id,
        source_record_first_id: from?.source_record_id, source_record_second_id: to?.source_record_id,
        catalog_record_first_id: from?.catalog_record_id, catalog_record_second_id: to?.catalog_record_id,
        confirmation_method: interval.confirmation.method, confirmed_at: interval.confirmation.confirmed_at,
        settings: trial.settings, time_first_utc: from?.time, time_second_utc: to?.time,
        source_first: from?.origin, source_second: to?.origin, elapsed_days: interval.dt,
        geometry_first: from?.geometry, geometry_second: to?.geometry,
        catalogue_S_first: from?.source_catalogue_S, catalogue_S_second: to?.source_catalogue_S,
        area_unit: unit, area_first: row.from.area, area_second: row.to.area,
        reason_first: row.from.reason, reason_second: row.to.reason,
        reason_first_detail: row.from.detail, reason_second_detail: row.to.detail,
        rate: row.rate, rate_unit: unit + '/day', reason: row.reason, status: row.reason ? 'unavailable' : 'ok',
        ...interval.stats[name], coefficients: output.coefficients?.[name],
      };
    }),
  ));
}

export function rangeChart(stats, names, title, unit, format) {
  if (!names.some((name) => stats[name].min !== null)) return '';
  const xs = names.flatMap((name) => [stats[name].min, stats[name].max]).filter(finite);
  const min = Math.min(0, ...xs), max = Math.max(0, ...xs);
  const pad = (max - min || 1) * .1;
  const pos = (v) => 62 + 480 * (v - min + pad) / (max - min + 2 * pad);
  const zero = pos(0);
  const rows = names.map((name, i) => {
    const { min, max, median } = stats[name];
    const y = 52 + i * 36;
    const label = min === null ? '—' : format(min) + ' / ' + format(median) + ' / ' + format(max);
    return '<text x="10" y="' + (y + 4) + '">' + name + '</text><g>' +
      '<title>' + escape(name + ' · ' + label) + '</title>' +
      (min === null ? '<text x="70" y="' + (y + 4) + '">—</text>' :
        '<line x1="' + pos(min) + '" x2="' + pos(max) + '" y1="' + y + '" y2="' + y +
        '" stroke="' + COLORS[name] + '" stroke-width="4"/>' +
        '<circle cx="' + pos(median) + '" cy="' + y + '" r="5" fill="' + COLORS[name] + '"/>') + '</g>';
  }).join('');
  return '<svg class="range-chart" viewBox="0 0 565 163" role="img" aria-label="' + escape(title) +
    '" xmlns="http://www.w3.org/2000/svg"><title>' + escape(title) + '</title>' +
    '<g fill="currentColor" font-family="system-ui,sans-serif" font-size="12">' +
    '<text x="10" y="16">' + escape(unit) + '</text><path d="M' + zero +
    ' 27V140" stroke="currentColor" opacity=".4"/><text x="' + zero +
    '" y="155" text-anchor="middle">0</text>' + rows + '</g></svg>';
}
