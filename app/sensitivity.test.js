import assert from 'node:assert/strict';
import test from 'node:test';
import { makeSeries } from './series.js';
import { confirmPair, createTracking } from './tracking.js';
import { makeSensitivity, rateStats, sensitivityRows, settingKey } from './sensitivity.js';

const frames = [
  { id: 'one', tai_day: 10, time: '2024-06-01T00:00:00Z' },
  { id: 'two', tai_day: 10.5, time: '2024-06-01T12:00:00Z' },
  { id: 'three', tai_day: 12.5, time: '2024-06-03T12:00:00Z' },
];
const [a, b, c] = frames;
const base = { sigma: .7, a: .12 };
const changed = { sigma: .9, a: .14 };
const stable = { sigma: 1, a: .16 };
const missing = { sigma: 1.1, a: .18 };

function measured(settings, value) {
  const values = { msh: value, px: value === null ? null : value * 10, reason: value === null ? 'weak' : null, status: value === null ? 'weak' : 'ok' };
  return { settings, A: values, B: values, G: values,
    models: { M0: value === null ? null : value * 2, M1: value, M2: null },
    model_reasons: { M0: value === null ? 'weak' : null, M2: 'model_requires_s' } };
}

function analysis(frame, areas) {
  const baseline = measured(base, areas[0]);
  return { ...baseline, methods: { A: baseline.A, B: baseline.B, G: baseline.G },
    observation: { ...frame, origin: frame.id + '.fits', source: 'HMI' }, spot: 'spot', fraction: null,
    version: 'test', calibration: 'test', geometry: 'reference_legacy',
    coefficients: { M0: [2, 0, 0, 0] },
    variants: [measured(changed, areas[1]), measured(stable, areas[2]), measured(missing, areas[3])] };
}

const measuredFrames = {
  one: analysis(a, [10, 4, 5, null]),
  two: analysis(b, [8, 8, 5, 6]),
  three: analysis(c, [12, 4, 5, 12]),
};
const links = createTracking();
confirmPair(links, frames, measuredFrames, a.id, b.id, 'spot');
confirmPair(links, frames, measuredFrames, b.id, c.id, 'spot');
const settings = [base, changed, stable, missing];
const intervals = () => makeSeries(frames, measuredFrames, links, 'spot', 'msh').intervals;

test('decay, growth and stable area on unequal elapsed intervals', () => {
  const result = makeSensitivity(intervals(), measuredFrames, settings, 'spot', 'msh');
  const [short, long] = result.intervals;
  assert.equal(short.dt, .5);
  assert.equal(long.dt, 2);
  assert.deepEqual(short.trials.map(({ rates }) => rates.A.rate), [4, -8, 0, null]);
  assert.deepEqual(long.trials.map(({ rates }) => rates.A.rate), [-2, 2, 0, -3]);
  assert.deepEqual(short.stats.A, {
    min: -8, max: 4, median: 0, spread: 12, positive: 1, negative: 1, zero: 1, missing: 1, signChange: true,
  });
  assert.equal(long.stats.A.median, -1);
  assert.equal(short.trials[3].rates.A.from.reason, 'weak');
  assert.equal(short.trials[3].rates.A.to.reason, null);
});

test('missing settings cannot be paired and key order is immaterial', () => {
  assert.equal(settingKey(changed), settingKey({ a: .14, sigma: .9 }));
  const two = { ...measuredFrames.two, variants: [
    { ...measuredFrames.two.variants[1], settings: { ...changed, sigma: .91 } },
    ...measuredFrames.two.variants.slice(1),
  ] };
  const result = makeSensitivity(intervals(), { ...measuredFrames, two }, settings, 'spot', 'msh');
  const missingPair = result.intervals[0].trials[1].rates.A;
  assert.equal(missingPair.rate, null);
  assert.equal(missingPair.to.reason, 'missing_variant');
});

test('gaps and unconfirmed observations cannot create sensitivity intervals', () => {
  const missingFrame = makeSeries(frames, { one: measuredFrames.one, three: measuredFrames.three },
    links, 'spot', 'msh');
  assert.equal(makeSensitivity(missingFrame.intervals, measuredFrames, settings, 'spot', 'msh').intervals.length, 0);
  assert.deepEqual(makeSensitivity(intervals(), measuredFrames, settings, 'spot', 'msh').intervals[0].stats.M2,
    rateStats([null, null, null, null]));
  assert.equal(rateStats([null, 0, 1]).signChange, false);
});

test('separate MSH and pixel rates, failure provenance and settings exports', () => {
  const output = makeSensitivity(intervals(), measuredFrames, settings, 'spot', 'px');
  const rows = sensitivityRows(output);
  const aBase = rows.find((row) => row.trial === 0 && row.series === 'A');
  const m0 = rows.find((row) => row.trial === 0 && row.series === 'M0');
  const m2 = rows.find((row) => row.trial === 0 && row.series === 'M2');
  assert.equal(aBase.rate, 40);
  assert.equal(aBase.rate_unit, 'px²/day');
  assert.equal(m0.rate, 8);
  assert.equal(m0.rate_unit, 'MSH/day');
  assert.deepEqual(m0.coefficients, [2, 0, 0, 0]);
  assert.equal(m2.reason_first, 'model_requires_s');
  assert.equal(m2.rate, null);
  assert.equal(m2.status, 'unavailable');
  assert.equal(aBase.source_first, 'one.fits');
  assert.equal(aBase.time_second_utc, b.time);
  assert.deepEqual(aBase.settings, base);
});
