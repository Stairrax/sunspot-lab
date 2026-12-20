import assert from 'node:assert/strict';
import test from 'node:test';
import { assignObservation, confirmPair, createTracking } from './tracking.js';
import { csv, makeSeries, measurementRows, pngWithMetadata, seriesRows } from './series.js';

const first = { id: 'early', time: '2024-06-01T05:46:45Z', tai_day: 8917.741, source: 'HMI', origin: 'first.fits' };
const second = { id: 'later', time: '2024-06-02T02:58:45Z', tai_day: 8917.741 + 21.2 / 24,
  source: 'HMI', origin: 'second.fits' };
const row = (a, b, g) => ({
  spot: '205-1', version: '0.1.0', geometry: 'reference_legacy', models: { M0: a, M1: null, M2: null },
  methods: Object.fromEntries([['A', a], ['B', b], ['G', g]].map(([key, area]) =>
    [key, { msh: area, px: area, status: area === null ? 'weak' : 'ok', parameters: { contrast: .12 } }])),
  observation: first, position: { mu: .8 }, disk_x: 750, disk_y: 800, catalog_msh: 17,
});

function track(frames, values, confirmed = false) {
  const tracking = createTracking();
  for (const frame of frames) assignObservation(tracking, frames, frame.id, '205-1');
  if (confirmed) confirmPair(tracking, frames, values, first.id, second.id, '205-1');
  return tracking;
}

test('actual elapsed time in days and decay sign', () => {
  const values = { early: row(12, 14, null), later: row(8, 15, 7) };
  const series = makeSeries([second, first], values, track([first, second], values, true), '205-1', 'msh');
  const rate = series.intervals[0];
  assert.ok(Math.abs(rate.dt - 21.2 / 24) < 1e-12);
  assert.ok(Math.abs(rate.values.A - 4 * 24 / 21.2) < 1e-10);
  assert.ok(rate.values.B < 0);
  assert.equal(rate.values.G, null);
  assert.equal(rate.opposite, true);
});

test('gaps and unconfirmed links produce no rates', () => {
  const middle = { id: 'missing', time: '2024-06-01T17:00:00Z', tai_day: 8918.2 };
  const values = { early: row(12, 14, 11), later: row(8, 12, 7) };
  const unconfirmed = makeSeries([first, second], values, track([first, second], values), '205-1', 'msh');
  assert.equal(unconfirmed.intervals[0].values.A, null);
  const tracking = track([first, second], values, true);
  assignObservation(tracking, [first, middle, second], middle.id, '205-1');
  const gap = makeSeries([first, middle, second], values, tracking, '205-1', 'msh');
  assert.equal(gap.intervals.length, 2);
  assert.ok(gap.intervals.every(({ values }) => values.A === null));
  assert.ok(gap.rows.every(({ connected }) => !connected));
});

test('export includes provenance, parameters, units and missing values', () => {
  const values = { early: row(12, 14, null), later: row(8, 12, 7) };
  const measurement = measurementRows([values.early]);
  assert.equal(measurement[0].spot, '205-1');
  assert.equal(measurement[0].area_msh, 12);
  assert.equal(measurement[2].area_msh, null);
  assert.equal(measurement[2].status, 'weak');
  assert.equal(measurement[0].time_utc, first.time);
  assert.equal(measurement[0].source_file, 'first.fits');
  assert.equal(measurement[0].parameters.contrast, .12);
  const timeline = makeSeries([first, second], values, track([first, second], values, true), '205-1', 'px');
  const series = seriesRows(timeline, '205-1', 'px');
  assert.equal(series[1].D_units, 'px²/day');
  assert.equal(series[1].calibration_D_unit, 'MSH/day');
  assert.equal(series[1].previous_source_file, 'first.fits');
  assert.match(csv(measurement), /"area_px2","area_msh"/);
  assert.match(csv([{ name: 'a,"b"' }]), /"a,""b"""/);
  assert.match(csv([{ formula: '=1+2' }]), /"'=1\+2"/);
});

test('PNG keeps its final chunk and stores metadata as UTF-8 iTXt', async () => {
  const transparent = new Blob([Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jXdoAAAAASUVORK5CYII=', 'base64')]);
  const out = Buffer.from(await pngWithMetadata(transparent, { spot: 'пятно 205-1' }).arrayBuffer());
  assert.equal(out.subarray(-8, -4).toString(), 'IEND');
  const marker = out.indexOf('iTXt');
  const payload = out.subarray(marker + 4, marker + 4 + out.readUInt32BE(marker - 4));
  assert.match(payload.toString('utf8'), /SunspotLab.*пятно 205-1/s);
});
