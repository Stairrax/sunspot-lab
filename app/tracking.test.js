import assert from 'node:assert/strict';
import test from 'node:test';
import { makeSeries, seriesRows } from './series.js';
import { makeSensitivity } from './sensitivity.js';
import { assignObservation, confirmPair, createTracking, forgetObservation, pairKey } from './tracking.js';

const frames = [{ id: 'one', tai_day: 1 }, { id: 'two', tai_day: 2 }, { id: 'three', tai_day: 3 },
  { id: 'same-time', tai_day: 2 }, { id: 'unknown', tai_day: null }];
const [a, b, c, duplicate, unknown] = frames;
const row = (code, area, status = 'ok') => ({
  catalog_id: code, source_spot_id: code, spot: code, settings: { a: .12 }, variants: [],
  observation: {}, methods: { A: { status, msh: area, px: area }, B: { status: 'ok', msh: 10 }, G: { status: 'not_found', msh: null } },
  models: { M0: area }, model_reasons: {},
});
const results = { one: row('368-2', 20), two: row('368-5', 10), three: row('368-5', 5),
  'same-time': row('900-1', 18), unknown: row('900-1', 10) };
const series = (tracking, track = 'trail', values = results) => makeSeries(frames, values, tracking, track, 'msh');

test('observations can be linked manually across catalogue IDs; equal labels never create links', () => {
  const state = createTracking();
  assert.equal(series(state).intervals.length, 0);
  assignObservation(state, frames, a.id, 'trail');
  assignObservation(state, frames, b.id, 'trail');
  assert.equal(series(state).intervals[0].values.A, null);
  const link = confirmPair(state, frames, results, b.id, a.id, 'trail');
  assert.equal(link.method, 'manual_visual');
  assert.equal(link.first_id, a.id);
  const [interval] = series(state).intervals;
  assert.equal(interval.values.A, 10);
  const output = seriesRows(series(state), 'trail', 'msh')[1];
  assert.equal(output.catalog_id, '368-5');
  assert.equal(output.previous_catalog_id, '368-2');
  assert.equal(output.track_id, 'trail');
  assert.equal(output.confirmation_method, 'manual_visual');
  assert.equal(output.confirmed_at, link.confirmed_at);
  assert.equal(results.two.catalog_id, '368-5');
  assert.equal(results.two.spot, '368-5');
});

test('wrong structural pairs fail atomically, including same time, missing time, skipped member and foreign track', () => {
  const state = createTracking();
  for (const [left, right, reason] of [[a, a, 'sameObservation'], [b, duplicate, 'duplicateTime'],
      [a, unknown, 'missing_time']]) {
    assert.throws(() => confirmPair(state, frames, results, left.id, right.id, 'trail'), { message: reason });
    assert.equal(state.assignments.size, 0);
  }
  assignObservation(state, frames, b.id, 'trail');
  assert.throws(() => confirmPair(state, frames, results, a.id, c.id, 'trail'), { message: 'notAdjacent' });
  assert.throws(() => confirmPair(state, frames, results, a.id, b.id, 'other'), { message: 'differentTrack' });
  assert.equal(state.confirmations.size, 0);
});

test('undo, reassign and replacing measurements require explicit reconfirmation', () => {
  const state = createTracking();
  const confirm = (first, last, name) => confirmPair(state, frames, results, first.id, last.id, name);
  confirm(a, b, 'trail');
  confirm(b, c, 'trail');
  state.confirmations.delete(pairKey(a, b));
  assert.equal(series(state).intervals[0].values.A, null);
  assert.equal(series(state).intervals[1].values.A, 5);
  assignObservation(state, frames, b.id, 'other');
  assert.equal(state.confirmations.size, 0);
  assert.equal(series(state).intervals[0].confirmed, false);
  assignObservation(state, frames, a.id, 'other');
  assert.equal(series(state, 'other').intervals[0].values.A, null);
  confirm(a, b, 'other');
  assert.equal(series(state, 'other').intervals[0].values.A, 10);
  forgetObservation(state, b.id);
  assert.equal(series(state, 'other').intervals.length, 0);
});

test('inserting an intermediate observation revokes existing links; old links never reactivate', () => {
  const state = createTracking();
  confirmPair(state, frames, results, a.id, c.id, 'trail');
  assert.equal(series(state).intervals[0].values.A, 7.5);
  assignObservation(state, frames, b.id, 'trail');
  assert.equal(state.confirmations.size, 0);
  forgetObservation(state, b.id);
  assert.equal(series(state).intervals[0].values.A, null);
});

test('base and sensitivity rates reject zero, negative, nonfinite and rejected areas', () => {
  const state = createTracking();
  confirmPair(state, frames, results, a.id, b.id, 'trail');
  for (const [area, status] of [[0, 'ok'], [-5, 'ok'], [Infinity, 'ok'], [NaN, 'ok'], [12, 'clipped']]) {
    const values = { one: results.one, two: row('368-5', area, status) };
    const timeSeries = series(state, 'trail', values);
    assert.equal(timeSeries.intervals[0].values.A, null);
    const sweep = makeSensitivity(timeSeries.intervals, values, [values.one.settings], 'trail', 'msh');
    assert.equal(sweep.intervals[0].trials[0].rates.A.rate, null);
  }
});
