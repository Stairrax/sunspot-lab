
import { strings } from './strings.js';
import { assignObservation, confirmPair, createTracking, forgetObservation } from './tracking.js';
import { makeSensitivity, rangeChart, sensitivityRows, settingKey } from './sensitivity.js';
import { COLORS, mountViewer, overlayPng } from './viewer.js';
import { csv, escape as e, finite, lineChart, makeSeries, measurementRows, methods, models,
  pairKey, pairMethods, pngWithMetadata, seriesRows } from './series.js';

const sections = ['observations', 'analysis', 'evolution', 'reliability', 'research', 'export'];
const main = document.querySelector('#main');
const pref = (key, fallback) => localStorage.getItem('sunspot.' + key) || fallback;
const state = {
  lang: pref('lang', 'ru'), theme: pref('theme', 'dark'), frames: [], library: [], libraryChoice: '',
  id: null, selections: {}, results: {}, tracking: createTracking(), charts: {}, display: {},
  comparison: { first: '', second: '', track: '', error: null },
  contours: { A: true, B: true, G: true }, contrast: 1, brightness: 1,
  unit: 'msh', track: '', variants: {}, threshold: {}, busy: false, research: null,
  lastGood: {}, analysisErrors: {}, sensitivity: new Map(), sensitivityErrors: new Map(),
};
const t = (key) => strings[key]?.[state.lang === 'ru' ? 0 : 1] ?? key;
const num = (value, digits = 3) => finite(value) ?
  value.toLocaleString(state.lang, { maximumFractionDigits: digits, useGrouping: false }) : '—';
const section = () => sections.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'observations';
const frame = () => state.frames.find(({ id }) => id === state.id);
const selection = () => state.selections[state.id];
const activeError = () => state.analysisErrors[state.id];
const previousVisible = () => !!(activeError() && state.lastGood[state.id]);
const result = () => previousVisible() ? state.lastGood[state.id] : state.results[state.id];
const analysisBanner = () => activeError() ? '<p class="warn previous-result" role="status">' +
  e((previousVisible() ? t('previousResult') + ' ' : '') + activeError()) + '</p>' : '';
const date = (time) => time?.replace('T', ' ').replace(/(\.\d*?)0*Z$/, (_, fraction) => fraction === '.' ? '' : fraction).replace(/Z$/, '') ?? '—';
const unit = () => state.unit === 'msh' ? 'MSH' : 'px²';
const apiFrame = (id = state.id) => '/api/frame/' + encodeURIComponent(id);
const patchUrl = (row, id = state.id) => apiFrame(id) + '/image?x=' + row.origin[0] + '&y=' + row.origin[1];
const availablePatch = (row) => row && row.origin[0] >= 0 && row.origin[1] >= 0 &&
  row.origin[0] + 101 <= row.observation.width && row.origin[1] + 101 <= row.observation.height;
const dots = (keys) => keys.map((key) => '<span><i class="dot" style="--color:' + COLORS[key] +
  '"></i>' + e(key === 'T' ? t('catalogueT') : key) + '</span>').join('');
const button = (action, label, options = '') => '<button type="button" data-action="' + action +
  '" ' + options + '>' + e(t(label)) + '</button>';
const actionButton = (action, label, enabled = true, primary = false) =>
  button(action, label, (enabled ? '' : 'disabled ') + (primary ? 'class="primary"' : ''));
const title = (tab, actions = '') => '<div class="heading"><div><h1>' + e(t(tab)) + '</h1><p>' +
  e(t(tab + 'Intro')) + '</p></div><div class="actions">' + actions + '</div></div>';
const panel = (name, body, extra = '') => '<section class="panel ' + extra + '"><div class="panel-head"><h2>' +
  e(t(name)) + '</h2></div><div class="panel-body">' + body + '</div></section>';
const field = (key, type, value, options = '') => '<label class="field">' + e(t(key)) +
  '<input name="' + key + '" type="' + type + '" value="' + e(value ?? '') + '" ' + options + '></label>';
const definition = (rows) => '<dl>' + rows.map(([key, value]) => '<dt>' + e(t(key)) + '</dt><dd>' +
  e(value ?? '—') + '</dd>').join('') + '</dl>';
const table = (heads, rows, compact = false) => '<div class="table-wrap"><table class="' +
  (compact ? 'compact' : '') + '"><thead><tr>' + heads.map((head) => '<th scope="col">' + e(head) +
  '</th>').join('') + '</tr></thead><tbody>' + rows.map((row) => '<tr>' +
  row.map((cell) => '<td>' + cell + '</td>').join('') + '</tr>').join('') + '</tbody></table></div>';

let viewer;
let comparisonViewers = [];
let view;
let messageTimer;
function notify(message, persistent = false) {
  const box = document.querySelector('#status');
  box.textContent = message;
  clearTimeout(messageTimer);
  if (!persistent) messageTimer = setTimeout(() => { box.textContent = ''; }, 4500);
}

async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const code = typeof body.detail === 'string' && Object.hasOwn(strings, body.detail) ? body.detail : 'requestError';
    const error = new Error(code);
    error.field = body.field;
    throw error;
  }
  return response.json();
}

function errorText(error) {
  const message = t(error.message || 'requestError');
  return error.field ? message + ' · ' + error.field : message;
}

async function operation(task) {
  if (state.busy) return;
  state.busy = true;
  render();
  notify(t('working'), true);
  try {
    await task();
    notify('');
  } catch (error) {
    notify(errorText(error));
  } finally {
    state.busy = false;
    render();
  }
}

function go(tab) {
  if (section() !== tab) location.hash = tab;
  render();
}

function addFrame(data) {
  if (!state.frames.some(({ id }) => id === data.id)) {
    state.frames.push(data);
    state.frames.sort((a, b) => (a.tai_day ?? Infinity) - (b.tai_day ?? Infinity));
  }
  if (data.reference_spot && !state.selections[data.id]) {
    const ref = data.reference_spot;
    state.selections[data.id] = { x: ref.x, y: ref.y, reference: true, spot: ref.spot };
  }
}

async function openFrame(id, makeActive = true) {
  const existing = state.frames.find((data) => data.id === id);
  if (!existing) addFrame(await api(apiFrame(id)));
  if (makeActive) state.id = id;
}

async function openDemo() {
  const demos = state.library.filter((data) => data.dataset === 'reference');
  if (!demos.length) throw new Error('data_unavailable');
  for (const data of demos) await openFrame(data.id, false);
  state.id = demos[0].id;
  go('observations');
}

function invalidateLinks(id) {
  const trackId = state.tracking.assignments.get(id);
  forgetObservation(state.tracking, id);
  state.sensitivity.delete(trackId);
  state.sensitivityErrors.delete(trackId);
  delete state.variants[id];
}

function selectPoint(x, y, reference = false) {
  if (state.busy) return;
  invalidateLinks(state.id);
  const old = selection();
  const ref = frame().reference_spot;
  state.selections[state.id] = reference ?
    { x: ref.x, y: ref.y, reference: true, spot: ref.spot } :
    { x, y, reference: false, spot: old?.spot || 'spot-1',
      total: old?.reference ? null : old?.total, umbra: old?.reference ? null : old?.umbra,
      catalog_id: old?.reference ? null : old?.catalog_id };
  delete state.results[state.id];
  delete state.analysisErrors[state.id];
  render();
}

function requestAnalysis(id, trials, threshold = null, target = state.selections[id]) {
  if (!target) throw new Error('noSelection');
  const payload = { ...target, variants: trials, disagreement_msh: threshold };
  return api(apiFrame(id) + '/analyze', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
  });
}

async function analyze(trials = [], changeTab = false, threshold = state.threshold[state.id] ?? null) {
  const id = state.id;
  let output;
  try {
    output = await requestAnalysis(id, trials, threshold);
  } catch (error) {
    state.analysisErrors[id] = errorText(error);
    throw error;
  }
  state.results[id] = output;
  state.threshold[id] = threshold;
  state.variants[id] = trials;
  const geometryFailure = ['limb_window', 'invalid_geometry', 'geometry_numerical'].includes(output.area_reason);
  if (!geometryFailure && methods.some((key) => output.methods[key].status === 'ok')) {
    state.lastGood[id] = output;
    delete state.analysisErrors[id];
  } else {
    state.analysisErrors[id] = geometryFailure ? t(output.area_reason_detail || output.area_reason) :
      methods.map((key) => key + ' · ' + t(output.methods[key].reason)).join(' / ');
  }
  if (changeTab) go('analysis');
}

function showLibrary() {
  const groups = [['reference', 'refGroup'], ['local', 'local']];
  const choices = groups.map(([dataset, label]) => {
    const rows = state.library.filter((data) => data.dataset === dataset);
    return rows.length ? '<optgroup label="' + e(t(label)) + '">' +
      rows.map((row) => '<option value="' + e(row.id) + '"' + (state.libraryChoice === row.id ? ' selected' : '') + '>' + e(row.label) + '</option>').join('') + '</optgroup>' : '';
  }).join('');
  return '<aside class="panel"><div class="panel-head"><h2>' + e(t('frames')) + '</h2></div>' +
    '<div class="panel-body"><div class="frame-list">' + (state.frames.map((row) =>
      '<button data-action="activate" data-id="' + e(row.id) + '" aria-current="' +
      (row.id === state.id) + '"><span class="mono">' + e(date(row.time)) + '</span><small>' +
      e(row.name) + '</small></button>').join('') || '<span class="muted">—</span>') + '</div></div>' +
    '<div class="panel-body"><label class="library">' + e(t('library')) + '<select id="library">' +
    '<option value="">' + e(t('choose')) + '</option>' + choices + '</select></label>' +
    actionButton('openLibrary', 'open', !state.busy) + '</div></aside>';
}

function sliders() {
  return ['brightness', 'contrast'].map((key) => '<label><span class="slider-title">' + e(t(key)) +
    '<output id="' + key + 'Out">' + Math.round(state[key] * 100) + '%</output></span>' +
    '<input type="range" min="0.35" max="2.4" step="0.01" value="' + state[key] +
    '" name="' + key + '"></label>').join('');
}

function showObservationInspector(data, target) {
  let html = panel('metadata', data ? definition([
    ['source', data.source], ['time', date(data.time)], ['quality', data.quality],
    ['size', data.width + ' × ' + data.height + ' px'],
  ]) : '—');
  html += panel('spot', (target ? definition([
    ['position', 'x ' + num(target.x + (data.offset?.[0] || 0), 2) + ' / y ' +
      num(target.y + (data.offset?.[1] || 0), 2) + ' px'],
  ]) + field('spot', 'text', target.spot, target.reference ? 'readonly' : 'maxlength="100"') :
    '<p class="muted">' + e(t('noSelection')) + '</p>') +
    (data?.reference_spot ? actionButton('pickRef', 'pickRef', !state.busy) : '') +
    (target && !target.reference ? '<details><summary>' + e(t('catalog')) + '</summary>' +
      field('catalogId', 'text', target.catalog_id, 'maxlength="100"') +
      field('catalogueTotal', 'number', target.total, 'min="0" step="any"') +
      field('catalogueUmbra', 'number', target.umbra, 'min="0" step="any"') + '</details>' : '') +
    actionButton('analyze', 'analyze', !!target && !state.busy, true));
  html += panel('controls', '<div class="controls">' + sliders() + '</div>');
  return '<aside class="inspector stack">' + html + '</aside>';
}

function contourToggles() {
  return '<fieldset class="legend">' + methods.map((key) => '<label>' +
    '<input type="checkbox" name="contour" value="' + key + '" ' + (state.contours[key] ? 'checked' : '') +
    '><i class="dot" style="--color:' + COLORS[key] + '"></i>' + key + '</label>').join('') + '</fieldset>';
}

function resultTable(row, compact = true) {
  if (!row) return '<p class="muted">' + e(t('noSelection')) + '</p>';
  return table([t('method'), 'px²', 'MSH', t('status')], methods.map((key) => {
    const value = row.methods[key];
    return [dots([key]) + (compact ? '' : ' ' + e(t(key))), e(num(value.px)), e(num(value.msh)),
      '<span class="' + (value.status === 'ok' ? 'muted' : 'warn') + '" title="' +
      e(t(value.reason || value.status)) + '">' + e(value.status === 'ok' ? t('ready') : t(value.reason || value.status)) + '</span>'];
  }), compact);
}

function showAnalysisInspector(row) {
  const spans = row ? pairMethods.map(([a, b]) => {
    const left = row.methods[a], right = row.methods[b];
    return [a + ' − ' + b, finite(left.msh) && finite(right.msh) ? num(left.msh - right.msh) + ' MSH' :
      finite(left.px) && finite(right.px) ? num(left.px - right.px) + ' px²' : '—'];
  }) : [];
  return '<aside class="inspector stack">' + panel('measurement', resultTable(row) +
    (row ? definition([['spot', row.spot], ['observationId', row.observation_id], ['catalogId', row.catalog_id],
      ['trackId', state.tracking.assignments.get(row.observation_id)], ['time', date(row.observation.time)],
      ['position', 'x ' + num(row.disk_x, 2) + ' / y ' + num(row.disk_y, 2) + ' px'],
      ['Tx / Ty', num(row.position.tx_arcsec, 1) + ' / ' + num(row.position.ty_arcsec, 1) + ' ″'],
      ['μ', num(row.position.mu, 4)], ...spans]) +
      '<small>' + e(t(row.area_reason_detail || row.area_reason || 'legacy')) + '</small>' : '')) +
    (row ? panel('agreement', definition([['S', num(row.fraction, 4)], ...models.map((key) => [
      key, finite(row.models[key]) ? num(row.models[key]) + ' MSH' : '—'])]) +
      '<small>' + e(t('calibrationNote')) + '</small>' +
      (!Object.keys(row.coefficients).length ? '<small>' + e(t('model_coefficients_unavailable')) + '</small>' :
        row.fraction == null ? '<small>' + e(t('requireS')) + '</small>' : '')) : '') +
    panel('controls', '<div class="controls">' + sliders() + '</div>') + '</aside>';
}

function imagePanel(tab, data, row) {
  const analysis = tab === 'analysis';
  const display = analysis ? availablePatch(row) : !!data;
  const imageLabel = analysis ? 'window' : data?.dataset === 'reference' ? 'cutout' : 'disk';
  return '<section class="image-panel"><div class="image-top"><h2>' + e(t(imageLabel)) + '</h2>' +
    '<div class="toolbar">' + (analysis ? contourToggles() : '') +
    button('zoomOut', '−', 'title="' + e(t('zoomOut')) + '"') +
    button('zoomIn', '+', 'title="' + e(t('zoomIn')) + '"') + button('reset', '↺', 'title="' + e(t('reset')) + '"') +
    '</div></div><div id="stage" class="stage">' +
    (display ? '<canvas id="canvas" aria-label="' + e(t(imageLabel)) + '"></canvas>' :
      '<p>' + e(t(analysis ? (row ? 'clipped_context' : 'noSelection') : 'noImage')) + '</p>') +
    '</div><div class="image-foot"><span class="muted">' + e(t(analysis ? 'legacy' : 'navigationHint')) +
    '</span><span class="mono">' + e(data?.time ? date(data.time).slice(0, 19) + ' UTC' : '') + '</span></div></section>';
}

function showWorkspace(tab) {
  const data = frame(), row = result(), target = selection();
  const actions = tab === 'observations' ? (state.library.some((item) => item.dataset === 'reference') ? actionButton('demo', 'demo', !state.busy) : '') +
    actionButton('upload', 'load', !state.busy, true) : actionButton('toObservations', 'observations') +
    actionButton('analyze', 'analyze', !!target && !state.busy, true);
  return title(tab, actions) + analysisBanner() + '<div class="workspace">' + showLibrary() + imagePanel(tab, data, row) +
    (tab === 'analysis' ? showAnalysisInspector(row) : showObservationInspector(data, target)) + '</div>';
}

function activateViewer(tab) {
  const canvas = document.querySelector('#canvas');
  const data = frame(), row = result(), analysis = tab === 'analysis';
  if (!canvas || !data) return;
  const key = tab + ':' + state.id;
  view = state.display[key] ||= { zoom: 1, dx: 0, dy: 0 };
  Object.assign(view, {
    url: analysis ? patchUrl(row) : apiFrame() + '/image',
    width: analysis ? 101 : data.width, height: analysis ? 101 : data.height,
    brightness: state.brightness, contrast: state.contrast,
    methods: analysis ? row.methods : null, enabled: state.contours,
    target: selection(), onError: () => notify(t('imageError')),
  });
  viewer = mountViewer(canvas, view, analysis ? null : selectPoint);
}

function timeline(trackId = state.track) {
  return makeSeries(state.frames, state.results, state.tracking, trackId, state.unit);
}

function chartBlock(id, titleKey, series, keys, label, link = true) {
  const chart = lineChart({ rows: series, keys, unit: label, title: t(titleKey), display: num, link });
  const base = timeline();
  const resultRows = base.rows.filter(({ result }) => result).map(({ result }) => ({ ...result, track_id: state.track }));
  state.charts[id] = chart ? lineChart({
    rows: series, keys, unit: label, title: t(titleKey), display: num, link,
    metadata: { version: resultRows[0]?.version, track_id: state.track, unit: label, measurements: measurementRows(resultRows),
      confirmations: base.intervals.filter((item) => item.confirmed).map((item) => item.confirmation) },
  }) : null;
  return panel(titleKey, chart ? '<div class="chart-name"><div class="legend">' + dots(keys) + '</div>' +
    button('downloadChart', 'saveSvg', 'data-chart="' + id + '"') + '</div>' + chart :
    '<p class="muted">' + e(t('noChart')) + '</p>');
}

function parameterFields(base, limits, values = base) {
  return '<div class="sweep">' + Object.keys(base).map((name) => {
    const [min, max] = limits[name];
    const label = { a: 'A · ' + t('contrast'), b: 'B · ' + t('contrast'), radius: 'B · r (px)',
      sigma: 'A/B · σ (px)', g_sigma: 'G · σ (px)', g_rough_contrast: 'G · ' + t('gRoughContrast'),
      g_slope_min: 'G · ' + t('gSlope') }[name];
    return '<label class="field">' + e(label) + '<input required name="' + name +
      '" type="number" value="' + e(values[name]) + '" min="' + min + '" max="' + max +
      '" step="' + (name === 'radius' ? '1' : 'any') + '" ' + (state.busy ? 'disabled' : '') + '></label>';
  }).join('') + '</div>';
}

function intervalLabel(first, second) {
  return date(first?.time) + ' → ' + date(second?.time);
}

function sensitivitySignature(intervals) {
  return JSON.stringify(intervals.filter(({ confirmed }) => confirmed)
    .map(({ previous, current, confirmation }) => [confirmation,
      ...[previous, current].map(({ frame, result }) => [
        frame.id, frame.tai_day, result.disk_x, result.disk_y, result.fraction,
      ])]));
}

async function runSensitivity(proposed, reset = false) {
  const trackId = state.track;
  const previous = state.sensitivity.get(trackId);
  const intervals = timeline().intervals.filter(({ confirmed }) => confirmed);
  if (!intervals.length) throw new Error('oneFrame');
  const first = intervals[0].previous.result;
  const base = first.settings;
  const trials = reset ? [] : [...(previous?.trials ?? [])];
  try {
    if (proposed) {
      const signature = settingKey(proposed);
      if ([base, ...trials].some((item) => settingKey(item) === signature)) {
        throw new Error('duplicateSettings');
      }
      trials.push(proposed);
    }
    const ids = new Set(intervals.flatMap(({ previous, current }) => [previous.frame.id, current.frame.id]));
    const targets = new Map([...ids].map((id) => [id, { ...state.selections[id] }]));
    const analyses = {};
    for (const id of ids) {
      const response = await requestAnalysis(id, trials, null, targets.get(id));
      analyses[id] = response;
    }
    const sample = analyses[ids.values().next().value];
    const returned = [sample.settings, ...sample.variants.map(({ settings }) => settings)];
    state.sensitivity.set(trackId, { intervals, trials, settings: returned, analyses,
      signature: sensitivitySignature(intervals), focused: previous?.focused });
    state.sensitivityErrors.delete(trackId);
  } catch (error) {
    state.sensitivityErrors.set(trackId, errorText(error));
    throw error;
  }
}

function sensitivityPanel(series) {
  const confirmed = series.intervals.filter((item) => item.confirmed);
  const run = state.sensitivity.get(state.track);
  const error = state.sensitivityErrors.get(state.track);
  const previous = !!run && (run.signature !== sensitivitySignature(series.intervals) || !!error);
  const notice = previous || error ? '<p class="warn previous-result" role="status">' +
    e([previous ? t('previousResult') : '', error || (previous ? t('matchesChanged') : '')].filter(Boolean).join(' ')) +
    '</p>' : '';
  const row = confirmed[0]?.previous.result;
  const ready = !!row && !state.busy;
  const form = row ? '<form id="rateTrial" class="stack">' +
    parameterFields(row.settings, row.settings_limits, run?.trials.at(-1) || row.settings) +
    '<div class="actions"><button type="submit" class="primary" ' +
    (ready && (run?.trials.length ?? 0) < row.max_variants ? '' : 'disabled') + '>' + e(t('addRateTrial')) +
    '</button>' + actionButton('runSensitivity', 'runSensitivity', ready) +
    actionButton('resetSensitivity', 'resetSensitivity', ready && !!run?.trials.length) + '</div></form>' :
    '<p class="muted">' + e(t('oneFrame')) + '</p>';
  const content = run ? sensitivityResults(run, previous) : '';
  return panel('rateSensitivity', '<p class="muted">' + e(t('rateSensitivityNote')) +
    '</p>' + notice + form + content);
}

function sensitivityResults(run, previous) {
  const output = makeSensitivity(run.intervals, run.analyses, run.settings, state.track, state.unit);
  const chosen = output.intervals.find((row) => row.id === run.focused) || output.intervals[0];
  const options = output.intervals.map(({ id, first, second }) => '<option value="' + e(id) + '" ' +
    (chosen.id === id ? 'selected' : '') + '>' + e(intervalLabel(output.frames[first], output.frames[second])) +
    '</option>').join('');
  const intervalMenu = '<label class="field">' + e(t('interval')) +
    '<select name="rateInterval">' + options + '</select></label>';
  const summary = (names, label, rateUnit) => {
    const rows = names.map((name) => {
      const stats = chosen.stats[name];
      return [dots([name]), ...[stats.min, stats.max, stats.median, stats.spread].map((n) => e(num(n, 6))),
        e(stats.positive), e(stats.negative), e(stats.zero), e(stats.missing),
        stats.signChange ? '<span class="warn">' + e(t('signFlips')) + '</span>' : '—'];
    });
    const heads = [t('method'), t('minimum'), t('maximum'), t('median'), t('spreadRate'),
      '+', '−', '0', t('notEvaluable'), t('signChange')];
    return panel(label, '<small>' + e(rateUnit) + '</small>' + table(heads, rows) +
      (rangeChart(chosen.stats, names, t(label), rateUnit, num) || '<p class="muted">' + e(t('noChart')) + '</p>'));
  };
  const perTrial = chosen.trials.map(({ index, settings, rates }) => [
    index === 0 ? e(t('baseline')) : e(index),
    e(Object.entries(settings).map(([key, value]) => key + '=' + num(value, 6)).join(' · ')),
    ...[...methods, ...models].map((name) => {
      const row = rates[name];
      return finite(row.rate) ? e(num(row.rate, 6)) :
        '<span class="warn">' + e([row.from.reason ? '1: ' + t(row.from.detail || row.from.reason) : '',
          row.to.reason ? '2: ' + t(row.to.detail || row.to.reason) : '', !row.from.reason && !row.to.reason ? t(row.reason) : '']
          .filter(Boolean).join(' / ')) + '</span>';
    }),
  ]);
  return intervalMenu + '<p class="mono">Δt = ' + e(num(chosen.dt, 8)) + ' ' + e(t('day')) +
    '</p><small>' + e(t('rangeChartLegend')) + '</small><div class="columns">' +
    summary(methods, 'segmentationRates', output.unit + '/' + t('day')) +
    summary(models, 'calibratedRates', 'MSH/' + t('day')) + '</div>' +
    '<details><summary>' + e(t('rateDetails')) + '</summary>' +
    table([t('trial'), t('rateParameters'), ...methods, ...models], perTrial) + '</details>' +
    '<div class="actions">' + actionButton('rateCsv', 'saveRateCsv') +
    actionButton('rateJson', 'saveRateJson') + (previous ? '<small>' + e(t('previousResult')) + '</small>' : '') + '</div>';
}

function downloadSensitivity(kind) {
  const run = state.sensitivity.get(state.track);
  if (!run) return;
  const output = makeSensitivity(run.intervals, run.analyses, run.settings, state.track, state.unit);
  const previous = !!state.sensitivityErrors.get(state.track) || run.signature !== sensitivitySignature(timeline().intervals);
  const name = 'sunspot-' + safeName(state.track) + '-sensitivity';
  if (kind === 'rateCsv') {
    const rows = sensitivityRows(output).map((row) => ({ ...row, previous_result: previous }));
    download(csv(rows), name + '.csv', 'text/csv;charset=utf-8');
  } else {
    download(JSON.stringify({ ...output, previous_result: previous }, null, 2), name + '.json', 'application/json');
  }
}

function trackMutation(task) {
  if (state.busy) return;
  try {
    task();
    for (const [trackId, run] of state.sensitivity) {
      if (run.signature !== sensitivitySignature(timeline(trackId).intervals)) {
        state.sensitivity.delete(trackId);
        state.sensitivityErrors.delete(trackId);
      }
    }
    resetComparisonError();
  } catch (error) {
    state.comparison.error = error.message;
  }
  render();
}

function resetComparisonError() {
  state.comparison.error = null;
}

function comparisonPanel(measured) {
  const draft = state.comparison;
  const select = (name, label) => '<label class="field">' + e(t(label)) +
    '<select name="' + name + '" ' + (state.busy ? 'disabled' : '') + '><option value="">—</option>' +
    measured.map((frame) => {
      const row = state.results[frame.id];
      return '<option value="' + e(frame.id) + '" ' + (draft[name] === frame.id ? 'selected' : '') + '>' +
        e(date(frame.time) + ' · ' + frame.name + ' · ' + frame.id +
          (row.catalog_id ? ' · ' + row.catalog_id : '')) + '</option>';
    }).join('') + '</select></label>';
  const picture = (id, label) => {
    const row = state.results[id];
    if (!row) return '';
    const assigned = state.tracking.assignments.get(id);
    return panel(label,
      '<div class="comparison-preview"><canvas data-compare-frame="' + e(id) +
      '" aria-label="' + e(t(label) + ' · ' + id) + '"></canvas></div>' +
      definition([['observationId', id], ['catalogId', row.catalog_id], ['sourceSpotId', row.source_spot_id],
        ['trackId', assigned], ['time', date(row.observation.time)],
        ['position', num(row.disk_x, 3) + ', ' + num(row.disk_y, 3) + ' px']]) +
      resultTable(row) + '<div class="actions">' +
      button('assignTrack', assigned ? 'moveTrack' : 'assignTrack', 'data-observation="' + e(id) +
        '" ' + (state.busy ? 'disabled' : '')) +
      (assigned ? button('detachTrack', 'detachTrack', 'data-observation="' + e(id) +
        '" ' + (state.busy ? 'disabled' : '')) : '') + '</div>');
  };
  return panel('manualTrack', '<p class="muted">' + e(t('manualTrackNote')) +
    '</p><div class="sweep">' + select('first', 'firstObservation') + select('second', 'secondObservation') +
    field('draftTrack', 'text', draft.track, 'maxlength="100" ' + (state.busy ? 'disabled' : '')) + '</div>' +
    (draft.error ? '<p class="warn match-error" role="status">' + e(t(draft.error)) + '</p>' : '') +
    '<div class="match-pictures">' + picture(draft.first, 'firstObservation') +
    picture(draft.second, 'secondObservation') + '</div>' +
    (draft.first && draft.second ? '<div class="actions">' +
      button('confirmTrackPair', 'confirmTrackPair', 'disabled class="primary"') +
      actionButton('rejectTrackPair', 'rejectTrackPair', !state.busy) + '</div>' : ''));
}

function mountComparison() {
  const canvases = [...main.querySelectorAll('canvas[data-compare-frame]')];
  const confirm = main.querySelector('[data-action=confirmTrackPair]');
  for (const canvas of canvases) {
    const id = canvas.dataset.compareFrame;
    const row = state.results[id];
    const crop = availablePatch(row);
    const shown = mountViewer(canvas, {
      url: crop ? patchUrl(row, id) : apiFrame(id) + '/image',
      width: crop ? 101 : row.observation.width, height: crop ? 101 : row.observation.height,
      methods: crop ? row.methods : null, enabled: { A: true, B: true, G: true },
      target: crop ? null : { x: row.x, y: row.y },
      contrast: 1, brightness: 1, zoom: 1, dx: 0, dy: 0,
      onReady: () => {
        if (!canvas.isConnected) return;
        canvas.dataset.ready = 'true';
        if (confirm && !state.busy && canvases.length === 2 && canvases.every((c) => c.dataset.ready)) {
          confirm.disabled = false;
        }
      },
      onError: () => notify(t('imageError')),
    });
    comparisonViewers.push(shown);
  }
}

function showEvolution() {
  const measured = state.frames.filter((frame) => !!state.results[frame.id]);
  if (!measured.length) return title('evolution') + panel('linkRows', e(t('missingSeries')));
  const tracks = [...new Set(state.tracking.assignments.values())];
  if (!tracks.includes(state.track)) state.track = tracks[0] ?? '';
  const filters = '<label class="field">' + e(t('trackId')) + '<select name="track">' +
    (tracks.length ? tracks.map((track) => '<option ' + (track === state.track ? 'selected ' : '') +
      'value="' + e(track) + '">' + e(track) + '</option>').join('') : '<option value="">—</option>') +
    '</select></label><label class="field">' + e(t('units')) + '<select name="unit"><option value="msh"' +
    (state.unit === 'msh' ? ' selected' : '') + '>MSH</option><option value="px"' +
    (state.unit === 'px' ? ' selected' : '') + '>px²</option></select></label>';
  const series = timeline();
  const summary = series.intervals.map(({ previous, current, confirmed, confirmation, dt, opposite }) => [
    e(intervalLabel(previous.frame, current.frame)),
    e(previous.frame.id + ' → ' + current.frame.id), e(num(dt, 6)),
    confirmed ? e(t(confirmation.method)) + ' ' + button('undoTrackPair', 'undoTrackPair',
      'data-link="' + e(pairKey(previous.frame, current.frame)) + '" ' + (state.busy ? 'disabled' : '')) :
      e(t(dt === 0 ? 'duplicateTime' : 'awaitingMatch')),
    opposite ? '<span class="warn">' + e(t('opposite')) + '</span>' : '—',
  ]);
  return title('evolution', filters) + '<div class="stack">' + comparisonPanel(measured) + panel('linkRows',
    (summary.length ? table([t('interval'), t('observationId'), 'Δt, ' + t('day'), t('confirm'), t('status')], summary) :
      '<p class="muted">' + e(t('oneFrame')) + '</p>') +
    (state.track ? '<div class="actions">' + button('series', 'saveSeries') +
      button('seriesJson', 'saveTrackJson') + '</div>' : '') +
    (state.frames.some((data) => !finite(data.tai_day)) ? '<small>' + e(t('excludedTime')) + '</small>' : '')) +
    '<div class="columns">' +
    chartBlock('area', 'areaChart', series.rows, state.unit === 'msh' ? [...methods, 'T'] : methods, unit()) +
    chartBlock('rate', 'rateChart', series.intervals, methods, unit() + '/' + t('day'), false) +
    chartBlock('difference', 'differenceChart', series.rows, pairMethods.map((pair) => pair.join('−')), unit()) +
    chartBlock('models', 'modelChart', series.rows, models, 'MSH') + '</div>' + sensitivityPanel(series) + '</div>';
}

function showReliability() {
  const row = result();
  if (!row) return title('reliability') + analysisBanner() + panel('measurement', e(t('noSelection')));
  const flags = row.warnings.map((key) => t(key === row.area_reason && row.area_reason_detail ? row.area_reason_detail : key));
  for (const key of methods) {
    const method = row.methods[key];
    if (method.status !== 'ok') flags.push(key + ' · ' + t(method.reason || method.status));
  }
  for (const interval of timeline().intervals.filter((item) => item.opposite)) {
    flags.push(t('opposite') + ' · ' + date(interval.previous.frame.time) + ' → ' + date(interval.current.frame.time));
  }
  const form = '<form id="trial">' + parameterFields(row.settings, row.settings_limits,
    row.variants.at(-1)?.settings || row.settings) +
    '<div class="actions"><button type="submit" class="primary" ' +
    (state.busy || row.variants.length >= row.max_variants ? 'disabled' : '') +
    '>' + e(t('addTrial')) + '</button>' + actionButton('resetTrials', 'reset', !state.busy && row.variants.length > 0) +
    '</div></form>';
  const all = [row.methods, ...row.variants];
  const ranges = methods.map((key) => {
    const display = (unitKey) => {
      const values = all.map((record) => record[key][unitKey]).filter(finite);
      return values.length ? num(Math.min(...values)) + ' – ' + num(Math.max(...values)) : '—';
    };
    return [dots([key]), e(display('px')), e(display('msh'))];
  });
  const trials = row.variants.map((record, i) => [
    String(i + 1), e(JSON.stringify(record.settings)),
    ...methods.map((key) => {
      const method = record[key];
      return e(finite(method.px) ? num(method.px) + ' px² / ' + num(method.msh) + ' MSH' : t(method.reason));
    }),
  ]);
  return title('reliability') + analysisBanner() + '<div class="wide stack">' +
    panel('measurement', resultTable(row, false) + definition([
      ['spread', (finite(row.disagreement_msh) ? num(row.disagreement_msh) + ' MSH' : '—')],
      ['QUALITY', row.observation.quality], ['μ', num(row.position.mu, 4)], ['neighbourCount', row.neighbours],
    ]) + (flags.length ? '<ul class="warn">' + flags.map((flag) => '<li>' + e(flag) + '</li>').join('') +
      '</ul>' : '<p class="muted">' + e(t('noWarnings')) + '</p>') +
    '<form id="threshold" class="actions">' + field('area_threshold', 'number', state.threshold[state.id],
      'min="0.001" step="any" placeholder="' + e(t('optional')) + '"') +
    '<button ' + (state.busy ? 'disabled' : '') + '>' + e(t('evaluate')) + '</button></form>') +
    panel('experiment', '<small>' + e(t('experimentNote')) + '</small>' + form +
      table([t('range'), 'px²', 'MSH'], ranges) +
      (trials.length ? table([t('trial'), t('rateParameters'), ...methods], trials) : '')) + '</div>';
}

function bars(records) {
  const max = Math.max(...records.map((item) => item.mae), 1);
  return '<svg class="study-chart" viewBox="0 0 480 150" role="img" aria-label="' + e(t('statistical')) +
    '" xmlns="http://www.w3.org/2000/svg"><title>' + e(t('statistical')) +
    '</title><g fill="currentColor" font-family="system-ui, sans-serif" font-size="15">' +
    records.map((item, i) => {
      const y = 16 + i * 41;
      return '<text x="2" y="' + (y + 16) + '">' + item.method + '</text><rect x="34" y="' + y +
        '" width="' + (item.mae / max * 345) + '" height="22" rx="3" fill="' + COLORS[item.method] +
        '"/><text x="398" y="' + (y + 16) + '">' + e(num(item.mae)) + '</text>';
    }).join('') + '</g></svg>';
}

function showResearch() {
  const page = state.research;
  if (!page) return title('research') + panel('statistical', e(t(state.researchError || 'working')));
  if (!page.available) return title('research') + panel('statistical', e(t('research_unavailable')));
  const tables = ['area', 'rate'].map((kind) =>
    panel(kind === 'area' ? 'areaStudy' : 'rateStudy', bars(page.metrics.filter((item) => item.kind === kind))));
  const experiments = page.experiments.filter((row) => ['neighbor', 'isolated_mixed'].includes(row.case)).map((row) =>
    [e(t(row.case)), e(row.contrast), e(num(row.n)),
      e(num(row.effect) + ' [' + num(row.lo) + '; ' + num(row.hi) + ']')]);
  const calibration = page.calibration.filter((row) => row.source === 'ground').map((row) => [
    e(row.month), e(t(row.kind === 'area' ? 'areaStudy' : 'rateStudy')), e(num(row.n)),
    e(num(row.effect) + ' [' + num(row.lo) + '; ' + num(row.hi) + ']'),
  ]);
  return title('research') + '<div class="wide stack">' + panel('statistical',
    '<p class="muted">' + e(t('studyNote')) + '</p><div class="columns">' + tables.join('') + '</div>') +
    panel('agreement', '<p>' + e(t('studyCalibration')) + '</p>' +
      table([t('studyPeriod'), t('units'), 'n', 'M2 − M1'], calibration)) +
    panel('studyArtificial', '<p class="muted">' + e(t('studyArtificialNote')) + '</p>' +
      table([t('experiment'), t('method'), t('syntheticN'), t('syntheticEffect')], experiments) +
      '<small><code>' + e(page.source) + '</code></small>') + '</div>';
}

function showExport() {
  const row = result();
  const measured = Object.values(state.results);
  return title('export') + analysisBanner() + '<div class="wide">' + panel('measurement', (row ? resultTable(row, false) :
    '<p class="muted">' + e(t('noSelection')) + '</p>') +
    '<div class="actions">' + actionButton('measurements', 'saveMeasurements', !!row) +
    actionButton('series', 'saveSeries', !!(state.tracking.assignments.get(state.id) || state.track)) + actionButton('png', 'savePng', availablePatch(row)) +
    actionButton('json', 'saveJson', !!row) + actionButton('html', 'saveHtml', !!row) +
    actionButton('toEvolution', 'evolution', measured.length > 0) + '</div>') + '</div>';
}

function download(content, name, mime) {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

function safeName(value) {
  return String(value || 'spot').replace(/[^\p{L}\d._-]/gu, '_').slice(0, 60);
}

function imageData(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

async function downloadSelection(kind) {
  const row = result(), name = 'sunspot-' + safeName(row?.spot);
  const units = { px: 'px²', msh: 'MSH', time: 'UTC', rate: 'MSH/day' };
  const display = { brightness: state.brightness, contrast: state.contrast, enabled: state.contours };
  const trackId = row && state.tracking.assignments.get(row.observation_id);
  const metadata = { ...row, track_id: trackId ?? null,
    confirmations: [...state.tracking.confirmations.values()].filter((link) =>
      link.first_id === row?.observation_id || link.last_id === row?.observation_id),
    units, display, previous_result: previousVisible() };
  if (kind === 'measurements') {
    download(csv(measurementRows([metadata]).map((record) => ({ ...record, previous_result: previousVisible() }))), name + '-measurements.csv', 'text/csv;charset=utf-8');
  } else if (kind === 'series' || kind === 'seriesJson') {
    const track = section() === 'evolution' ? state.track : trackId || state.track;
    const series = timeline(track);
    const rows = seriesRows(series, track, state.unit);
    const base = 'sunspot-' + safeName(track) + '-series';
    if (kind === 'series') download(csv(rows), base + '.csv', 'text/csv;charset=utf-8');
    else download(JSON.stringify({ track_id: track, rows }, null, 2), base + '.json', 'application/json');
  } else if (kind === 'json') {
    download(JSON.stringify(metadata, null, 2), name + '.json', 'application/json');
  } else {
    let image = '';
    if (availablePatch(row)) {
      const blob = await overlayPng(patchUrl(row), row.methods, display.enabled, display.brightness, display.contrast);
      const png = pngWithMetadata(blob, metadata);
      if (kind === 'png') {
        download(png, name + '-contours.png', 'image/png');
        return;
      }
      image = '<img width="404" height="404" src="' + await imageData(png) + '" alt="' + e(t('contour')) + '">';
    }
    const report = '<!doctype html><html lang="' + state.lang + '"><meta charset="utf-8"><title>' + e(name) +
      '</title><style>body{font:16px/1.5 system-ui;margin:2rem auto;max-width:900px;padding:0 1rem}table{border-collapse:collapse}' +
      'td,th{padding:.5rem;border:1px solid #bbb;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere}img{max-width:100%;height:auto}' +
      '</style><h1>Sunspot Lab · ' + e(row.spot) + '</h1><p>' + e((row.observation.source ?? '—') + ' · ' +
      (row.observation.time ?? '—') + ' · v' + row.version) + '</p>' + resultTable(row, false) + image +
      (previousVisible() ? '<p>' + e(t('previousResult')) + '</p>' : '') +
      '<h2>' + e(t('metadata')) + '</h2><pre>' + e(JSON.stringify(metadata, null, 2)) + '</pre></html>';
    download(report, name + '.html', 'text/html;charset=utf-8');
  }
}

function render() {
  viewer?.destroy();
  viewer = null;
  for (const active of comparisonViewers) active.destroy();
  comparisonViewers = [];
  const tab = section();
  document.documentElement.lang = state.lang;
  document.documentElement.dataset.theme = state.theme;
  document.querySelector('#theme').setAttribute('aria-label', t('theme'));
  document.querySelector('#language').textContent = state.lang === 'ru' ? 'EN' : 'RU';
  document.querySelector('#navigation').innerHTML = sections.map((key) => '<a href="#' + key +
    '"' + (tab === key ? ' aria-current="page"' : '') + '>' + e(t(key)) + '</a>').join('');
  if (tab === 'observations' || tab === 'analysis') {
    main.innerHTML = showWorkspace(tab);
    activateViewer(tab);
  } else if (tab === 'evolution') {
    main.innerHTML = showEvolution();
    mountComparison();
  } else if (tab === 'reliability') {
    main.innerHTML = showReliability();
  } else if (tab === 'research') {
    main.innerHTML = showResearch();
    if (!state.research && !state.researchError && !state.researchRequest) {
      state.researchRequest = api('/api/research').then((rows) => { state.research = rows; })
        .catch((error) => { state.researchError = error.message; })
        .finally(() => { if (section() === 'research') render(); });
    }
  } else {
    main.innerHTML = showExport();
  }
}

async function importFiles(files) {
  const errors = [];
  let latest;
  for (const file of files) {
    try {
      const data = await api('/api/upload?name=' + encodeURIComponent(file.name), {
        method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: file,
      });
      addFrame(data);
      latest = data.id;
    } catch (error) {
      errors.push(file.name + ' · ' + t(error.message));
    }
  }
  if (latest) {
    state.id = latest;
    go('observations');
  }
  if (errors.length) throw new Error(errors.join(' | '));
}

document.querySelector('#files').addEventListener('change', (event) => {
  const files = [...event.target.files];
  event.target.value = '';
  if (files.length) operation(() => importFiles(files));
});
document.querySelector('#theme').addEventListener('click', () => {
  state.theme = state.theme === 'dark' ? 'light' : 'dark';
  localStorage.setItem('sunspot.theme', state.theme);
  render();
});
document.querySelector('#language').addEventListener('click', () => {
  state.lang = state.lang === 'ru' ? 'en' : 'ru';
  localStorage.setItem('sunspot.lang', state.lang);
  render();
});
window.addEventListener('hashchange', render);
main.addEventListener('dragover', (event) => {
  if (event.dataTransfer.types.includes('Files') && event.target.closest('#stage')) {
    event.preventDefault();
    event.target.closest('#stage').classList.add('dragover');
  }
});
main.addEventListener('dragleave', (event) => event.target.closest('#stage')?.classList.remove('dragover'));
main.addEventListener('drop', (event) => {
  const stage = event.target.closest('#stage');
  if (!stage) return;
  event.preventDefault();
  stage.classList.remove('dragover');
  if (event.dataTransfer.files.length) operation(() => importFiles([...event.dataTransfer.files]));
});

main.addEventListener('click', (event) => {
  const trigger = event.target.closest('button[data-action]');
  if (!trigger) return;
  const action = trigger.dataset.action;
  if (action === 'upload') document.querySelector('#files').click();
  if (action === 'demo') operation(openDemo);
  if (action === 'activate' && !state.busy) { state.id = trigger.dataset.id; render(); }
  if (action === 'openLibrary') {
    const id = document.querySelector('#library').value;
    if (id) operation(() => openFrame(id));
  }
  if (action === 'toObservations') go('observations');
  if (action === 'toEvolution') go('evolution');
  if (action === 'pickRef') selectPoint(0, 0, true);
  if (action === 'analyze') operation(() => analyze(state.variants[state.id], true));
  if (action === 'resetTrials') operation(() => analyze([]));
  if (action === 'runSensitivity') operation(() => runSensitivity());
  if (action === 'resetSensitivity') operation(() => runSensitivity(null, true));
  if (action === 'rateCsv' || action === 'rateJson') downloadSensitivity(action);
  if (action === 'confirmTrackPair') trackMutation(() => {
    const { first, second, track } = state.comparison;
    state.track = confirmPair(state.tracking, state.frames, state.results, first, second, track).track_id;
  });
  if (action === 'rejectTrackPair') trackMutation(() => { state.comparison.second = ''; });
  if (action === 'undoTrackPair') trackMutation(() => state.tracking.confirmations.delete(trigger.dataset.link));
  if (action === 'assignTrack') trackMutation(() => {
    state.track = assignObservation(state.tracking, state.frames, trigger.dataset.observation, state.comparison.track);
  });
  if (action === 'detachTrack') trackMutation(() => forgetObservation(state.tracking, trigger.dataset.observation));
  if (action === 'zoomIn') viewer?.zoom(1.3);
  if (action === 'zoomOut') viewer?.zoom(1 / 1.3);
  if (action === 'reset') viewer?.reset();
  if (action === 'downloadChart') {
    download(state.charts[trigger.dataset.chart], 'sunspot-' + trigger.dataset.chart + '.svg', 'image/svg+xml');
  }
  if (['measurements', 'series', 'seriesJson', 'png', 'json', 'html'].includes(action)) {
    downloadSelection(action).catch(() => notify(t('requestError')));
  }
});
main.addEventListener('input', ({ target }) => {
  const { name, value } = target;
  if (name === 'brightness' || name === 'contrast') {
    state[name] = Number(value);
    if (view) view[name] = state[name];
    document.querySelector('#' + name + 'Out').textContent = Math.round(state[name] * 100) + '%';
    viewer?.draw();
  }
  if (name === 'draftTrack') state.comparison.track = value;
  if (['spot', 'catalogId', 'catalogueTotal', 'catalogueUmbra'].includes(name) && selection() && !state.busy) {
    const fields = { spot: 'spot', catalogId: 'catalog_id', catalogueTotal: 'total', catalogueUmbra: 'umbra' };
    selection()[fields[name]] = name === 'spot' ? value : name === 'catalogId' ? value || null :
      target.validity.badInput ? 'invalid' : value === '' ? null : Number(value);
    delete state.results[state.id];
    delete state.analysisErrors[state.id];
    invalidateLinks(state.id);
  }
});
main.addEventListener('change', ({ target }) => {
  const { name, value, checked } = target;
  if (name === 'contour') {
    state.contours[value] = checked;
    viewer?.draw();
  }
  if (target.id === 'library') state.libraryChoice = value;
  if (name === 'track' || name === 'unit') { state[name] = value; render(); }
  if (name === 'rateInterval') { state.sensitivity.get(state.track).focused = value; render(); }
  if (name === 'first' || name === 'second') {
    state.comparison[name] = value;
    resetComparisonError();
    render();
  }
});
main.addEventListener('submit', (event) => {
  event.preventDefault();
  const fields = new FormData(event.target);
  if (event.target.id === 'rateTrial') {
    const trial = Object.fromEntries([...fields].map(([key, value]) => [key, Number(value)]));
    operation(() => runSensitivity(trial));
  }
  if (event.target.id === 'trial') {
    const trial = Object.fromEntries([...fields].map(([key, value]) => [key, Number(value)]));
    operation(() => analyze([...(state.variants[state.id] ?? []), trial]));
  }
  if (event.target.id === 'threshold') {
    const value = fields.get('area_threshold');
    operation(() => analyze(state.variants[state.id], false, value === '' ? null : Number(value)));
  }
});

render();
api('/api/library').then(async (rows) => {
  const first = rows.find((row) => row.dataset === 'reference');
  if (first && !state.id && !state.busy) {
    await openFrame(first.id, false);
    if (!state.id && !state.busy) state.id = first.id;
  }
  state.library = rows;
  render();
}).catch((error) => notify(t(error.message)));
