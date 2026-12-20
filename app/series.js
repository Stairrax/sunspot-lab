
import { COLORS } from './viewer.js';
import { MANUAL_VISUAL, pairKey, trackFrames, validRateArea } from './tracking.js';

export const finite = (value) => typeof value === 'number' && Number.isFinite(value);
export const methods = ['A', 'B', 'G'];
export const models = ['M0', 'M1', 'M2'];
export const pairMethods = [['A', 'B'], ['A', 'G'], ['B', 'G']];
export { pairKey };
export const escape = (raw) => String(raw ?? '').replace(/[&<>"']/g, (c) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

function area(result, key, unit) {
  const measured = result?.methods[key];
  return measured?.status === 'ok' && validRateArea(measured[unit]) ? measured[unit] : null;
}

export function makeSeries(frames, results, tracking, trackId, unit) {
  const rows = trackFrames(frames, tracking.assignments, trackId).map((frame) => {
    const result = results[frame.id] ?? null;
    const values = Object.fromEntries(methods.map((key) => [key, area(result, key, unit)]));
    for (const [a, b] of pairMethods) {
      values[a + '−' + b] = finite(values[a]) && finite(values[b]) ? values[a] - values[b] : null;
    }
    for (const model of models) {
      const value = result?.models[model];
      values[model] = !result?.model_reasons?.[model] && validRateArea(value) ? value : null;
    }
    values.T = unit === 'msh' ? result?.catalog_msh ?? null : null;
    return { frame, result, values, time: frame.tai_day, connected: false };
  });
  const intervals = rows.slice(1).map((current, i) => {
    const previous = rows[i];
    const dt = current.time - previous.time;
    const values = {};
    const link = tracking.confirmations.get(pairKey(previous.frame, current.frame));
    const confirmed = finite(dt) && dt > 0 && !!(previous.result && current.result &&
      link?.method === MANUAL_VISUAL && link.track_id === trackId &&
      link.first_id === previous.frame.id && link.last_id === current.frame.id);
    current.connected = confirmed;
    for (const key of methods.concat(models)) {
      const first = previous.values[key], second = current.values[key];
      const rate = confirmed && validRateArea(first) && validRateArea(second) ? (first - second) / dt : null;
      values[key] = finite(rate) ? rate : null;
    }
    const signs = methods.map((key) => values[key]).filter(finite);
    return { previous, current, dt, confirmed, confirmation: confirmed ? link : null, values,
      time: (previous.time + current.time) / 2,
      opposite: signs.some((v) => v > 0) && signs.some((v) => v < 0) };
  });
  return { rows, intervals };
}

export function lineChart({ rows, keys, unit, title, display, metadata = null, link = true }) {
  const width = 840, height = 285, left = 67, right = 22, top = 27, bottom = 49;
  const w = width - left - right, h = height - top - bottom;
  const active = rows.filter((row) => keys.some((key) => finite(row.values[key])));
  const values = active.flatMap((row) => keys.map((key) => row.values[key])).filter(finite);
  if (!values.length) return '';
  const domain = rows.map((row) => row.time);
  let minT = Math.min(...domain), maxT = Math.max(...domain);
  let minV = Math.min(...values), maxV = Math.max(...values);
  if (minT === maxT) { minT -= .5; maxT += .5; }
  const pad = (maxV - minV || Math.max(1, Math.abs(minV))) * .1;
  minV -= pad; maxV += pad;
  const x = (v) => left + (v - minT) * w / (maxT - minT);
  const y = (v) => top + (maxV - v) * h / (maxV - minV);
  const dark = document.documentElement.dataset.theme !== 'light';
  const fg = dark ? '#c1c7d0' : '#434b56', bg = dark ? '#191b1e' : '#fff', grid = dark ? '#373b43' : '#dfe2e6';
  let marks = '';
  for (let i = 0; i <= 4; i++) {
    const v = minV + (maxV - minV) * (i / 4), py = y(v);
    marks += '<path d="M' + left + ' ' + py + 'h' + w + '" stroke="' + grid + '"/>';
    marks += '<text x="' + (left - 8) + '" y="' + (py + 4) + '" text-anchor="end">' + escape(display(v, 2)) + '</text>';
    const vx = minT + (maxT - minT) * (i / 4), px = x(vx);
    const start = rows[0], end = rows.at(-1);
    const utc = (row) => row.frame ? Date.parse(row.frame.time) :
      (Date.parse(row.previous.frame.time) + Date.parse(row.current.frame.time)) / 2;
    const spread = end.time - start.time;
    const stamp = spread > 0 ? utc(start) + (vx - start.time) / spread * (utc(end) - utc(start)) :
      utc(start) + (vx - start.time) * 86400000;
    const date = new Date(stamp);
    marks += '<path d="M' + px + ' ' + top + 'v' + h + '" stroke="' + grid + '"/>';
    marks += '<text x="' + px + '" y="' + (top + h + 22) + '" text-anchor="middle">' +
      (Number.isFinite(date.valueOf()) ? date.toISOString().slice(5, 16).replace('T', ' ') : '—') + '</text>';
  }
  for (const key of keys) {
    const color = COLORS[key];
    rows.forEach((row, i) => {
      const value = row.values[key];
      if (!finite(value)) return;
      const previous = rows[i - 1];
      if (link && row.connected && previous && finite(previous.values[key])) {
        marks += '<path d="M' + x(previous.time) + ' ' + y(previous.values[key]) + 'L' + x(row.time) + ' ' + y(value) +
          '" stroke="' + color + '" stroke-width="2" fill="none"/>';
      }
      const stamp = row.frame?.time ?? (row.previous.frame.time + ' → ' + row.current.frame.time);
      marks += '<circle tabindex="0" cx="' + x(row.time) + '" cy="' + y(value) + '" r="4.3" fill="' + color +
        '"><title>' + escape(key + ' · ' + display(value, 4) + ' ' + unit + ' · ' + stamp) + '</title></circle>';
    });
  }
  return '<svg class="chart" xmlns="http://www.w3.org/2000/svg" width="' + width + '" height="' + height + '" viewBox="0 0 ' +
    width + ' ' + height + '" role="img" aria-label="' + escape(title) + '">' +
    '<title>' + escape(title) + '</title>' + (metadata ? '<metadata>' + escape(JSON.stringify(metadata)) + '</metadata>' : '') +
    '<rect width="100%" height="100%" fill="' + bg + '"/><g fill="' + fg + '" font-family="system-ui,sans-serif" font-size="12">' +
    '<text x="' + left + '" y="17">' + escape(unit) + '</text>' + marks + '<text x="' +
    (width - right) + '" y="' + (height - 7) + '" text-anchor="end">UTC</text></g></svg>';
}

export function csv(rows) {
  if (!rows.length) return '';
  const keys = [...new Set(rows.flatMap((row) => Object.keys(row)))];
  const quote = (raw) => {
    if (raw === null || raw === undefined) return '';
    const value = typeof raw === 'object' ? JSON.stringify(raw) : String(raw);
    const safe = typeof raw === 'string' && /^[\s]*[=+@-]/.test(value) ? "'" + value : value;
    return '"' + safe.replaceAll('"', '""') + '"';
  };
  return '\uFEFF' + [keys.map(quote).join(','), ...rows.map((row) =>
    keys.map((key) => quote(row[key])).join(','))].join('\r\n') + '\r\n';
}

export function measurementRows(results) {
  return results.flatMap((result) => Object.entries(result.methods).map(([method, row]) => ({
    version: result.version, spot: result.spot, observation_id: result.observation_id,
    source_spot_id: result.source_spot_id, source_record_id: result.source_record_id,
    catalog_id: result.catalog_id, catalog_record_id: result.catalog_record_id,
    track_id: result.track_id, source: result.observation.source,
    source_file: result.observation.origin, time_utc: result.observation.time, quality: result.observation.quality,
    x_zero_indexed: result.disk_x, y_zero_indexed: result.disk_y, mu: result.position.mu,
    method, status: row.status, reason: row.reason, msh_status: result.area_reason,
    area_px2: row.px, area_msh: row.msh, geometry: result.geometry,
    msh_status_detail: result.area_reason_detail, parameters: row.parameters,
    catalog_msh: result.catalog_msh, catalogue_S: result.fraction, calibration: result.calibration,
    M0_msh: result.models.M0, M1_msh: result.models.M1, M2_msh: result.models.M2,
  })));
}

export function seriesRows(timeline, trackId, unit) {
  const rowMetadata = (row) => ({
    version: row.result?.version ?? timeline.rows.find((item) => item.result)?.result.version, track_id: trackId, spot: row.result?.spot,
    observation_id: row.frame.id, source_spot_id: row.result?.source_spot_id,
    source_record_id: row.result?.source_record_id, catalog_id: row.result?.catalog_id,
    catalog_record_id: row.result?.catalog_record_id, unit: unit === 'px' ? 'px²' : 'MSH',
    source: row.frame.source, source_file: row.frame.origin, time_utc: row.frame.time,
    status: row.result ? Object.fromEntries(methods.map((m) => [m, row.result.methods[m].status])) : 'not_measured',
    parameters: row.result ? Object.fromEntries(methods.map((m) => [m, row.result.methods[m].parameters])) : null,
    geometry: row.result?.geometry, calibration_unit: 'MSH',
  });
  return timeline.rows.map((row, index) => {
    const interval = timeline.intervals[index - 1];
    const earlier = interval?.previous;
    return { ...rowMetadata(row), ...row.values, previous_time_utc: earlier?.frame.time,
      previous_source_file: earlier?.frame.origin, previous_status: earlier ? rowMetadata(earlier).status : null,
      previous_observation_id: earlier?.frame.id, previous_source_spot_id: earlier?.result?.source_spot_id,
      previous_source_record_id: earlier?.result?.source_record_id, previous_catalog_id: earlier?.result?.catalog_id,
      previous_catalog_record_id: earlier?.result?.catalog_record_id,
      elapsed_days: interval?.dt, confirmed_from_previous: interval?.confirmed ?? false,
      confirmation_method: interval?.confirmation?.method, confirmed_at: interval?.confirmation?.confirmed_at,
      D_units: unit === 'px' ? 'px²/day' : 'MSH/day', D_values: interval ? Object.fromEntries(methods.map((key) => [key, interval.values[key]])) : null,
      calibration_D_unit: 'MSH/day', calibration_D: interval ?
        Object.fromEntries(models.map((key) => [key, interval.values[key]])) : null };
  });
}

export function pngWithMetadata(png, metadata) {
  const encoder = new TextEncoder();
  const type = encoder.encode('iTXt');
  const data = encoder.encode('SunspotLab\0\0\0\0\0' + JSON.stringify(metadata));
  const chunk = new Uint8Array(12 + data.length);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, data.length);
  chunk.set(type, 4);
  chunk.set(data, 8);
  let crc = ~0;
  for (let i = 4; i < chunk.length - 4; i++) {
    crc ^= chunk[i];
    for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  }
  view.setUint32(chunk.length - 4, ~crc);
  return new Blob([png.slice(0, -12), chunk, png.slice(-12)], { type: 'image/png' });
}
