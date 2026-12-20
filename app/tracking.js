export const MANUAL_VISUAL = 'manual_visual';

export function createTracking() {
  return { assignments: new Map(), confirmations: new Map() };
}

export const pairKey = (a, b) => a.id + '/' + b.id;
export const validRateArea = (value) => Number.isFinite(value) && value > 0;
const timeOrder = (a, b) => a.tai_day - b.tai_day || a.id.localeCompare(b.id);

export function trackFrames(frames, assignments, trackId) {
  return frames.filter((frame) => assignments.get(frame.id) === trackId && Number.isFinite(frame.tai_day))
    .sort(timeOrder);
}

export function forgetObservation(tracking, id) {
  for (const [key, link] of tracking.confirmations) {
    if (link.first_id === id || link.last_id === id) tracking.confirmations.delete(key);
  }
  tracking.assignments.delete(id);
}

export function trackName(input) {
  const name = input.trim();
  if (!name || name.length > 100) throw new Error('invalidTrackId');
  return name;
}

function checkTimeSlot(tracking, frames, id, trackId) {
  const frame = frames.find((entry) => entry.id === id);
  if (!Number.isFinite(frame?.tai_day)) throw new Error('missing_time');
  if (trackFrames(frames, tracking.assignments, trackId)
      .some((other) => other.id !== id && other.tai_day === frame.tai_day)) {
    throw new Error('duplicateTime');
  }
  return frame;
}

function discardNonAdjacent(tracking, frames, trackId) {
  const ordered = trackFrames(frames, tracking.assignments, trackId);
  const adjacent = new Set(ordered.slice(1).map((current, i) => pairKey(ordered[i], current)));
  for (const [key, link] of tracking.confirmations) {
    if (link.track_id === trackId && !adjacent.has(key)) tracking.confirmations.delete(key);
  }
}

export function assignObservation(tracking, frames, id, input) {
  const trackId = trackName(input);
  const old = tracking.assignments.get(id);
  if (old === trackId) return trackId;
  checkTimeSlot(tracking, frames, id, trackId);
  forgetObservation(tracking, id);
  tracking.assignments.set(id, trackId);
  discardNonAdjacent(tracking, frames, trackId);
  return trackId;
}

export function confirmPair(tracking, frames, measurements, firstId, secondId, input) {
  const trackId = trackName(input);
  if (firstId === secondId) throw new Error('sameObservation');
  if (!measurements[firstId] || !measurements[secondId]) throw new Error('missingSeries');
  const first = checkTimeSlot(tracking, frames, firstId, trackId);
  const second = checkTimeSlot(tracking, frames, secondId, trackId);
  if (first.tai_day === second.tai_day) throw new Error('duplicateTime');
  if ([firstId, secondId].some((id) => tracking.assignments.has(id) && tracking.assignments.get(id) !== trackId)) {
    throw new Error('differentTrack');
  }
  const [early, late] = [first, second].sort(timeOrder);
  if (trackFrames(frames, tracking.assignments, trackId)
      .some(({ tai_day }) => early.tai_day < tai_day && tai_day < late.tai_day)) {
    throw new Error('notAdjacent');
  }
  tracking.assignments.set(firstId, trackId);
  tracking.assignments.set(secondId, trackId);
  discardNonAdjacent(tracking, frames, trackId);
  const key = pairKey(early, late);
  if (!tracking.confirmations.has(key)) {
    tracking.confirmations.set(key, { track_id: trackId, first_id: early.id, last_id: late.id,
      method: MANUAL_VISUAL, confirmed_at: new Date().toISOString() });
  }
  return tracking.confirmations.get(key);
}
