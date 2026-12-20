
export const COLORS = { A: '#5d9aff', B: '#f89849', G: '#3bd2bd', M0: '#b394e8',
  M1: '#db88b5', M2: '#d3c85d', T: '#9b9fa7', 'A−B': '#80a9fc', 'A−G': '#49cdb4', 'B−G': '#ef9d59' };

export function imageFrom(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = reject;
    image.src = url;
  });
}

function drawContours(ctx, methods, enabled, x, y, scale) {
  ctx.lineWidth = Math.max(1.4, scale * .25);
  for (const [name, data] of Object.entries(methods ?? {})) {
    if (!enabled[name]) continue;
    ctx.strokeStyle = COLORS[name];
    for (const points of data.contours) {
      if (!points.length) continue;
      ctx.beginPath();
      points.forEach(([px, py], index) => {
        if (index) ctx.lineTo(x + scale * (px + .5), y + scale * (py + .5));
        else ctx.moveTo(x + scale * (px + .5), y + scale * (py + .5));
      });
      ctx.stroke();
    }
  }
}

export function mountViewer(canvas, view, onPick) {
  const ctx = canvas.getContext('2d');
  let image;
  let transform = { x: 0, y: 0, scale: 1 };
  let pointer;
  const draw = () => {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const dpr = devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#0c0d0f';
    ctx.fillRect(0, 0, width, height);
    if (!image) return;
    const scale = Math.min((width - 20) / view.width, (height - 20) / view.height) * view.zoom;
    const x = (width - view.width * scale) / 2 + view.dx;
    const y = (height - view.height * scale) / 2 + view.dy;
    transform = { x, y, scale };
    ctx.imageSmoothingEnabled = scale < 2;
    ctx.filter = 'brightness(' + view.brightness + ') contrast(' + view.contrast + ')';
    ctx.drawImage(image, x, y, view.width * scale, view.height * scale);
    ctx.filter = 'none';
    drawContours(ctx, view.methods, view.enabled, x, y, scale);
    if (view.target && !view.methods) {
      const px = x + (view.target.x + .5) * scale, py = y + (view.target.y + .5) * scale;
      ctx.strokeStyle = '#fff1bb';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(px, py, 8, 0, 2 * Math.PI);
      ctx.moveTo(px - 13, py); ctx.lineTo(px - 5, py);
      ctx.moveTo(px + 5, py); ctx.lineTo(px + 13, py);
      ctx.moveTo(px, py - 13); ctx.lineTo(px, py - 5);
      ctx.moveTo(px, py + 5); ctx.lineTo(px, py + 13);
      ctx.stroke();
    }
  };
  const zoom = (factor, atX, atY) => {
    const rect = canvas.getBoundingClientRect();
    const cx = rect.width / 2, cy = rect.height / 2;
    const next = Math.min(20, Math.max(.4, view.zoom * factor));
    const ratio = next / view.zoom;
    view.dx = (view.dx + cx - atX) * ratio - cx + atX;
    view.dy = (view.dy + cy - atY) * ratio - cy + atY;
    view.zoom = next;
    draw();
  };
  canvas.addEventListener('wheel', (event) => {
    event.preventDefault();
    zoom(Math.exp(-event.deltaY * .0015), event.offsetX, event.offsetY);
  }, { passive: false });
  canvas.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || !image) return;
    pointer = { x: event.clientX, y: event.clientY, dx: view.dx, dy: view.dy, moved: false };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', (event) => {
    if (!pointer) return;
    const dx = event.clientX - pointer.x, dy = event.clientY - pointer.y;
    if (Math.hypot(dx, dy) > 4) pointer.moved = true;
    if (pointer.moved) {
      view.dx = pointer.dx + dx; view.dy = pointer.dy + dy;
      draw();
    }
  });
  canvas.addEventListener('pointerup', (event) => {
    if (pointer && !pointer.moved && onPick) {
      const rect = canvas.getBoundingClientRect();
      const x = (event.clientX - rect.left - transform.x) / transform.scale - .5;
      const y = (event.clientY - rect.top - transform.y) / transform.scale - .5;
      if (x >= -.5 && y >= -.5 && x < view.width - .5 && y < view.height - .5) {
        onPick(Math.max(0, x), Math.max(0, y));
      }
    }
    pointer = null;
  });
  canvas.addEventListener('pointercancel', () => { pointer = null; });
  const observer = new ResizeObserver(draw);
  observer.observe(canvas);
  imageFrom(view.url).then((value) => { image = value; draw(); view.onReady?.(); }).catch(() => {
    if (canvas.isConnected) view.onError();
  });
  return { draw, reset: () => { view.zoom = 1; view.dx = 0; view.dy = 0; draw(); },
    zoom: (factor) => zoom(factor, canvas.clientWidth / 2, canvas.clientHeight / 2),
    destroy: () => observer.disconnect() };
}

export async function overlayPng(url, methods, enabled, brightness, contrast) {
  const image = await imageFrom(url);
  const canvas = document.createElement('canvas');
  canvas.width = 808;
  canvas.height = 808;
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  ctx.filter = 'brightness(' + brightness + ') contrast(' + contrast + ')';
  ctx.drawImage(image, 0, 0, 808, 808);
  ctx.filter = 'none';
  drawContours(ctx, methods, enabled, 0, 0, 8);
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
}
