/* Hand-drawn item library. Every item is drawn in "face units":
   the face oval is centred at (0,0), ~150 wide and ~190 tall. */
'use strict';

const INK = '#2e2e2e';

/* ---------- colour helpers ---------- */
function hexRgb(h) {
  h = h.replace('#', '');
  if (h.length === 3) h = h.split('').map(c => c + c).join('');
  const n = parseInt(h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function rgbHex(r, g, b) {
  const c = v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0');
  return '#' + c(r) + c(g) + c(b);
}
function shade(hex, a) {
  const [r, g, b] = hexRgb(hex);
  return a < 0 ? rgbHex(r * (1 + a), g * (1 + a), b * (1 + a))
               : rgbHex(r + (255 - r) * a, g + (255 - g) * a, b + (255 - b) * a);
}
function mixHex(a, b, t = 0.5) {
  const A = hexRgb(a), B = hexRgb(b);
  return rgbHex(A[0] + (B[0] - A[0]) * t, A[1] + (B[1] - A[1]) * t, A[2] + (B[2] - A[2]) * t);
}
function rgba(hex, al) { const [r, g, b] = hexRgb(hex); return `rgba(${r},${g},${b},${al})`; }

/* ---------- pencil pen ---------- */
// fills path, then strokes it twice with a tiny offset -> sketchy pencil look
function pen(ctx, path, o = {}) {
  const lw = o.lw === undefined ? 5 : o.lw;
  if (o.fill) { ctx.fillStyle = o.fill; ctx.beginPath(); path(ctx); ctx.fill(o.rule || 'nonzero'); }
  if (lw > 0) {
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.strokeStyle = o.col || INK; ctx.lineWidth = lw;
    ctx.beginPath(); path(ctx); ctx.stroke();
    ctx.save(); ctx.globalAlpha *= 0.35; ctx.translate(1.8, -1.3); ctx.lineWidth = lw * 0.6;
    ctx.beginPath(); path(ctx); ctx.stroke(); ctx.restore();
  }
}
const ell = (x, y, rx, ry, rot = 0) => c => c.ellipse(x, y, rx, ry, rot, 0, Math.PI * 2);
const circ = (x, y, r) => ell(x, y, r, r);
function poly(pts, close = true) {
  return c => { c.moveTo(pts[0][0], pts[0][1]); for (let i = 1; i < pts.length; i++) c.lineTo(pts[i][0], pts[i][1]); if (close) c.closePath(); };
}
function smooth(c, pts) {
  c.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length - 1; i++) {
    const mx = (pts[i][0] + pts[i + 1][0]) / 2, my = (pts[i][1] + pts[i + 1][1]) / 2;
    c.quadraticCurveTo(pts[i][0], pts[i][1], mx, my);
  }
  const l = pts[pts.length - 1]; c.lineTo(l[0], l[1]);
}
function heartPath(x, y, s) {
  return c => {
    c.moveTo(x, y + s * 0.9);
    c.bezierCurveTo(x - s * 1.3, y + s * 0.1, x - s * 0.9, y - s * 0.95, x, y - s * 0.35);
    c.bezierCurveTo(x + s * 0.9, y - s * 0.95, x + s * 1.3, y + s * 0.1, x, y + s * 0.9);
  };
}
function starPath(x, y, R, r, n = 5, rot = -Math.PI / 2) {
  return c => {
    for (let i = 0; i < n * 2; i++) {
      const a = rot + i * Math.PI / n, rr = i % 2 ? r : R;
      const px = x + Math.cos(a) * rr, py = y + Math.sin(a) * rr;
      i ? c.lineTo(px, py) : c.moveTo(px, py);
    }
    c.closePath();
  };
}
function sparkle(ctx, x, y, s, col = '#fff') {
  pen(ctx, starPath(x, y, s, s * 0.25, 4, 0), { fill: col, lw: Math.max(1.5, s * 0.12) });
}
function diamond(ctx, x, y, s, col) {
  const p = [[x - s, y - s * 0.3], [x - s * 0.5, y - s * 0.8], [x + s * 0.5, y - s * 0.8], [x + s, y - s * 0.3], [x, y + s]];
  const g = ctx.createLinearGradient(x - s, y - s, x + s, y + s);
  g.addColorStop(0, shade(col, 0.55)); g.addColorStop(0.5, col); g.addColorStop(1, shade(col, -0.35));
  pen(ctx, poly(p), { fill: g, lw: Math.max(2, s * 0.13) });
  ctx.save(); ctx.globalAlpha = 0.55; ctx.strokeStyle = INK; ctx.lineWidth = Math.max(1, s * 0.06);
  ctx.beginPath(); ctx.moveTo(x - s, y - s * 0.3); ctx.lineTo(x + s, y - s * 0.3);
  ctx.moveTo(x - s * 0.5, y - s * 0.8); ctx.lineTo(x - s * 0.25, y - s * 0.3); ctx.lineTo(x, y + s);
  ctx.moveTo(x + s * 0.5, y - s * 0.8); ctx.lineTo(x + s * 0.25, y - s * 0.3); ctx.lineTo(x, y + s);
  ctx.stroke(); ctx.restore();
  ctx.fillStyle = 'rgba(255,255,255,.85)';
  ctx.beginPath(); ctx.ellipse(x - s * 0.4, y - s * 0.5, s * 0.16, s * 0.1, -0.5, 0, 7); ctx.fill();
}
function scribble(ctx, x, y, r, n = 5) { // little curls for curly texture
  ctx.save(); ctx.strokeStyle = 'rgba(0,0,0,.35)'; ctx.lineWidth = 2.2; ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const a = i * 2.4, cx = x + Math.cos(a) * r * 0.5, cy = y + Math.sin(a) * r * 0.5;
    ctx.moveTo(cx + r * 0.3, cy); ctx.arc(cx, cy, r * 0.3, 0, Math.PI * 1.6);
  }
  ctx.stroke(); ctx.restore();
}

/* ======================================================================
   HAIR
   ====================================================================== */
function hairPaint(ctx, it, y0, y1) {
  if (it.natural !== false) return it.color;
  const g = ctx.createLinearGradient(0, y0, 0, y1);
  const b = it.color2 || '#ff4fa3';
  g.addColorStop(0, it.color); g.addColorStop(0.45, mixHex(it.color, b, 0.5)); g.addColorStop(1, b);
  return g;
}
function strand(x0, y0, len, dx, wave, freq, ph, w) {
  const pts = [], n = Math.max(3, Math.ceil(len / 12));
  for (let i = 0; i <= n; i++) {
    const t = i / n, y = y0 + len * t;
    const x = x0 + dx * t * t + wave * Math.sin((t * len) / freq * Math.PI * 2 + ph) * Math.min(1, t * 3);
    pts.push([x, y]);
  }
  return { pts, w };
}
function bez(p0, p1, p2, p3, n = 24) {
  const out = [];
  for (let i = 0; i <= n; i++) {
    const t = i / n, u = 1 - t;
    out.push([u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0],
              u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1]]);
  }
  return out;
}
function sides(it, o = {}) {
  const n = o.n || 5, w = o.w || 15, y0 = o.y0 === undefined ? -40 : o.y0;
  const bottom = Math.max(o.minL || 20, o.L === undefined ? it.len : o.L);
  const wave = it.dreads ? 3 : (o.wave || 2), freq = o.freq || 60;
  const out = [];
  for (const side of (o.only || [-1, 1])) {
    for (let i = 0; i < n; i++) {
      const t = n > 1 ? i / (n - 1) : 0;
      const x0 = side * (80 + t * 16);
      const len = bottom - y0 - (i % 2 ? 10 : 0) - (o.taper ? t * 20 : 0);
      out.push(strand(x0, y0, len, side * (o.dx === undefined ? 6 + t * 16 : o.dx), wave, freq, i * 1.7 + (side > 0 ? 1 : 0), w));
    }
  }
  return out;
}
function drawStrands(ctx, ss, paint, it) {
  if (!ss.length) return;
  const k = it.dreads ? 1.3 : 1;
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  for (const s of ss) { ctx.strokeStyle = INK; ctx.lineWidth = s.w * k + 7; ctx.beginPath(); smooth(ctx, s.pts); ctx.stroke(); }
  for (const s of ss) { ctx.strokeStyle = paint; ctx.lineWidth = s.w * k; ctx.beginPath(); smooth(ctx, s.pts); ctx.stroke(); }
  ss.forEach((s, i) => {
    if (it.dreads) { // "залокировать" – rope rings
      ctx.save(); ctx.strokeStyle = 'rgba(0,0,0,.5)'; ctx.lineWidth = 2.5; ctx.beginPath();
      for (let j = 1; j < s.pts.length; j += 1) {
        const [x1, y1] = s.pts[j - 1], [x2, y2] = s.pts[j];
        const a = Math.atan2(y2 - y1, x2 - x1) + Math.PI / 2, r = s.w * k * 0.5;
        const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
        ctx.moveTo(mx - Math.cos(a) * r, my - Math.sin(a) * r);
        ctx.quadraticCurveTo(mx + 4, my + 4, mx + Math.cos(a) * r, my + Math.sin(a) * r);
      }
      ctx.stroke(); ctx.restore();
    } else {
      ctx.save(); ctx.lineWidth = Math.max(2, s.w * 0.2);
      ctx.strokeStyle = i % 2 ? 'rgba(0,0,0,.25)' : 'rgba(255,255,255,.35)';
      const part = s.pts.slice(1, Math.max(3, Math.floor(s.pts.length * 0.75))).map(p => [p[0] - s.w * 0.15, p[1]]);
      ctx.beginPath(); smooth(ctx, part); ctx.stroke(); ctx.restore();
    }
  });
}
function hairline(c, line) {
  switch (line) {
    case 'fringe':
      c.lineTo(84, 0);
      for (let i = 0; i < 8; i++) { const x = 84 - 21 * i; c.lineTo(x - 10, -48 + (i % 2) * 5); c.lineTo(x - 21, -22 - (i % 3) * 3); }
      c.lineTo(-84, 0); break;
    case 'side':
      c.lineTo(80, 0); c.quadraticCurveTo(80, -60, 52, -88); c.bezierCurveTo(14, -48, -46, -30, -82, 2); break;
    case 'tight':
      c.lineTo(78, 0); c.bezierCurveTo(76, -112, -76, -112, -78, 0); break;
    case 'boy':
      c.lineTo(82, -6); c.quadraticCurveTo(76, -62, 44, -72); c.lineTo(28, -56); c.lineTo(12, -74);
      c.lineTo(-8, -58); c.lineTo(-28, -76); c.quadraticCurveTo(-72, -70, -82, -6); break;
    default: // middle part
      c.lineTo(80, 0); c.quadraticCurveTo(72, -82, 4, -96); c.lineTo(-4, -96); c.quadraticCurveTo(-72, -82, -80, 0);
  }
}
function capPath(line, top = -182, wide = 100) {
  return c => { c.moveTo(-wide, 10); c.bezierCurveTo(-wide - 18, top, wide + 18, top, wide, 10); hairline(c, line); c.closePath(); };
}
function drawCap(ctx, line, paint, o = {}) {
  const p = capPath(line, o.top, o.wide);
  ctx.save(); if (o.alpha) ctx.globalAlpha = o.alpha;
  pen(ctx, p, { fill: paint, lw: o.alpha ? 0 : 5 });
  ctx.beginPath(); p(ctx); ctx.clip();
  ctx.strokeStyle = 'rgba(0,0,0,.28)'; ctx.lineWidth = 2.2; ctx.beginPath();
  for (let k = -4; k <= 4; k++) { ctx.moveTo(k * 6, -150); ctx.quadraticCurveTo(k * 26, -120, k * 24, -10); }
  ctx.stroke();
  ctx.strokeStyle = 'rgba(255,255,255,.35)'; ctx.lineWidth = 11;
  ctx.beginPath(); ctx.arc(0, -40, 100, -2.5, -1.75); ctx.stroke();
  ctx.restore();
}
function bumps(ctx, paint, cx, cy, rx, ry, a0, a1, r, step) {
  for (let a = a0; a <= a1; a += step) pen(ctx, circ(cx + Math.cos(a) * rx, cy + Math.sin(a) * ry, r), { fill: paint, lw: 4 });
}

const HAIR = {
  long: { name: 'длинные', long: true, draw(ctx, it, p) { drawStrands(ctx, sides(it, { n: 6 }), p, it); drawCap(ctx, 'fringe', p); } },
  wavy: { name: 'волны', long: true, draw(ctx, it, p) { drawStrands(ctx, sides(it, { n: 6, wave: 13, freq: 80, w: 16 }), p, it); drawCap(ctx, 'middle', p); } },
  ponytail: { name: 'хвост', long: true, draw(ctx, it, p) {
    const L = Math.max(it.len, -20), ss = [];
    for (let i = 0; i < 5; i++) {
      const pts = bez([20 + i * 4, -150 + i * 3], [150 + i * 6, -210], [178 - i * 5, -60], [150 + i * 8 + (i % 2) * 10, L - i * 8], 26);
      if (!it.dreads) pts.forEach((q, j) => { q[0] += Math.sin(j * 0.5 + i) * 3; });
      ss.push({ pts, w: 17 });
    }
    drawStrands(ctx, ss, p, it); drawCap(ctx, 'tight', p);
    pen(ctx, ell(26, -154, 12, 18, 0.5), { fill: it.color2 || '#e8384f', lw: 4 });
  } },
  buns: { name: 'пучки', long: true, draw(ctx, it, p) {
    for (const s of [-1, 1]) { pen(ctx, circ(s * 80, -140, 42), { fill: p, lw: 5 }); scribble(ctx, s * 80, -140, 50, 6); }
    drawStrands(ctx, sides(it, { n: 4, w: 14 }), p, it); drawCap(ctx, 'middle', p);
  } },
  curly: { name: 'кудри', long: true, draw(ctx, it, p) {
    bumps(ctx, p, 0, -40, 112, 124, Math.PI * 1.05, Math.PI * 1.95, 26, 0.24);
    drawStrands(ctx, sides(it, { n: 5, wave: 11, freq: 26, w: 17 }), p, it); drawCap(ctx, 'middle', p);
    for (let i = 0; i < 6; i++) scribble(ctx, -60 + i * 24, -120 + (i % 2) * 14, 24, 3);
  } },
  pigtails: { name: 'хвостики', long: true, draw(ctx, it, p) {
    const ss = [];
    for (const s of [-1, 1]) for (let i = 0; i < 4; i++)
      ss.push(strand(s * (102 + i * 5), -22, Math.max(40, it.len * 0.85 + 20), s * (34 + i * 8), it.dreads ? 3 : 9, 30, i * 1.3, 16));
    drawStrands(ctx, ss, p, it); drawCap(ctx, 'middle', p);
    for (const s of [-1, 1]) pen(ctx, circ(s * 106, -26, 12), { fill: it.color2 || '#e8384f', lw: 4 });
  } },
  braid: { name: 'коса', long: true, draw(ctx, it, p) {
    drawStrands(ctx, sides(it, { n: 3, only: [-1], L: 40 }), p, it);
    const L = Math.max(it.len, 40);
    for (let y = -20, i = 0; y < L; y += 24, i++)
      pen(ctx, ell(96 + Math.sin(i) * 3, y, 22, 16, i % 2 ? 0.55 : -0.55), { fill: p, lw: 4 });
    drawStrands(ctx, [strand(96, L + 6, 34, 4, 3, 20, 0, 10), strand(90, L + 6, 30, -8, 3, 20, 1, 10), strand(102, L + 6, 30, 12, 3, 20, 2, 10)], p, it);
    pen(ctx, ell(96, L + 4, 14, 8), { fill: it.color2 || '#e8384f', lw: 4 });
    drawCap(ctx, 'side', p);
  } },
  bob: { name: 'каре', short: true, draw(ctx, it, p) {
    const L = Math.min(Math.max(it.len, 20), 140);
    drawStrands(ctx, sides(it, { n: 6, L, dx: -8, w: 17 }), p, it); drawCap(ctx, 'fringe', p);
  } },
  boy: { name: 'короткие', short: true, draw(ctx, it, p) {
    drawStrands(ctx, sides(it, { n: 2, L: -20, y0: -60, w: 12, minL: -30 }), p, it); drawCap(ctx, 'boy', p, { top: -168 });
  } },
  spiky: { name: 'ёжик', short: true, draw(ctx, it, p) {
    const h = 38 + Math.max(0, it.len) * 0.08;
    for (let a = Math.PI * 1.08; a <= Math.PI * 1.93; a += 0.17) {
      const bx = Math.cos(a) * 100, by = -40 + Math.sin(a) * 110, tx = Math.cos(a) * (100 + h), ty = -40 + Math.sin(a) * (110 + h);
      const nx = -Math.sin(a) * 18, ny = Math.cos(a) * 18;
      pen(ctx, poly([[bx - nx, by - ny], [tx, ty], [bx + nx, by + ny]]), { fill: p, lw: 4 });
    }
    drawCap(ctx, 'boy', p, { top: -166 });
  } },
  mohawk: { name: 'ирокез', short: true, draw(ctx, it, p) {
    drawCap(ctx, 'tight', p, { alpha: 0.28, top: -170 });
    const h = 70 + Math.max(0, it.len) * 0.15;
    for (let i = -3; i <= 3; i++) {
      const bx = i * 14, by = -130 + Math.abs(i) * 4;
      pen(ctx, poly([[bx - 14, by], [bx + i * 6, by - h + Math.abs(i) * 10], [bx + 14, by]]), { fill: p, lw: 4 });
    }
  } },
  afro: { name: 'афро', short: true, draw(ctx, it, p) {
    const R = 150 + Math.max(0, Math.min(it.len, 400)) * 0.1;
    const fillShape = c => { c.ellipse(0, -40, R, R * 0.95, 0, 0, 7); c.moveTo(80, 10); c.ellipse(0, 20, 80, 125, 0, 0, 7); };
    for (let a = -Math.PI * 0.2; a <= Math.PI * 1.2; a += 0.19) {
      if (Math.sin(a) > 0.75) continue;
      pen(ctx, circ(Math.cos(a + Math.PI) * R, -40 + Math.sin(a + Math.PI) * R * 0.95, 34), { fill: p, lw: 4 });
    }
    ctx.fillStyle = p; ctx.beginPath(); fillShape(ctx); ctx.fill('evenodd');
    for (let i = 0; i < 14; i++) { const a = i * 0.9; scribble(ctx, Math.cos(a) * R * 0.6, -60 + Math.sin(a) * R * 0.45 - 20, 30, 3); }
    drawCap(ctx, 'middle', p, { alpha: 1 });
    ctx.strokeStyle = INK; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(100, 10); hairline(ctx, 'middle'); ctx.stroke();
  } },
  bald: { name: 'лысый', short: true, draw(ctx, it, p) {
    for (const s of [-1, 1]) for (let i = 0; i < 4; i++) pen(ctx, circ(s * (90 + (i % 2) * 8), -50 + i * 18, 14), { fill: p, lw: 3.5 });
    ctx.save(); ctx.strokeStyle = INK; ctx.lineWidth = 5; ctx.beginPath();
    ctx.moveTo(0, -112); ctx.bezierCurveTo(-14, -150, 24, -160, 16, -134); ctx.bezierCurveTo(10, -122, -2, -132, 6, -140); ctx.stroke(); ctx.restore();
  } },
};

/* ======================================================================
   EYES / MOUTH / CHEEKS / FACE / BODY
   ====================================================================== */
function lashes(ctx, pts, lw = 4) { ctx.save(); ctx.strokeStyle = INK; ctx.lineWidth = lw; ctx.lineCap = 'round'; ctx.beginPath(); pts.forEach(l => { ctx.moveTo(l[0], l[1]); ctx.lineTo(l[2], l[3]); }); ctx.stroke(); ctx.restore(); }
function eachEye(ctx, f) { for (const s of [-1, 1]) { ctx.save(); ctx.translate(s * 46, 0); if (s < 0) ctx.scale(-1, 1); f(); ctx.restore(); } }
function iris(ctx, x, y, r, col) {
  const g = ctx.createRadialGradient(x, y + r * 0.4, 1, x, y, r);
  g.addColorStop(0, shade(col, 0.45)); g.addColorStop(1, shade(col, -0.35));
  pen(ctx, circ(x, y, r), { fill: g, lw: 3 });
  pen(ctx, circ(x, y + 1, r * 0.45), { fill: '#141414', lw: 0 });
  ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(x - r * 0.38, y - r * 0.38, r * 0.33, 0, 7); ctx.arc(x + r * 0.35, y + r * 0.45, r * 0.15, 0, 7); ctx.fill();
}
function blush(ctx, y = 34) { ctx.save(); ctx.strokeStyle = 'rgba(230,80,110,.8)'; ctx.lineWidth = 3; ctx.beginPath(); for (let i = -1; i <= 1; i++) { ctx.moveTo(i * 10 + 3, y - 4); ctx.lineTo(i * 10 - 3, y + 5); } ctx.stroke(); ctx.restore(); }

const EYES = {
  anime: { draw(ctx, it) { eachEye(ctx, () => {
    pen(ctx, ell(0, 0, 25, 30), { fill: '#fff', lw: 3 }); iris(ctx, 0, 4, 19, it.color);
    ctx.save(); ctx.strokeStyle = INK; ctx.lineWidth = 7; ctx.lineCap = 'round'; ctx.beginPath(); ctx.ellipse(0, 0, 26, 31, 0, Math.PI * 1.12, Math.PI * 1.95); ctx.stroke(); ctx.restore();
    lashes(ctx, [[22, -16, 36, -26], [25, -6, 39, -10], [14, -25, 22, -38]]);
  }); } },
  cute: { draw(ctx, it) { eachEye(ctx, () => {
    pen(ctx, circ(0, 0, 23), { fill: '#fff', lw: 4 }); iris(ctx, 0, 2, 17, it.color);
    lashes(ctx, [[18, -16, 28, -24], [8, -22, 12, -32]], 3.5); blush(ctx, 38);
  }); } },
  happy: { draw(ctx) { eachEye(ctx, () => {
    pen(ctx, c => c.arc(0, 12, 22, Math.PI * 1.12, Math.PI * 1.88), { lw: 6 }); blush(ctx, 30);
  }); } },
  sleepy: { draw(ctx) { eachEye(ctx, () => {
    pen(ctx, c => c.arc(0, -8, 22, Math.PI * 0.12, Math.PI * 0.88), { lw: 6 });
    lashes(ctx, [[-10, 12, -13, 22], [0, 14, 0, 25], [10, 12, 14, 22], [20, 4, 28, 12]], 3);
  }); } },
  angry: { draw(ctx) { eachEye(ctx, () => {
    pen(ctx, poly([[-26, -16], [26, -36]], false), { lw: 8 });
    pen(ctx, c => { c.moveTo(-24, -4); c.lineTo(24, -14); c.quadraticCurveTo(4, 28, -24, -4); }, { fill: '#fff', lw: 4 });
    pen(ctx, circ(-2, 2, 7), { fill: INK, lw: 0 });
  }); } },
  googly: { draw(ctx) { eachEye(ctx, () => {
    pen(ctx, circ(0, 0, 31), { fill: '#fff', lw: 4 });
    pen(ctx, circ(7, 9, 12), { fill: '#141414', lw: 0 });
    ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(3, 5, 3.5, 0, 7); ctx.fill();
  }); } },
  heart: { draw(ctx, it) { eachEye(ctx, () => {
    pen(ctx, heartPath(0, 0, 28), { fill: it.color, lw: 4 });
    ctx.fillStyle = 'rgba(255,255,255,.8)'; ctx.beginPath(); ctx.ellipse(-10, -8, 6, 4, -0.6, 0, 7); ctx.fill();
  }); } },
  star: { draw(ctx, it) { eachEye(ctx, () => {
    pen(ctx, starPath(0, 0, 30, 13), { fill: it.color, lw: 4 });
    ctx.fillStyle = 'rgba(255,255,255,.8)'; ctx.beginPath(); ctx.arc(-6, -6, 4, 0, 7); ctx.fill();
  }); } },
};
const MOUTH = {
  smile: { draw(ctx) { pen(ctx, c => { c.moveTo(-40, -6); c.quadraticCurveTo(0, 36, 40, -6); }, { lw: 6 }); lashes(ctx, [[-44, -12, -36, 0], [44, -12, 36, 0]], 4); } },
  grin: { draw(ctx, it) {
    const m = c => { c.moveTo(-52, -12); c.quadraticCurveTo(0, -2, 52, -12); c.quadraticCurveTo(0, 64, -52, -12); };
    pen(ctx, m, { fill: '#5a1a22', lw: 5 });
    ctx.save(); ctx.beginPath(); m(ctx); ctx.clip();
    pen(ctx, ell(0, 34, 26, 16), { fill: it.color, lw: 0 });
    for (let i = -4; i <= 4; i++) pen(ctx, poly([[i * 11 - 6, -14], [i * 11 + 6, -14], [i * 11, 4 + Math.abs(i % 2) * 4]]), { fill: '#fff', lw: 2 });
    ctx.restore();
  } },
  grr: { draw(ctx) { pen(ctx, poly([[-34, 12], [-17, -8], [0, 10], [17, -8], [34, 12]], false), { lw: 6 }); } },
  oh: { draw(ctx) { pen(ctx, ell(0, 0, 15, 20), { fill: '#5a1a22', lw: 5 }); } },
  tongue: { draw(ctx, it) {
    pen(ctx, c => { c.moveTo(-18, 8); c.lineTo(-18, 26); c.quadraticCurveTo(0, 50, 18, 26); c.lineTo(18, 8); }, { fill: it.color, lw: 4 });
    pen(ctx, poly([[0, 12], [0, 30]], false), { lw: 2.5, col: 'rgba(0,0,0,.45)' });
    pen(ctx, c => { c.moveTo(-40, -2); c.quadraticCurveTo(0, 24, 40, -2); }, { lw: 6 });
  } },
  cat: { draw(ctx) { pen(ctx, c => { c.moveTo(-28, -4); c.quadraticCurveTo(-14, 18, 0, 0); c.quadraticCurveTo(14, 18, 28, -4); }, { lw: 5 }); } },
  lips: { draw(ctx, it) {
    pen(ctx, c => { c.moveTo(-42, 0); c.quadraticCurveTo(-20, -22, 0, -10); c.quadraticCurveTo(20, -22, 42, 0); c.quadraticCurveTo(0, 30, -42, 0); }, { fill: it.color, lw: 4 });
    pen(ctx, c => { c.moveTo(-40, 0); c.quadraticCurveTo(0, 6, 40, 0); }, { lw: 3 });
    ctx.fillStyle = 'rgba(255,255,255,.6)'; ctx.beginPath(); ctx.ellipse(10, 10, 9, 3, 0, 0, 7); ctx.fill();
  } },
};
const CHEEK = {
  blush: { draw(ctx, it) { ctx.save(); ctx.globalAlpha = 0.45; for (const s of [-1, 1]) pen(ctx, ell(s * 62, 0, 24, 13), { fill: it.color, lw: 0 }); ctx.restore(); for (const s of [-1, 1]) { ctx.save(); ctx.translate(s * 62, -2); blush(ctx, 0); ctx.restore(); } } },
  freckles: { draw(ctx, it) { ctx.fillStyle = it.color; for (const s of [-1, 1]) for (let i = 0; i < 7; i++) { ctx.beginPath(); ctx.arc(s * (40 + (i * 13) % 34), -8 + (i * 7) % 20, 3.2, 0, 7); ctx.fill(); } } },
  tear: { draw(ctx) { pen(ctx, c => { c.moveTo(0, -20); c.quadraticCurveTo(16, 6, 0, 14); c.quadraticCurveTo(-16, 6, 0, -20); }, { fill: '#8fd3ff', lw: 3 }); } },
};
const FACE = {
  oval: { draw(ctx, it) { pen(ctx, ell(0, 0, 80, 100), { fill: it.color, lw: 5 }); } },
  round: { draw(ctx, it) { pen(ctx, circ(0, 5, 96), { fill: it.color, lw: 5 }); } },
  egg: { draw(ctx, it) { pen(ctx, c => { c.moveTo(0, -108); c.bezierCurveTo(70, -108, 100, 104, 0, 104); c.bezierCurveTo(-100, 104, -70, -108, 0, -108); }, { fill: it.color, lw: 5 }); } },
  drop: { draw(ctx, it) { pen(ctx, c => { c.moveTo(0, -122); c.bezierCurveTo(30, -70, 86, -10, 82, 30); c.bezierCurveTo(80, 112, -80, 112, -82, 30); c.bezierCurveTo(-86, -10, -30, -70, 0, -122); }, { fill: it.color, lw: 5 }); } },
  cat: { draw(ctx, it) {
    for (const s of [-1, 1]) pen(ctx, poly([[s * 30, -80], [s * 80, -140], [s * 86, -40]]), { fill: it.color, lw: 5 });
    pen(ctx, circ(0, 5, 94), { fill: it.color, lw: 5 });
    for (const s of [-1, 1]) pen(ctx, poly([[s * 50, -78], [s * 74, -118], [s * 76, -66]]), { fill: '#ffb3c6', lw: 2.5 });
  } },
  tuft: { draw(ctx, it) {
    pen(ctx, ell(0, 0, 82, 100), { fill: it.color, lw: 5 });
    pen(ctx, c => { c.moveTo(-18, -98); c.quadraticCurveTo(-30, -130, -10, -138); c.moveTo(0, -100); c.quadraticCurveTo(4, -140, 22, -142); c.moveTo(12, -98); c.quadraticCurveTo(30, -118, 34, -130); }, { lw: 5 });
  } },
};
const BODY = {
  stick: { draw(ctx) { pen(ctx, c => { c.moveTo(0, 0); c.lineTo(0, 170); c.moveTo(-80, 100); c.lineTo(0, 50); c.lineTo(80, 100); c.moveTo(-55, 280); c.lineTo(0, 170); c.lineTo(55, 280); }, { lw: 8 }); } },
  doll: { draw(ctx, it) {
    pen(ctx, c => { c.moveTo(-40, 60); c.lineTo(-80, 130); c.moveTo(40, 60); c.lineTo(80, 130); c.moveTo(-28, 220); c.lineTo(-34, 290); c.moveTo(28, 220); c.lineTo(34, 290); }, { lw: 9 });
    pen(ctx, ell(0, 130, 62, 100), { fill: it.color, lw: 5 });
    for (let i = 0; i < 3; i++) pen(ctx, circ(0, 80 + i * 40, 8), { fill: it.color2 || '#fff', lw: 3 });
  } },
};

/* ======================================================================
   CLOTHES   (neck at 0,0)
   ====================================================================== */
function printHeart(ctx, it, x, y, s) { if (it.color2) pen(ctx, heartPath(x, y, s), { fill: it.color2, lw: 3 }); }
const CLOTH = {
  tshirt: { draw(ctx, it) {
    pen(ctx, poly([[-45, 0], [-115, 25], [-142, 95], [-100, 112], [-94, 72], [-92, 250], [92, 250], [94, 72], [100, 112], [142, 95], [115, 25], [45, 0]]), { fill: it.color, lw: 5 });
    pen(ctx, c => { c.moveTo(-45, 0); c.quadraticCurveTo(0, 38, 45, 0); }, { lw: 5 });
    printHeart(ctx, it, 0, 120, 30);
  } },
  dress: { draw(ctx, it) {
    pen(ctx, c => {
      c.moveTo(-42, 0); c.lineTo(-90, 18); c.lineTo(-112, 70); c.lineTo(-80, 82); c.lineTo(-78, 120); c.lineTo(-150, 330);
      for (let i = 0; i < 6; i++) c.quadraticCurveTo(-150 + i * 50 + 25, 350, -100 + i * 50, 330);
      c.lineTo(78, 120); c.lineTo(80, 82); c.lineTo(112, 70); c.lineTo(90, 18); c.lineTo(42, 0); c.quadraticCurveTo(0, 34, -42, 0);
    }, { fill: it.color, lw: 5 });
    pen(ctx, c => { c.moveTo(-78, 120); c.quadraticCurveTo(0, 135, 78, 120); }, { lw: 3.5 });
    if (it.color2) for (let i = 0; i < 9; i++) pen(ctx, circ(-90 + (i * 47) % 180, 180 + (i * 31) % 120, 7), { fill: it.color2, lw: 2 });
  } },
  gown: { draw(ctx, it) {
    const c2 = it.color2 || '#f5c542';
    pen(ctx, c => { c.moveTo(-75, 120); c.quadraticCurveTo(-180, 300, -195, 370); c.quadraticCurveTo(0, 405, 195, 370); c.quadraticCurveTo(180, 300, 75, 120); c.closePath(); }, { fill: it.color, lw: 5 });
    ctx.save(); ctx.strokeStyle = 'rgba(0,0,0,.3)'; ctx.lineWidth = 3; ctx.beginPath();
    for (let i = -3; i <= 3; i++) { ctx.moveTo(i * 18, 140); ctx.quadraticCurveTo(i * 40, 260, i * 52, 380); }
    ctx.stroke(); ctx.restore();
    for (const s of [-1, 1]) pen(ctx, circ(s * 86, 32, 32), { fill: shade(it.color, 0.25), lw: 5 });
    pen(ctx, c => { c.moveTo(-42, 0); c.quadraticCurveTo(0, 32, 42, 0); c.lineTo(72, 14); c.lineTo(76, 122); c.lineTo(-76, 122); c.lineTo(-72, 14); c.closePath(); }, { fill: it.color, lw: 5 });
    pen(ctx, poly([[-78, 108], [78, 108], [78, 132], [-78, 132]]), { fill: c2, lw: 4 });
    pen(ctx, c => { c.moveTo(0, 120); c.lineTo(-30, 100); c.lineTo(-30, 140); c.closePath(); c.moveTo(0, 120); c.lineTo(30, 100); c.lineTo(30, 140); c.closePath(); }, { fill: c2, lw: 3.5 });
    for (let i = 0; i < 10; i++) sparkle(ctx, -150 + (i * 67) % 300, 200 + (i * 53) % 160, 8, '#fff');
  } },
  skirt: { draw(ctx, it) {
    pen(ctx, poly([[-80, 0], [80, 0], [135, 170], [-135, 170]]), { fill: it.color, lw: 5 });
    ctx.save(); ctx.strokeStyle = it.color2 || 'rgba(0,0,0,.35)'; ctx.lineWidth = it.color2 ? 7 : 3; ctx.beginPath();
    for (let i = -3; i <= 3; i++) { ctx.moveTo(i * 22, 4); ctx.lineTo(i * 38, 166); } ctx.stroke(); ctx.restore();
    pen(ctx, poly([[-82, -14], [82, -14], [80, 6], [-80, 6]]), { fill: shade(it.color, -0.2), lw: 4 });
  } },
  shorts: { draw(ctx, it) {
    pen(ctx, poly([[-90, 0], [90, 0], [102, 125], [12, 125], [0, 55], [-12, 125], [-102, 125]]), { fill: it.color, lw: 5 });
    pen(ctx, poly([[-90, 0], [90, 0], [91, 18], [-91, 18]]), { fill: shade(it.color, -0.2), lw: 4 });
  } },
  pants: { draw(ctx, it) {
    pen(ctx, poly([[-85, 0], [85, 0], [98, 300], [14, 300], [0, 90], [-14, 300], [-98, 300]]), { fill: it.color, lw: 5 });
    pen(ctx, poly([[-85, 0], [85, 0], [86, 18], [-86, 18]]), { fill: shade(it.color, -0.2), lw: 4 });
  } },
  suit: { draw(ctx, it) {
    pen(ctx, poly([[-45, 0], [-118, 25], [-140, 250], [140, 250], [118, 25], [45, 0]]), { fill: it.color, lw: 5 });
    pen(ctx, poly([[-45, 0], [0, 130], [45, 0]]), { fill: '#fff', lw: 4 });
    pen(ctx, poly([[-45, 0], [-20, 90], [-58, 60], [-40, 40]]), { fill: shade(it.color, -0.25), lw: 3.5 });
    pen(ctx, poly([[45, 0], [20, 90], [58, 60], [40, 40]]), { fill: shade(it.color, -0.25), lw: 3.5 });
    pen(ctx, poly([[-10, 12], [10, 12], [14, 90], [0, 110], [-14, 90]]), { fill: it.color2 || '#e8384f', lw: 3.5 });
    for (let i = 0; i < 2; i++) pen(ctx, circ(0, 160 + i * 40, 6), { fill: INK, lw: 0 });
  } },
  shoes: { draw(ctx, it) {
    for (const s of [-1, 1]) { ctx.save(); ctx.translate(s * 55, 0); ctx.scale(s, 1);
      pen(ctx, c => { c.moveTo(-30, -28); c.quadraticCurveTo(-36, 8, -28, 16); c.lineTo(50, 16); c.quadraticCurveTo(58, -2, 30, -8); c.lineTo(8, -12); c.lineTo(4, -30); c.closePath(); }, { fill: it.color, lw: 5 });
      pen(ctx, poly([[-30, 10], [52, 10]], false), { lw: 3 });
      if (it.color2) pen(ctx, circ(10, -16, 7), { fill: it.color2, lw: 2.5 });
      ctx.restore(); }
  } },
};

/* ======================================================================
   DECORATIONS
   ====================================================================== */
const DECO = {
  gems: { draw(ctx, it) {
    [[-30, -8, 22], [16, -26, 15], [32, 14, 19], [-4, 26, 13], [-44, 32, 10]].forEach((g, i) => diamond(ctx, g[0], g[1], g[2], i % 2 && it.color2 ? it.color2 : it.color));
    sparkle(ctx, 40, -40, 10, '#fff'); sparkle(ctx, -46, -36, 7, '#fff');
  } },
  sparkles: { draw(ctx, it) { [[0, 0, 30], [-40, -30, 14], [38, -26, 18], [30, 34, 12], [-34, 30, 10]].forEach(s => sparkle(ctx, s[0], s[1], s[2], it.color)); } },
  crown: { draw(ctx, it) {
    pen(ctx, poly([[-72, 30], [-78, -32], [-38, 2], [0, -48], [38, 2], [78, -32], [72, 30]]), { fill: it.color, lw: 5 });
    pen(ctx, poly([[-72, 30], [72, 30]], false), { lw: 3 });
    [[-78, -32], [0, -48], [78, -32]].forEach(p => pen(ctx, circ(p[0], p[1], 8), { fill: it.color2 || '#e8384f', lw: 3 }));
    diamond(ctx, 0, 8, 13, it.color2 || '#e8384f');
  } },
  tiara: { draw(ctx, it) {
    pen(ctx, c => c.arc(0, 90, 100, Math.PI * 1.22, Math.PI * 1.78), { lw: 7, col: shade(it.color, -0.3) });
    [[-58, 8, 9], [-30, -4, 12], [0, -18, 17], [30, -4, 12], [58, 8, 9]].forEach(g => diamond(ctx, g[0], g[1], g[2], it.color2 || '#8fd3ff'));
  } },
  bow: { draw(ctx, it) {
    pen(ctx, c => { c.moveTo(-4, 10); c.lineTo(-30, 56); c.moveTo(4, 10); c.lineTo(30, 56); }, { lw: 9, col: shade(it.color, -0.3) });
    for (const s of [-1, 1]) pen(ctx, c => { c.moveTo(0, 0); c.lineTo(s * 62, -36); c.quadraticCurveTo(s * 80, 0, s * 62, 36); c.closePath(); }, { fill: it.color, lw: 5 });
    pen(ctx, ell(0, 0, 14, 17), { fill: shade(it.color, -0.15), lw: 4 });
    if (it.color2) for (const s of [-1, 1]) pen(ctx, circ(s * 44, 0, 6), { fill: it.color2, lw: 2 });
  } },
  flower: { draw(ctx, it) {
    for (let i = 0; i < 5; i++) { const a = i * Math.PI * 2 / 5 - Math.PI / 2; pen(ctx, ell(Math.cos(a) * 28, Math.sin(a) * 28, 22, 15, a), { fill: it.color, lw: 4 }); }
    pen(ctx, circ(0, 0, 16), { fill: it.color2 || '#f5c542', lw: 4 });
  } },
  earring: { draw(ctx, it) {
    pen(ctx, c => c.arc(0, -40, 10, Math.PI, Math.PI * 2.2), { lw: 4 });
    pen(ctx, poly([[0, -30], [0, -8]], false), { lw: 3 });
    diamond(ctx, 0, 8, 16, it.color);
  } },
  hoops: { draw(ctx, it) { for (const s of [-1, 1]) { pen(ctx, circ(s * 90, 30, 26), { lw: 11 }); pen(ctx, circ(s * 90, 30, 26), { lw: 6, col: it.color }); } } },
  necklace: { draw(ctx, it) {
    const c2 = it.color2 || '#fff';
    for (let i = 0; i <= 14; i++) { const a = Math.PI * (0.1 + i * 0.8 / 14); pen(ctx, circ(Math.cos(a) * 110, -40 + Math.sin(a) * 90, i % 2 ? 9 : 12), { fill: i % 2 ? c2 : it.color, lw: 3 }); }
    pen(ctx, heartPath(0, 74, 18), { fill: it.color, lw: 4 });
  } },
  heart: { draw(ctx, it) { pen(ctx, heartPath(0, 0, 44), { fill: it.color, lw: 5 }); ctx.fillStyle = 'rgba(255,255,255,.7)'; ctx.beginPath(); ctx.ellipse(-18, -14, 9, 5, -0.6, 0, 7); ctx.fill(); } },
  star: { draw(ctx, it) { pen(ctx, starPath(0, 0, 48, 21), { fill: it.color, lw: 5 }); } },
  glasses: { draw(ctx, it) {
    for (const s of [-1, 1]) pen(ctx, circ(s * 46, 0, 32), { fill: rgba(it.color, 0.18), lw: 7, col: shade(it.color, -0.5) });
    pen(ctx, c => { c.moveTo(-14, -4); c.quadraticCurveTo(0, -16, 14, -4); c.moveTo(-78, -6); c.lineTo(-100, -14); c.moveTo(78, -6); c.lineTo(100, -14); }, { lw: 6, col: shade(it.color, -0.5) });
  } },
  shades: { draw(ctx, it) {
    for (const s of [-1, 1]) pen(ctx, c => { c.moveTo(s * 10, -18); c.lineTo(s * 84, -22); c.quadraticCurveTo(s * 84, 30, s * 46, 30); c.quadraticCurveTo(s * 12, 30, s * 10, -18); }, { fill: shade(it.color, -0.55), lw: 5 });
    pen(ctx, c => { c.moveTo(-84, -22); c.lineTo(84, -22); }, { lw: 7 });
    ctx.strokeStyle = 'rgba(255,255,255,.6)'; ctx.lineWidth = 4; ctx.beginPath(); for (const s of [-1, 1]) { ctx.moveTo(s * 30, -6); ctx.lineTo(s * 40, 14); } ctx.stroke();
  } },
  party: { draw(ctx, it) {
    pen(ctx, poly([[-55, 40], [0, -110], [55, 40]]), { fill: it.color, lw: 5 });
    for (let i = 0; i < 5; i++) pen(ctx, circ(-25 + (i * 23) % 50, 20 - i * 24, 6), { fill: it.color2 || '#f5c542', lw: 2 });
    pen(ctx, circ(0, -114, 14), { fill: it.color2 || '#f5c542', lw: 4 });
  } },
  tophat: { draw(ctx, it) {
    pen(ctx, ell(0, 40, 110, 20), { fill: it.color, lw: 5 });
    pen(ctx, poly([[-62, 40], [-58, -90], [58, -90], [62, 40]]), { fill: it.color, lw: 5 });
    pen(ctx, poly([[-61, 4], [61, 4], [62, 30], [-62, 30]]), { fill: it.color2 || '#e8384f', lw: 4 });
  } },
  catears: { draw(ctx, it) {
    pen(ctx, c => c.arc(0, 100, 112, Math.PI * 1.15, Math.PI * 1.85), { lw: 9, col: shade(it.color, -0.3) });
    for (const s of [-1, 1]) { pen(ctx, poly([[s * 30, -10], [s * 74, -84], [s * 92, 4]]), { fill: it.color, lw: 5 }); pen(ctx, poly([[s * 48, -10], [s * 72, -56], [s * 80, -4]]), { fill: it.color2 || '#ffb3c6', lw: 2.5 }); }
  } },
  clip: { draw(ctx, it) {
    pen(ctx, c => { c.roundRect ? c.roundRect(-55, -14, 110, 28, 14) : c.rect(-55, -14, 110, 28); }, { fill: it.color, lw: 4 });
    [-30, 0, 30].forEach(x => diamond(ctx, x, 0, 10, it.color2 || '#fff'));
  } },
  mustache: { draw(ctx, it) {
    for (const s of [-1, 1]) { ctx.save(); ctx.scale(s, 1);
      pen(ctx, c => { c.moveTo(0, -4); c.bezierCurveTo(20, -24, 52, -18, 66, 2); c.bezierCurveTo(74, 12, 84, 4, 80, -6); c.bezierCurveTo(88, 18, 62, 26, 44, 14); c.quadraticCurveTo(20, 6, 0, 8); c.closePath(); }, { fill: it.color, lw: 4 });
      ctx.restore(); }
  } },
  beard: { draw(ctx, it) {
    pen(ctx, c => { c.moveTo(-84, -60); c.quadraticCurveTo(-92, 60, 0, 96); c.quadraticCurveTo(92, 60, 84, -60); c.lineTo(66, -50); c.quadraticCurveTo(60, 4, 0, 8); c.quadraticCurveTo(-60, 4, -66, -50); c.closePath(); }, { fill: it.color, lw: 4 });
    for (let i = 0; i < 9; i++) scribble(ctx, -60 + i * 15, 30 + Math.sin(i) * 18 + (i % 2) * 12, 18, 2);
  } },
  pacifier: { draw(ctx, it) {
    pen(ctx, circ(0, 26, 20), { lw: 7, col: shade(it.color, -0.3) });
    pen(ctx, ell(0, 0, 44, 24), { fill: it.color, lw: 5 });
    pen(ctx, circ(0, 0, 11), { fill: it.color2 || '#fff', lw: 3.5 });
  } },
};

/* ---------- registry ---------- */
// box = selection / hit rectangle in local units; c1/c2 default colours
const KINDS = {
  hair:  { lib: HAIR,  box: it => it.v === 'afro' ? [-205, -220, 205, 140] : [-175, -235, 175, Math.max(it.len, 100) + 50], c1: '#4a2a22', c2: '#ff4fa3', z: 5 },
  eyes:  { lib: EYES,  box: () => [-90, -42, 90, 42], c1: '#3f7fd6', z: 3 },
  mouth: { lib: MOUTH, box: () => [-58, -30, 58, 46], c1: '#e8384f', z: 3 },
  cheek: { lib: CHEEK, box: () => [-92, -26, 92, 26], c1: '#ff6b8a', z: 2 },
  face:  { lib: FACE,  box: () => [-100, -145, 100, 112], c1: '#f8d9c4', z: 1 },
  body:  { lib: BODY,  box: () => [-90, -5, 90, 295], c1: '#ff8fc7', z: 0 },
  cloth: { lib: CLOTH, box: it => ({ dress: [-155, -5, 155, 345], gown: [-200, -5, 200, 400], skirt: [-138, -18, 138, 172], shorts: [-105, -3, 105, 128], pants: [-100, -3, 100, 303], shoes: [-112, -36, 112, 22] })[it.v] || [-145, -5, 145, 255], c1: '#2bb3b1', z: 1 },
  deco:  { lib: DECO,  box: it => ({ glasses: [-104, -36, 104, 36], shades: [-90, -30, 90, 34], party: [-60, -132, 60, 44], tophat: [-112, -94, 112, 62], catears: [-104, -88, 104, 10], necklace: [-122, -40, 122, 96], hoops: [-122, 0, 122, 62], beard: [-90, -64, 90, 100], mustache: [-90, -24, 90, 28], crown: [-82, -56, 82, 34], tiara: [-100, -36, 100, 22], earring: [-18, -52, 18, 26], clip: [-58, -16, 58, 16] })[it.v] || [-62, -55, 62, 58], c1: '#e8384f', z: 6 },
};
const DECO_COLORS = { gems: ['#8fd3ff', '#ff8fc7'], sparkles: ['#f5c542'], crown: ['#f5c542', '#e8384f'], tiara: ['#d9d9e6', '#8fd3ff'], bow: ['#e8384f'], flower: ['#ff8fc7', '#f5c542'], earring: ['#8fd3ff'], hoops: ['#f5c542'], necklace: ['#e8384f', '#ffffff'], heart: ['#e8384f'], star: ['#f5c542'], glasses: ['#4a2a22'], shades: ['#1d1d1f'], party: ['#7b2fbe', '#f5c542'], tophat: ['#1d1d1f', '#e8384f'], catears: ['#1d1d1f', '#ffb3c6'], clip: ['#ff8fc7', '#ffffff'], mustache: ['#4a2a22'], beard: ['#4a2a22'], pacifier: ['#8fd3ff', '#ffffff'] };
const MOUTH_COLORS = { lips: '#d8243c', grin: '#ff8fa3', tongue: '#ff8fa3' };
const CLOTH_COLORS = { tshirt: ['#2bb3b1'], dress: ['#ff8fc7', '#ffffff'], gown: ['#7b2fbe', '#f5c542'], skirt: ['#e8384f'], shorts: ['#1f3fb8'], pants: ['#1f3fb8'], suit: ['#1d1d1f', '#e8384f'], shoes: ['#e8384f'] };

function drawItem(ctx, it) {
  const K = KINDS[it.kind], d = K.lib[it.v];
  if (!d) return;
  ctx.save();
  if (it.kind === 'hair') {
    const b = K.box(it);
    d.draw(ctx, it, hairPaint(ctx, it, -170, b[3] - 30));
  } else d.draw(ctx, it);
  ctx.restore();
}
