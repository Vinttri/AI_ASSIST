'use strict';
/* ===================== state ===================== */
const W = 1080, H = 1350;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const $ = id => document.getElementById(id);

const S = {
  photo: null, sketch: null, filter: 'none', pt: { x: 0, y: 0, s: 1 },
  items: [], sel: null, name: '',
  tab: 'hair', slot: 0, mix: false, hairSet: 'all',
  hairOpt: { len: 230, natural: true, dreads: false, color: '#4a2a22', color2: '#ff4fa3' },
  anchor: { x: 540, y: 560, s: 2.2 },
};
let uid = 1, undo = [];

const PALETTE = ['#1d1d1f', '#e8384f', '#2bb3b1', '#ff6b6b', '#4a2a22', '#7b2fbe', '#1f3fb8', '#7cc242', '#1d7fd1', '#f7a531', '#e8d43a',
  '#ff8fc7', '#f3dc96', '#c8642a', '#7a4a2a', '#bdbdbd', '#ffffff', '#f8d9c4', '#e0ac8a', '#a86f4c', '#6b4330'];

const FILTERS = {
  none: { n: 'обычно', css: 'none' }, pencil: { n: 'карандаш', css: 'none' }, bw: { n: 'ч/б', css: 'grayscale(1) contrast(1.1)' },
  sepia: { n: 'сепия', css: 'sepia(.85) contrast(1.05)' }, bright: { n: 'ярко', css: 'saturate(1.7) contrast(1.1)' },
  pastel: { n: 'пастель', css: 'saturate(.7) brightness(1.12) contrast(.88)' }, comic: { n: 'комикс', css: 'contrast(1.7) saturate(1.5)' },
  old: { n: 'старое', css: 'sepia(.6) grayscale(.3) contrast(1.15) brightness(.95)' }, baby: { n: 'нежно', css: 'brightness(1.1) saturate(1.25) contrast(.92) blur(1px)' },
};

/* offsets (face units, relative to the face centre) for new items */
const OFF = {
  eyes: [0, -5], mouth: [0, 52], cheek: [0, 22], face: [0, 0], body: [0, 105], hair: [0, 0],
  cloth: { _: [0, 118], shoes: [0, 470], skirt: [0, 330], shorts: [0, 330], pants: [0, 330] },
  deco: { _: [70, -40], glasses: [0, -5], shades: [0, -5], mustache: [0, 38], beard: [0, 40], pacifier: [0, 54], necklace: [0, 112],
    crown: [0, -165], tiara: [0, -150], party: [0, -178], tophat: [0, -180], catears: [0, -150], bow: [70, -125], flower: [-75, -115],
    clip: [-55, -95], earring: [-86, 40], hoops: [0, 20], heart: [-95, 110], star: [95, -150], gems: [80, 60], sparkles: [-90, -150] },
};
const SINGLE = { hair: 1, eyes: 1, mouth: 1, face: 1, body: 1 };

/* ===================== helpers ===================== */
function toast(t) { const el = $('toast'); el.textContent = t; el.classList.add('show'); clearTimeout(toast.t); toast.t = setTimeout(() => el.classList.remove('show'), 1600); }
function snapshot() { return JSON.stringify({ items: S.items, filter: S.filter }); }
function pushUndo() { undo.push(snapshot()); if (undo.length > 50) undo.shift(); }
function popUndo() {
  if (!undo.length) { toast('нечего отменять'); return; }
  const o = JSON.parse(undo.pop()); S.items = o.items; S.filter = o.filter; S.sel = null; refresh();
}
const findSel = () => S.items.find(i => i.id === S.sel) || null;
let raf = 0;
function render() { if (!raf) raf = requestAnimationFrame(() => { raf = 0; paint(ctx, true); }); }

/* ===================== drawing ===================== */
function drawPaper(c) {
  c.fillStyle = '#fff'; c.fillRect(0, 0, W, H);
  c.strokeStyle = 'rgba(80,120,200,.12)'; c.lineWidth = 2; c.beginPath();
  for (let y = 90; y < H; y += 60) { c.moveTo(0, y); c.lineTo(W, y); } c.stroke();
}
function photoRect() {
  const p = S.photo, iw = p.width, ih = p.height, k = Math.max(W / iw, H / ih) * S.pt.s;
  const w = iw * k, h = ih * k; return [(W - w) / 2 + S.pt.x, (H - h) / 2 + S.pt.y, w, h];
}
function makeSketch(src) { // pencil drawing from the photo
  const w = Math.min(src.width, 1200), h = Math.round(src.height * w / src.width);
  const a = document.createElement('canvas'); a.width = w; a.height = h; const x = a.getContext('2d');
  x.filter = 'grayscale(1) contrast(1.1)'; x.drawImage(src, 0, 0, w, h);
  const b = document.createElement('canvas'); b.width = w; b.height = h; const y = b.getContext('2d');
  y.filter = `grayscale(1) invert(1) blur(${Math.max(3, w / 160)}px)`; y.drawImage(src, 0, 0, w, h);
  x.filter = 'none'; x.globalCompositeOperation = 'color-dodge'; x.drawImage(b, 0, 0);
  x.globalCompositeOperation = 'multiply'; x.globalAlpha = 0.5; x.drawImage(a, 0, 0); // darken lines a bit
  return a;
}
function paint(c, ui) {
  c.setTransform(1, 0, 0, 1, 0, 0); c.filter = 'none'; c.globalAlpha = 1;
  if (S.photo) {
    c.fillStyle = '#fff'; c.fillRect(0, 0, W, H);
    const [x, y, w, h] = photoRect();
    if (S.filter === 'pencil') { if (!S.sketch) S.sketch = makeSketch(S.photo); c.drawImage(S.sketch, x, y, w, h); }
    else { c.filter = FILTERS[S.filter].css; c.drawImage(S.photo, x, y, w, h); c.filter = 'none'; }
    if (S.filter === 'old') { const g = c.createRadialGradient(W / 2, H / 2, W * 0.35, W / 2, H / 2, W * 0.85); g.addColorStop(0, 'rgba(60,40,20,0)'); g.addColorStop(1, 'rgba(60,40,20,.55)'); c.fillStyle = g; c.fillRect(0, 0, W, H); }
  } else drawPaper(c);

  for (const it of S.items) {
    c.save(); c.translate(it.x, it.y); c.rotate(it.r); c.scale(it.s * (it.flip ? -1 : 1), it.s);
    drawItem(c, it); c.restore();
  }
  if (S.name) {
    c.save(); c.font = '700 96px Hand, cursive'; c.textBaseline = 'alphabetic'; c.lineJoin = 'round';
    c.strokeStyle = '#fff'; c.lineWidth = 14; c.strokeText(S.name, 50, H - 50);
    c.fillStyle = INK; c.fillText(S.name, 50, H - 50); c.restore();
  }
  const sel = ui && findSel();
  if (sel) {
    const b = KINDS[sel.kind].box(sel), pad = 10 / sel.s;
    c.save(); c.translate(sel.x, sel.y); c.rotate(sel.r); c.scale(sel.s, sel.s);
    c.setLineDash([14 / sel.s, 10 / sel.s]); c.lineWidth = 4 / sel.s; c.strokeStyle = 'rgba(200,16,46,.9)';
    c.strokeRect(b[0] - pad, b[1] - pad, b[2] - b[0] + pad * 2, b[3] - b[1] + pad * 2); c.restore();
  }
}

/* ===================== items ===================== */
function defaultColors(kind, v) {
  if (kind === 'hair') return [S.hairOpt.color, S.hairOpt.color2];
  if (kind === 'deco') return DECO_COLORS[v] ? [DECO_COLORS[v][0], DECO_COLORS[v][1] || null] : [KINDS.deco.c1, null];
  if (kind === 'cloth') return CLOTH_COLORS[v] ? [CLOTH_COLORS[v][0], CLOTH_COLORS[v][1] || null] : [KINDS.cloth.c1, null];
  if (kind === 'mouth') return [MOUTH_COLORS[v] || KINDS.mouth.c1, null];
  if (kind === 'eyes') return [({ heart: '#e8384f', star: '#f5c542' })[v] || KINDS.eyes.c1, null];
  if (kind === 'cheek') return [v === 'freckles' ? '#a0522d' : KINDS.cheek.c1, null];
  return [KINDS[kind].c1, KINDS[kind].c2 || null];
}
function makeItem(kind, v, extra = {}) {
  const [c1, c2] = defaultColors(kind, v);
  const it = { id: uid++, kind, v, x: 0, y: 0, s: S.anchor.s, r: 0, flip: false, color: c1, color2: c2, ...extra };
  if (kind === 'hair') Object.assign(it, { len: S.hairOpt.len, natural: S.hairOpt.natural, dreads: S.hairOpt.dreads });
  const o = OFF[kind], off = Array.isArray(o) ? o : (o[v] || o._);
  it.x = S.anchor.x + off[0] * S.anchor.s; it.y = S.anchor.y + off[1] * S.anchor.s;
  return it;
}
function insertSorted(it) {
  const z = KINDS[it.kind].z; let i = S.items.length;
  while (i > 0 && KINDS[S.items[i - 1].kind].z > z) i--;
  S.items.splice(i, 0, it);
}
function addItem(kind, v, opts = {}) {
  pushUndo();
  if (SINGLE[kind]) {
    const old = S.items.find(i => i.kind === kind);
    if (old) {
      old.v = v;
      if (!opts.keepColor && kind !== 'hair') { const [c1, c2] = defaultColors(kind, v); old.color = c1; old.color2 = c2; }
      S.sel = old.id; refresh(); return old;
    }
  }
  const it = makeItem(kind, v, opts.extra);
  insertSorted(it); S.sel = it.id; refresh(); return it;
}
function updateAnchor(it) {
  if (!['hair', 'face', 'eyes', 'mouth'].includes(it.kind)) return;
  const o = OFF[it.kind]; S.anchor = { x: it.x - o[0] * it.s, y: it.y - o[1] * it.s, s: it.s };
}

/* ===================== UI: palette ===================== */
function blobSvg(col, seed) {
  let r = seed * 9301 + 49297; const rnd = () => (r = (r * 9301 + 49297) % 233280) / 233280;
  const n = 7, pts = [];
  for (let i = 0; i < n; i++) { const a = i / n * Math.PI * 2, rr = 13 + rnd() * 6; pts.push([20 + Math.cos(a) * rr, 20 + Math.sin(a) * rr]); }
  let d = `M${(pts[0][0] + pts[n - 1][0]) / 2},${(pts[0][1] + pts[n - 1][1]) / 2}`;
  for (let i = 0; i < n; i++) { const p = pts[i], q = pts[(i + 1) % n]; d += ` Q${p[0].toFixed(1)},${p[1].toFixed(1)} ${((p[0] + q[0]) / 2).toFixed(1)},${((p[1] + q[1]) / 2).toFixed(1)}`; }
  const st = col.toLowerCase() === '#ffffff' ? '#999' : shade(col, -0.3);
  return `<svg viewBox="0 0 40 40"><path d="${d}" fill="${col}" stroke="${st}" stroke-width="1.6"/><path d="M13,15 q4,-5 9,-4" stroke="rgba(255,255,255,.55)" stroke-width="2.4" fill="none" stroke-linecap="round"/></svg>`;
}
function buildPalette() {
  const box = $('blobs'); box.innerHTML = '';
  PALETTE.forEach((c, i) => {
    const b = document.createElement('button'); b.className = 'blob'; b.innerHTML = blobSvg(c, i + 3); b.dataset.c = c;
    b.onclick = () => pickColor(c); box.appendChild(b);
  });
}
function currentColors() {
  const it = findSel();
  if (it) return [it.color, it.color2];
  if (S.tab === 'hair') return [S.hairOpt.color, S.hairOpt.color2];
  return [null, null];
}
function syncSlots() {
  const [a, b] = currentColors();
  $('slotA').style.background = a || '#fff'; $('slotB').style.background = b || 'repeating-linear-gradient(45deg,#fff 0 4px,#ddd 4px 8px)';
  $('slotA').classList.toggle('on', S.slot === 0); $('slotB').classList.toggle('on', S.slot === 1);
  const cur = S.slot ? b : a;
  document.querySelectorAll('.blob').forEach(el => el.classList.toggle('on', !!cur && el.dataset.c.toLowerCase() === cur.toLowerCase()));
  $('mix').classList.toggle('on', S.mix);
}
function pickColor(c) {
  const it = findSel();
  const cur = currentColors()[S.slot];
  if (S.mix && cur) { c = mixHex(cur, c, 0.5); S.mix = false; toast('смешано!'); }
  if (it) {
    pushUndo();
    if (S.slot === 0) it.color = c; else it.color2 = c;
    if (it.kind === 'hair') { if (S.slot === 0) S.hairOpt.color = c; else { S.hairOpt.color2 = c; if (it.natural) { it.natural = false; S.hairOpt.natural = false; toast('не натурально: 2 цвета'); } } }
  } else if (S.tab === 'hair') {
    if (S.slot === 0) S.hairOpt.color = c; else S.hairOpt.color2 = c;
  } else { toast('сначала выбери что красить'); return; }
  refresh();
}

/* ===================== UI: panel ===================== */
const THUMB = 132;
function thumb(kind, v, it) {
  const c = document.createElement('canvas'); c.width = c.height = THUMB;
  const x = c.getContext('2d');
  const sample = it || (() => { const [c1, c2] = defaultColors(kind, v); return { kind, v, color: c1, color2: c2, len: Math.min(S.hairOpt.len, 260), natural: S.hairOpt.natural, dreads: S.hairOpt.dreads }; })();
  const b = KINDS[kind].box(sample), bw = b[2] - b[0], bh = b[3] - b[1];
  const k = Math.min((THUMB - 12) / bw, (THUMB - 12) / bh);
  x.translate(THUMB / 2, THUMB / 2); x.scale(k, k); x.translate(-(b[0] + bw / 2), -(b[1] + bh / 2));
  if (kind === 'hair' || kind === 'eyes' || kind === 'mouth' || kind === 'cheek') {
    x.save(); x.globalAlpha = kind === 'hair' ? 0.5 : 0.35;
    if (kind === 'hair') pen(x, ell(0, 0, 76, 96), { fill: '#f8e3d6', lw: 2, col: '#bbb' });
    x.restore();
  }
  drawItem(x, sample);
  return c;
}
function tile(kind, v, label) {
  const b = document.createElement('button'); b.className = 'tile sk';
  b.appendChild(thumb(kind, v)); if (label) b.title = label;
  b.onclick = () => { addItem(kind, v, { keepColor: kind === 'hair' }); };
  return b;
}
function sec(title, extra) { const d = document.createElement('div'); d.className = 'sec'; d.textContent = title; if (extra) d.appendChild(extra); return d; }
function grid(kind, keys, cls) { const g = document.createElement('div'); g.className = 'grid' + (cls ? ' ' + cls : ''); keys.forEach(k => g.appendChild(tile(kind, k, (KINDS[kind].lib[k] || {}).name))); return g; }
function chips(opts, cur, on) {
  const d = document.createElement('div'); d.className = 'chips';
  opts.forEach(([val, label]) => { const b = document.createElement('button'); b.className = 'sk' + (val === cur ? ' on' : ''); b.textContent = label; b.onclick = () => on(val); d.appendChild(b); });
  return d;
}
function curHair() { const s = findSel(); return s && s.kind === 'hair' ? s : S.items.find(i => i.kind === 'hair'); }
function setHairOpt(k, v, live) {
  const h = curHair();
  if (h && !live) pushUndo();
  S.hairOpt[k] = v; if (h) h[k] = v;
  if (live) { render(); return; }
  refresh();
}

const TABS = {
  hair(p) {
    p.appendChild(chips([['long', 'LONG HAIR'], ['short', 'SHORT HAIR'], ['all', 'BOTH']], S.hairSet, v => { S.hairSet = v; buildPanel(); }));
    const keys = Object.keys(HAIR).filter(k => S.hairSet === 'all' || (S.hairSet === 'long' ? HAIR[k].long : HAIR[k].short));
    p.appendChild(grid('hair', keys));
    const h = curHair(), o = h || S.hairOpt;
    const r = document.createElement('label'); r.className = 'ruler';
    r.innerHTML = `<span>нарастить</span><input type="range" min="-40" max="560" step="5" value="${o.len}"><span>любая длина</span>`;
    const inp = r.querySelector('input');
    inp.addEventListener('pointerdown', () => { if (curHair()) pushUndo(); });
    inp.oninput = () => setHairOpt('len', +inp.value, true);
    inp.onchange = () => buildPanel();
    p.appendChild(r);
    p.appendChild(chips([[true, 'натурально'], [false, 'не натурально']], o.natural !== false, v => setHairOpt('natural', v)));
    p.appendChild(chips([[true, 'залокировать'], [false, 'или не надо']], !!o.dreads, v => setHairOpt('dreads', v)));
  },
  face(p) {
    p.appendChild(sec('глаза')); p.appendChild(grid('eyes', Object.keys(EYES)));
    p.appendChild(sec('рот')); p.appendChild(grid('mouth', Object.keys(MOUTH)));
    p.appendChild(sec('щёки')); p.appendChild(grid('cheek', Object.keys(CHEEK)));
    p.appendChild(sec('лицо и тело (можно без фото)')); p.appendChild(grid('face', Object.keys(FACE))); p.appendChild(grid('body', Object.keys(BODY)));
  },
  cloth(p) { p.appendChild(sec('одежда')); p.appendChild(grid('cloth', Object.keys(CLOTH))); },
  deco(p) { p.appendChild(sec('любые стразы и украшения')); p.appendChild(grid('deco', Object.keys(DECO))); },
  who(p) {
    p.appendChild(sec('кто это?'));
    const g = document.createElement('div'); g.className = 'grid words';
    [['BOY', 'boy'], ['GIRL', 'girl'], ['BABY', 'baby'], ['OLD', 'old'], ['MAN', 'man'], ['WOMAN', 'woman']].forEach(([t, k]) => {
      const b = document.createElement('button'); b.className = 'tile sk word'; b.textContent = t; b.onclick = () => preset(k); g.appendChild(b);
    });
    p.appendChild(g);
  },
  photo(p) {
    p.appendChild(sec('стиль'));
    p.appendChild(chips(Object.keys(FILTERS).map(k => [k, FILTERS[k].n]), S.filter, v => { pushUndo(); S.filter = v; refresh(); }));
    p.appendChild(sec('фото'));
    p.appendChild(chips([['cam', '📷 новое фото'], ['gal', '🖼 из галереи'], ['paper', '✏️ без фото'], ['fit', '↺ на место']], null, v => {
      if (v === 'cam') openCam(); else if (v === 'gal') $('file').click();
      else if (v === 'paper') { S.photo = null; S.sketch = null; render(); }
      else { S.pt = { x: 0, y: 0, s: 1 }; render(); }
    }));
    p.appendChild(sec('двигай фото пальцами, когда ничего не выбрано'));
  },
};
function buildPanel() {
  const p = $('panel'), y = p.scrollTop; p.innerHTML = ''; TABS[S.tab](p); p.scrollTop = y;
}
function refresh() {
  $('tools').classList.toggle('hidden', !findSel());
  syncSlots(); buildPanel(); render();
}

/* ===================== presets ("кто?") ===================== */
function preset(k) {
  pushUndo(); const save = undo.length;
  const keep = S.items.filter(i => !['deco', 'cheek'].includes(i.kind));
  S.items = keep;
  const hair = (v, col) => { const it = addItem('hair', v, { keepColor: true }); if (col) { it.color = col; it.natural = true; } return it; };
  const deco = (v, extra) => addItem('deco', v, { extra });
  switch (k) {
    case 'boy': hair('boy'); S.filter = 'none'; break;
    case 'girl': hair('long'); deco('bow'); addItem('eyes', 'cute'); S.filter = 'none'; break;
    case 'baby': hair('bald'); deco('pacifier'); addItem('cheek', 'blush'); S.filter = 'baby'; break;
    case 'old': hair('bald', '#d6d6d6'); deco('glasses'); deco('mustache', { color: '#e6e6e6' }); S.filter = 'old'; break;
    case 'man': hair('boy'); deco('mustache'); deco('beard'); S.filter = 'none'; break;
    case 'woman': hair('wavy'); addItem('mouth', 'lips'); deco('hoops'); deco('necklace'); S.filter = 'none'; break;
  }
  undo.length = save; // one undo step for the whole preset
  S.sel = null; refresh(); toast(k.toUpperCase() + '!');
}

/* ===================== gestures ===================== */
const ptrs = new Map(); let gest = null;
function cvPoint(e) { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height]; }
function hit(x, y) {
  for (let i = S.items.length - 1; i >= 0; i--) {
    const it = S.items[i], b = KINDS[it.kind].box(it);
    const dx = x - it.x, dy = y - it.y, c = Math.cos(-it.r), s = Math.sin(-it.r);
    let lx = (dx * c - dy * s) / it.s, ly = (dx * s + dy * c) / it.s; if (it.flip) lx = -lx;
    const pad = 20 / it.s;
    if (lx > b[0] - pad && lx < b[2] + pad && ly > b[1] - pad && ly < b[3] + pad) return it;
  }
  return null;
}
function startGesture() {
  const pts = [...ptrs.values()], it = findSel();
  const tgt = it ? { x: it.x, y: it.y, s: it.s, r: it.r } : { x: S.pt.x, y: S.pt.y, s: S.pt.s, r: 0 };
  if (pts.length === 1) gest = { mode: 'drag', p0: pts[0], t0: tgt, moved: false };
  else if (pts.length >= 2) {
    const [a, b] = pts;
    gest = { mode: 'pinch', d0: Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, a0: Math.atan2(b[1] - a[1], b[0] - a[0]), c0: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], t0: tgt, moved: true };
  }
}
cv.addEventListener('pointerdown', e => {
  cv.setPointerCapture(e.pointerId);
  const p = cvPoint(e); ptrs.set(e.pointerId, p);
  if (ptrs.size === 1) {
    const it = hit(p[0], p[1]);
    S.sel = it ? it.id : null; gest = null;
    $('tools').classList.toggle('hidden', !it); syncSlots(); render();
    pushUndo(); gestureUndo = true;
  }
  startGesture();
});
let gestureUndo = false;
cv.addEventListener('pointermove', e => {
  if (!ptrs.has(e.pointerId) || !gest) return;
  ptrs.set(e.pointerId, cvPoint(e));
  const pts = [...ptrs.values()], it = findSel(), t = it || null;
  if (gest.mode === 'drag') {
    const dx = pts[0][0] - gest.p0[0], dy = pts[0][1] - gest.p0[1];
    if (Math.hypot(dx, dy) > 6) gest.moved = true;
    if (!gest.moved) return;
    if (t) { t.x = gest.t0.x + dx; t.y = gest.t0.y + dy; }
    else if (S.photo) { S.pt.x = gest.t0.x + dx; S.pt.y = gest.t0.y + dy; }
  } else if (pts.length >= 2) {
    const [a, b] = pts, d = Math.hypot(b[0] - a[0], b[1] - a[1]), ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
    const c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], k = d / gest.d0;
    if (t) {
      t.s = Math.max(0.2, Math.min(12, gest.t0.s * k)); t.r = gest.t0.r + ang - gest.a0;
      t.x = gest.t0.x + c[0] - gest.c0[0]; t.y = gest.t0.y + c[1] - gest.c0[1];
    } else if (S.photo) {
      S.pt.s = Math.max(1, Math.min(6, gest.t0.s * k)); S.pt.x = gest.t0.x + c[0] - gest.c0[0]; S.pt.y = gest.t0.y + c[1] - gest.c0[1];
    }
  }
  render();
});
function endPtr(e) {
  if (!ptrs.has(e.pointerId)) return;
  ptrs.delete(e.pointerId);
  const it = findSel();
  if (ptrs.size === 0) {
    if (gest && !gest.moved && gestureUndo) undo.pop(); // simple tap: nothing changed
    gestureUndo = false; gest = null;
    if (it) updateAnchor(it);
    refresh();
  } else startGesture();
}
cv.addEventListener('pointerup', endPtr); cv.addEventListener('pointercancel', endPtr);

/* selected item buttons */
$('tools').addEventListener('click', e => {
  const t = e.target.closest('button'); if (!t) return; const it = findSel(); if (!it) return;
  pushUndo();
  const i = S.items.indexOf(it);
  switch (t.dataset.t) {
    case 'small': it.s = Math.max(0.2, it.s / 1.12); break;
    case 'big': it.s = Math.min(12, it.s * 1.12); break;
    case 'rotl': it.r -= 0.12; break;
    case 'rotr': it.r += 0.12; break;
    case 'flip': it.flip = !it.flip; break;
    case 'up': if (i < S.items.length - 1) { S.items.splice(i, 1); S.items.splice(i + 1, 0, it); } break;
    case 'down': if (i > 0) { S.items.splice(i, 1); S.items.splice(i - 1, 0, it); } break;
    case 'del': S.items.splice(i, 1); S.sel = null; break;
  }
  updateAnchor(it); refresh();
});

/* ===================== top controls ===================== */
document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => {
  S.tab = b.dataset.tab; document.querySelectorAll('#tabs button').forEach(x => x.classList.toggle('on', x === b));
  $('panel').scrollTop = 0; syncSlots(); buildPanel();
});
$('slotA').onclick = () => { S.slot = 0; syncSlots(); };
$('slotB').onclick = () => { S.slot = 1; syncSlots(); };
$('mix').onclick = () => { S.mix = !S.mix; syncSlots(); if (S.mix) toast('теперь нажми второй цвет'); };
$('custom').oninput = e => pickColor(e.target.value);
$('name').oninput = e => { S.name = e.target.value; render(); };
$('nope').onclick = () => {
  const it = findSel();
  if (it) { pushUndo(); S.items.splice(S.items.indexOf(it), 1); S.sel = null; refresh(); toast('убрано'); }
  else popUndo();
};

/* ===================== save ===================== */
let lastImage = null;
$('make').onclick = async () => {
  try { await document.fonts.load('700 96px Hand'); } catch (e) { /* ignore */ }
  const out = document.createElement('canvas'); out.width = W; out.height = H;
  const c = out.getContext('2d'); paint(c, false);
  c.save(); c.translate(W - 70, H - 60); c.rotate(-0.12);
  c.font = '700 64px Hand, cursive'; c.textAlign = 'right'; c.fillStyle = 'rgba(200,16,46,.85)'; c.fillText('MADE ✓', 0, 0); c.restore();
  lastImage = out.toDataURL('image/jpeg', 0.92);
  $('result').src = lastImage; $('done').classList.remove('hidden');
  if (window.Android) setTimeout(() => window.Android.saveImage(lastImage), 50);
  else { const a = document.createElement('a'); a.href = lastImage; a.download = 'made.jpg'; a.click(); }
};
$('share').onclick = async () => {
  if (!lastImage) return;
  if (window.Android) { window.Android.shareImage(lastImage); return; }
  try { const blob = await (await fetch(lastImage)).blob(); await navigator.share({ files: [new File([blob], 'made.jpg', { type: 'image/jpeg' })] }); } catch (e) { toast('не получилось'); }
};
$('again').onclick = () => $('done').classList.add('hidden');

/* ===================== photo: camera + gallery ===================== */
let stream = null, facing = 'user';
async function openCam() {
  $('cam').classList.remove('hidden');
  try {
    if (stream) stream.getTracks().forEach(t => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width: { ideal: 1440 }, height: { ideal: 1440 } }, audio: false });
    const v = $('video'); v.srcObject = stream; v.classList.toggle('mirror', facing === 'user'); await v.play().catch(() => {});
  } catch (e) {
    closeCam(); toast('камера не открылась — выбери фото'); setTimeout(() => $('file').click(), 400);
  }
}
function closeCam() { if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; $('cam').classList.add('hidden'); }
$('camClose').onclick = closeCam;
$('camFlip').onclick = () => { facing = facing === 'user' ? 'environment' : 'user'; openCam(); };
$('shoot').onclick = () => {
  const v = $('video'); if (!v.videoWidth) return;
  const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight; const x = c.getContext('2d');
  if (facing === 'user') { x.translate(c.width, 0); x.scale(-1, 1); }
  x.drawImage(v, 0, 0); closeCam(); setPhoto(c);
};
$('file').onchange = e => {
  const f = e.target.files && e.target.files[0]; e.target.value = ''; if (!f) return;
  const img = new Image();
  img.onload = () => {
    const k = Math.min(1, 1800 / Math.max(img.naturalWidth, img.naturalHeight));
    const c = document.createElement('canvas'); c.width = Math.round(img.naturalWidth * k); c.height = Math.round(img.naturalHeight * k);
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height); URL.revokeObjectURL(img.src); setPhoto(c);
  };
  img.onerror = () => toast('это не картинка');
  img.src = URL.createObjectURL(f);
};
function setPhoto(c) {
  S.photo = c; S.sketch = null; S.pt = { x: 0, y: 0, s: 1 };
  $('start').classList.add('hidden');
  if (!S.items.length) toast('выбери причёску 👇 и двигай пальцем');
  refresh();
}
function startPaper() {
  $('start').classList.add('hidden'); S.photo = null; S.items = []; undo = [];
  S.anchor = { x: 540, y: 470, s: 2.3 };
  insertSorted(makeItem('face', 'oval'));
  insertSorted(makeItem('eyes', 'anime'));
  insertSorted(makeItem('mouth', 'smile'));
  insertSorted(makeItem('cheek', 'blush'));
  insertSorted(makeItem('cloth', 'dress'));
  insertSorted(makeItem('hair', 'buns'));
  S.sel = null; refresh();
}
$('goCam').onclick = openCam;
$('goGal').onclick = () => $('file').click();
$('goPaper').onclick = startPaper;

window.onBack = () => {
  if (!$('cam').classList.contains('hidden')) { closeCam(); return true; }
  if (!$('done').classList.contains('hidden')) { $('done').classList.add('hidden'); return true; }
  if (findSel()) { S.sel = null; refresh(); return true; }
  if ($('start').classList.contains('hidden')) { $('start').classList.remove('hidden'); return true; }
  return false;
};

/* ===================== start screen doodles ===================== */
function doodles() {
  const host = document.querySelector('.doodles'); const c = document.createElement('canvas');
  const w = innerWidth, h = innerHeight, dpr = Math.min(2, devicePixelRatio || 1);
  c.width = w * dpr; c.height = h * dpr; host.appendChild(c); const x = c.getContext('2d'); x.scale(dpr, dpr);
  const list = [['deco', 'heart', '#e8384f'], ['deco', 'star', '#f5c542'], ['eyes', 'anime', '#3f7fd6'], ['deco', 'gems', '#8fd3ff'], ['deco', 'crown', '#f5c542'],
    ['mouth', 'grin', '#ff8fa3'], ['deco', 'bow', '#ff8fc7'], ['eyes', 'heart', '#e8384f'], ['deco', 'flower', '#7b2fbe'], ['deco', 'sparkles', '#2bb3b1']];
  const spots = [[.12, .08], [.85, .07], [.5, .05], [.1, .9], [.88, .92], [.15, .45], [.86, .4], [.5, .95], [.1, .68], [.9, .66]];
  list.forEach(([kind, v, col], i) => {
    const [sx, sy] = spots[i]; x.save(); x.translate(sx * w, sy * h); x.rotate((i % 3 - 1) * 0.25); x.scale(0.38, 0.38);
    x.globalAlpha = 0.85; drawItem(x, { kind, v, color: col, color2: '#fff', len: 100 }); x.restore();
  });
}

/* ===================== boot ===================== */
buildPalette(); refresh();
document.fonts.ready.then(() => { doodles(); render(); });
