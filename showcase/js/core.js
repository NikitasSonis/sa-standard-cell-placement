/* Core rendering: heat palette, chip renderer (with bloom), line charts, run tracks, transport. */
"use strict";

const DPR = () => Math.min(window.devicePixelRatio || 1, 2);
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const lerp = (a, b, f) => a + (b - a) * f;

/* ---------- formatting ---------- */
function fmtInt(v) { return Math.round(v).toLocaleString("en-US"); }
function fmtT(T) {
  if (T === null || T === undefined || !isFinite(T)) return "-";
  if (T === 0) return "0";
  if (T >= 100) return T.toFixed(0);
  if (T >= 10) return T.toFixed(1);
  if (T >= 1) return T.toFixed(2);
  return T.toFixed(3);
}
function fmtMoves(m) {
  if (m >= 1e6) return (m / 1e6).toFixed(m >= 1e7 ? 1 : 2) + " M";
  if (m >= 1e3) return (m / 1e3).toFixed(m >= 1e5 ? 0 : 1) + " k";
  return String(Math.round(m));
}
function fmtTick(v) {
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toLocaleString("en-US", { maximumFractionDigits: 1 }) + "M";
  if (a >= 1e3) return (v / 1e3).toLocaleString("en-US", { maximumFractionDigits: 1 }) + "k";
  if (a >= 1 || a === 0) return v.toLocaleString("en-US", { maximumFractionDigits: 2 });
  return String(+v.toPrecision(2));
}

/* ---------- heat palette: short wire (cyan) -> long wire (red) ---------- */
const HEAT_STOPS = [
  [0.0, [34, 211, 238]],
  [0.3, [74, 222, 128]],
  [0.55, [250, 204, 21]],
  [0.75, [251, 146, 60]],
  [1.0, [244, 63, 94]],
];
function heatRGB(t) {
  t = clamp(t, 0, 1);
  for (let i = 1; i < HEAT_STOPS.length; i++) {
    const [t1, c1] = HEAT_STOPS[i];
    if (t <= t1) {
      const [t0, c0] = HEAT_STOPS[i - 1];
      const f = (t - t0) / (t1 - t0);
      return [lerp(c0[0], c1[0], f) | 0, lerp(c0[1], c1[1], f) | 0, lerp(c0[2], c1[2], f) | 0];
    }
  }
  return HEAT_STOPS[HEAT_STOPS.length - 1][1];
}
const BUCKETS = 32;
const HEAT_CSS = Array.from({ length: BUCKETS }, (_, i) => {
  const [r, g, b] = heatRGB(i / (BUCKETS - 1));
  return `rgb(${r},${g},${b})`;
});

/* ---------- prepared circuit ---------- */
function prepareCircuit(c) {
  if (c._prepared) return c;
  const cellNets = Array.from({ length: c.cells }, () => []);
  c.nets.forEach((pins, n) => pins.forEach((p) => cellNets[p].push(n)));
  c.cellNets = cellNets;
  if (c.planted) {
    const px = c.planted.map((s) => s % c.cols);
    const py = c.planted.map((s) => Math.floor(s / c.cols));
    const sx = Math.max(...px) + 1, sy = Math.max(...py) + 1;
    c.plantedColor = c.planted.map((_, i) => {
      const u = px[i] / Math.max(1, sx - 1), v = py[i] / Math.max(1, sy - 1);
      return `hsl(${(330 * u).toFixed(0)},92%,${(40 + 30 * v).toFixed(0)}%)`;
    });
  }
  c._prepared = true;
  return c;
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y);
  g.arcTo(x + w, y, x + w, y + h, r);
  g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r);
  g.arcTo(x, y, x + w, y, r);
  g.closePath();
}

function slotsToXY(slots, cols) {
  const xs = new Float32Array(slots.length), ys = new Float32Array(slots.length);
  for (let i = 0; i < slots.length; i++) { xs[i] = slots[i] % cols; ys[i] = Math.floor(slots[i] / cols); }
  return [xs, ys];
}

/* ---------- chip renderer ---------- */
class ChipView {
  constructor(host, circuit, opts = {}) {
    this.host = host;
    this.opts = Object.assign({ mode: "stress", bloom: true, wireAlpha: 1, pins: true }, opts);
    this.mode = this.opts.mode;
    this.sharp = document.createElement("canvas");
    host.appendChild(this.sharp);
    if (this.opts.bloom) {
      this.bloom = document.createElement("canvas");
      this.bloom.className = "bloom";
      host.appendChild(this.bloom);
    }
    this.bg = document.createElement("canvas");
    this.last = null;
    this.setCircuit(circuit);
    this.ro = new ResizeObserver(() => { this.resize(); if (this.last) this.render(...this.last); });
    this.ro.observe(host);
  }

  setCircuit(c) {
    this.c = prepareCircuit(c);
    this.cellHeat = new Float32Array(c.cells);
    this.cellDeg = new Float32Array(c.cells);
    for (let i = 0; i < c.cells; i++) this.cellDeg[i] = c.cellNets[i].length || 1;
    this.netAlpha = Math.min(0.85, 10 / Math.sqrt(c.nets.length));
    this.lenRef = Math.max(2, 0.42 * (c.rows + c.cols));
    if (this.mode === "planted" && !c.planted) this.mode = "stress";
    this.last = null;
    this.resize();
  }

  setMode(mode) {
    this.mode = mode === "planted" && !this.c.planted ? "stress" : mode;
    if (this.last) this.render(...this.last);
  }

  resize() {
    const r = this.host.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) { this.W = 0; return; }
    const dpr = DPR();
    this.W = r.width; this.H = r.height;
    for (const cv of [this.sharp, this.bloom, this.bg]) {
      if (!cv) continue;
      cv.width = Math.round(r.width * dpr);
      cv.height = Math.round(r.height * dpr);
    }
    const { rows, cols } = this.c;
    const pad = this.opts.pins ? 26 : 8;
    this.pitch = Math.min((r.width - 2 * pad) / cols, (r.height - 2 * pad) / rows);
    this.ox = (r.width - this.pitch * cols) / 2;
    this.oy = (r.height - this.pitch * rows) / 2;
    this.drawBackground(dpr);
  }

  drawBackground(dpr) {
    const g = this.bg.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, this.W, this.H);
    const { rows, cols } = this.c;
    const p = this.pitch, m = p * 0.45;
    const x0 = this.ox - m, y0 = this.oy - m, w = cols * p + 2 * m, h = rows * p + 2 * m;
    if (this.opts.pins) {
      g.fillStyle = "rgba(140,160,200,0.22)";
      const pl = Math.min(14, p * 0.35), pw = Math.max(1.5, p * 0.16);
      for (let i = 0; i < cols; i++) {
        const x = this.ox + (i + 0.5) * p - pw / 2;
        g.fillRect(x, y0 - pl, pw, pl - 2);
        g.fillRect(x, y0 + h + 2, pw, pl - 2);
      }
      for (let j = 0; j < rows; j++) {
        const y = this.oy + (j + 0.5) * p - pw / 2;
        g.fillRect(x0 - pl, y, pl - 2, pw);
        g.fillRect(x0 + w + 2, y, pl - 2, pw);
      }
    }
    const grad = g.createLinearGradient(x0, y0, x0 + w, y0 + h);
    grad.addColorStop(0, "#0d1526");
    grad.addColorStop(1, "#080c17");
    g.fillStyle = grad;
    roundRect(g, x0, y0, w, h, Math.min(16, p * 0.5));
    g.fill();
    g.strokeStyle = "rgba(120,150,210,0.32)";
    g.lineWidth = 1;
    g.stroke();
    const s = p * 0.72;
    g.strokeStyle = "rgba(120,150,210,0.10)";
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      g.strokeRect(this.ox + (i + 0.5) * p - s / 2 + 0.5, this.oy + (j + 0.5) * p - s / 2 + 0.5, s - 1, s - 1);
    }
  }

  render(xs, ys) {
    this.last = [xs, ys];
    if (!this.W) { this.resize(); if (!this.W) return; }
    const dpr = DPR();
    const g = this.sharp.getContext("2d");
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, this.sharp.width, this.sharp.height);
    g.drawImage(this.bg, 0, 0);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);

    const c = this.c, p = this.pitch, ox = this.ox + p / 2, oy = this.oy + p / 2;
    const planted = this.mode === "planted";
    const paths = new Array(BUCKETS);
    for (let b = 0; b < BUCKETS; b++) paths[b] = null;
    this.cellHeat.fill(0);
    const nets = c.nets, L = this.lenRef;
    for (let n = 0; n < nets.length; n++) {
      const pins = nets[n];
      let minx = Infinity, maxx = -Infinity, miny = Infinity, maxy = -Infinity, sx = 0, sy = 0;
      for (let k = 0; k < pins.length; k++) {
        const x = xs[pins[k]], y = ys[pins[k]];
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
        sx += x; sy += y;
      }
      const k = pins.length, minH = Math.ceil(2 * Math.sqrt(k) - 2);
      const t = Math.pow(clamp((maxx - minx + maxy - miny - minH) / (L - minH), 0, 1), 1.3);
      for (let k = 0; k < pins.length; k++) this.cellHeat[pins[k]] += t;
      const b = Math.round(t * (BUCKETS - 1));
      const path = paths[b] || (paths[b] = new Path2D());
      if (pins.length === 2) {
        path.moveTo(ox + xs[pins[0]] * p, oy + ys[pins[0]] * p);
        path.lineTo(ox + xs[pins[1]] * p, oy + ys[pins[1]] * p);
      } else {
        const cx = ox + (sx / pins.length) * p, cy = oy + (sy / pins.length) * p;
        for (let k = 0; k < pins.length; k++) {
          path.moveTo(cx, cy);
          path.lineTo(ox + xs[pins[k]] * p, oy + ys[pins[k]] * p);
        }
      }
    }

    g.globalCompositeOperation = "lighter";
    g.lineCap = "round";
    g.lineWidth = clamp(p * 0.075, 0.8, 2.6);
    g.globalAlpha = this.netAlpha * this.opts.wireAlpha * (planted ? 0.3 : 1);
    for (let b = 0; b < BUCKETS; b++) {
      if (!paths[b]) continue;
      g.strokeStyle = planted ? "rgb(170,190,230)" : HEAT_CSS[b];
      g.stroke(paths[b]);
    }
    g.globalAlpha = 1;
    g.globalCompositeOperation = "source-over";

    const s = p * 0.72, r = Math.min(s * 0.24, 6);
    for (let i = 0; i < c.cells; i++) {
      g.fillStyle = planted
        ? c.plantedColor[i]
        : HEAT_CSS[Math.round(clamp(this.cellHeat[i] / this.cellDeg[i], 0, 1) * (BUCKETS - 1))];
      roundRect(g, ox + xs[i] * p - s / 2, oy + ys[i] * p - s / 2, s, s, r);
      g.fill();
    }
    if (s > 9) {
      g.fillStyle = "rgba(255,255,255,0.16)";
      for (let i = 0; i < c.cells; i++) {
        g.fillRect(ox + xs[i] * p - s * 0.32, oy + ys[i] * p - s * 0.36, s * 0.64, s * 0.1);
      }
    }

    if (this.bloom) {
      const bg = this.bloom.getContext("2d");
      bg.setTransform(1, 0, 0, 1, 0, 0);
      bg.clearRect(0, 0, this.bloom.width, this.bloom.height);
      bg.drawImage(this.sharp, 0, 0);
    }
  }

  flash() {
    this.host.classList.remove("flash");
    void this.host.offsetWidth;
    this.host.classList.add("flash");
  }
}

/* ---------- recorded run with interpolation between snapshot frames ---------- */
class RunTrack {
  constructor(run, circuit) {
    this.run = run;
    this.c = prepareCircuit(circuit);
    const F = run.frames.length;
    this.F = F;
    this.fx = []; this.fy = [];
    this.fit = new Float64Array(F); this.fT = new Float64Array(F); this.fcost = new Float64Array(F);
    run.frames.forEach((f, i) => {
      const [x, y] = slotsToXY(f.slots, circuit.cols);
      this.fx.push(x); this.fy.push(y);
      this.fit[i] = f.it; this.fT[i] = f.T; this.fcost[i] = f.cost;
    });
    this.xs = new Float32Array(circuit.cells);
    this.ys = new Float32Array(circuit.cells);
    this.quench = !(run.T0 > 0);
    this.hist = run.history;
  }

  positions(f) {
    f = clamp(f, 0, this.F - 1);
    const i = Math.min(Math.floor(f), this.F - 2), u = f - i;
    const ax = this.fx[i], ay = this.fy[i], bx = this.fx[i + 1], by = this.fy[i + 1];
    for (let k = 0; k < ax.length; k++) {
      this.xs[k] = ax[k] + (bx[k] - ax[k]) * u;
      this.ys[k] = ay[k] + (by[k] - ay[k]) * u;
    }
    return [this.xs, this.ys];
  }

  _interp(arr, f) {
    f = clamp(f, 0, this.F - 1);
    const i = Math.min(Math.floor(f), this.F - 2), u = f - i;
    return arr[i] + (arr[i + 1] - arr[i]) * u;
  }
  cost(f) { return this._interp(this.fcost, f); }
  iteration(f) { return this._interp(this.fit, f); }
  T(f) {
    f = clamp(f, 0, this.F - 1);
    const i = Math.min(Math.floor(f), this.F - 2), u = f - i;
    const a = this.fT[i], b = this.fT[i + 1];
    if (a <= 0 || b <= 0) return lerp(a, b, u);
    return Math.exp(lerp(Math.log(a), Math.log(b), u));
  }

  /* frame index (float) at which the run has performed `it` moves */
  frameAtIteration(it) {
    const a = this.fit;
    if (it <= a[0]) return 0;
    if (it >= a[this.F - 1]) return this.F - 1;
    let lo = 0, hi = this.F - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (a[mid] <= it) lo = mid; else hi = mid; }
    return lo + (it - a[lo]) / Math.max(1, a[hi] - a[lo]);
  }

  /* frame index (float) at which the temperature has dropped to T */
  frameAtT(T) {
    const a = this.fT;
    if (T >= a[0]) return 0;
    if (T <= a[this.F - 1]) return this.F - 1;
    let lo = 0, hi = this.F - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (a[mid] >= T) lo = mid; else hi = mid; }
    return lo + Math.log(a[lo] / T) / Math.max(1e-12, Math.log(a[lo] / a[hi]));
  }

  /* index into the per-step history at `it` moves */
  historyIndex(it) {
    const a = this.hist.it;
    if (!a.length) return -1;
    let lo = 0, hi = a.length - 1;
    if (it >= a[hi]) return hi;
    if (it < a[0]) return 0;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (a[mid] <= it) lo = mid; else hi = mid; }
    return lo;
  }
}

/* ---------- line chart ---------- */
class LineChart {
  constructor(canvas, opts) {
    this.cv = canvas;
    this.o = Object.assign({ x: {}, y: {}, y2: null, margin: null }, opts);
  }

  _size() {
    const r = this.cv.getBoundingClientRect();
    const dpr = DPR();
    const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
    if (this.cv.width !== w || this.cv.height !== h) { this.cv.width = w; this.cv.height = h; }
    this.W = r.width; this.H = r.height;
    const g = this.cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return g;
  }

  static domain(ax, values) {
    let lo = ax.min, hi = ax.max;
    if (lo === undefined || hi === undefined) {
      let a = Infinity, b = -Infinity;
      for (const arr of values) for (const v of arr) {
        if (v === null || !isFinite(v) || (ax.log && v <= 0)) continue;
        if (v < a) a = v;
        if (v > b) b = v;
      }
      if (!isFinite(a)) { a = 0; b = 1; }
      const d = ax.log ? 0 : (b - a) * 0.06;
      if (lo === undefined) lo = a - d;
      if (hi === undefined) hi = b + d;
    }
    if (!(hi > lo)) hi = lo + 1;
    return [lo, hi];
  }

  static ticks(ax, lo, hi) {
    const out = [];
    if (ax.log) {
      const dec = Math.log10(hi / lo);
      for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
        for (const m of dec > 3.2 ? [1] : [1, 2, 5]) {
          const v = m * Math.pow(10, e);
          if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
        }
      }
      return out;
    }
    const n = ax.ticks || 5;
    const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => raw <= s);
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toPrecision(12));
    return out;
  }

  draw(d) {
    const g = this._size();
    const o = this.o;
    const W = this.W, H = this.H;
    if (W < 10 || H < 10) return;
    g.clearRect(0, 0, W, H);
    const m = Object.assign({ l: 50, r: o.y2 ? 46 : 12, t: 10, b: 32 }, o.margin || {});
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const series = d.series || [];
    const xd = LineChart.domain(o.x, series.filter((s) => !s.noDomain).map((s) => s.x));
    const yd = LineChart.domain(o.y, series.filter((s) => s.axis !== "y2" && !s.noDomain).map((s) => s.y));
    const y2d = o.y2 ? LineChart.domain(o.y2, series.filter((s) => s.axis === "y2").map((s) => s.y)) : null;
    const tf = (ax, [lo, hi]) => (v) => {
      const f = ax.log ? (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo)) : (v - lo) / (hi - lo);
      return ax.reverse ? 1 - f : f;
    };
    const fx = tf(o.x, xd), fy = tf(o.y, yd), fy2 = y2d ? tf(o.y2, y2d) : null;
    const X = (v) => m.l + fx(v) * pw;
    const Y = (v) => m.t + (1 - fy(v)) * ph;
    const Y2 = (v) => m.t + (1 - fy2(v)) * ph;

    g.font = "11px Segoe UI, system-ui, sans-serif";
    g.textBaseline = "middle";
    g.strokeStyle = "rgba(120,150,210,0.12)";
    g.fillStyle = "#7f8aa6";
    g.lineWidth = 1;
    for (const v of LineChart.ticks(o.y, ...yd)) {
      const y = Math.round(Y(v)) + 0.5;
      g.beginPath(); g.moveTo(m.l, y); g.lineTo(m.l + pw, y); g.stroke();
      g.textAlign = "right"; g.fillText(fmtTick(v), m.l - 6, y);
    }
    if (o.y2) {
      g.fillStyle = o.y2.color || "#7f8aa6";
      g.textAlign = "left";
      for (const v of LineChart.ticks(o.y2, ...y2d)) g.fillText(o.y2.fmt ? o.y2.fmt(v) : fmtTick(v), m.l + pw + 6, Y2(v));
      g.fillStyle = "#7f8aa6";
    }
    g.textBaseline = "top";
    for (const v of LineChart.ticks(o.x, ...xd)) {
      const x = Math.round(X(v)) + 0.5;
      g.beginPath(); g.moveTo(x, m.t); g.lineTo(x, m.t + ph); g.stroke();
      g.textAlign = "center"; g.fillText(o.x.fmt ? o.x.fmt(v) : fmtTick(v), x, m.t + ph + 5);
    }
    if (o.x.label) { g.textAlign = "right"; g.fillStyle = "#56617a"; g.fillText(o.x.label, m.l + pw, m.t + ph + 18); }
    if (o.y.label) {
      g.save(); g.translate(10, m.t + ph / 2); g.rotate(-Math.PI / 2);
      g.textAlign = "center"; g.fillStyle = "#56617a"; g.fillText(o.y.label, 0, -6); g.restore();
    }

    g.save();
    g.beginPath(); g.rect(m.l, m.t - 2, pw, ph + 4); g.clip();
    for (const b of d.bands || []) {
      const x1 = X(b.from), x2 = X(b.to);
      g.fillStyle = b.color;
      g.fillRect(Math.min(x1, x2), m.t, Math.abs(x2 - x1), ph);
    }
    for (const hl of d.hlines || []) {
      const y = Y(hl.y);
      g.strokeStyle = hl.color; g.setLineDash(hl.dash || [5, 4]); g.lineWidth = 1.2;
      g.beginPath(); g.moveTo(m.l, y); g.lineTo(m.l + pw, y); g.stroke(); g.setLineDash([]);
      if (hl.label) { g.fillStyle = hl.color; g.textAlign = "right"; g.textBaseline = "bottom"; g.fillText(hl.label, m.l + pw - 4, y - 2); }
    }
    for (const s of series) {
      const n = s.n === undefined ? s.x.length : Math.min(s.n, s.x.length);
      const Yf = s.axis === "y2" ? Y2 : Y;
      g.beginPath();
      let started = false, lx = 0, ly = 0;
      for (let i = 0; i < n; i++) {
        const xv = s.x[i], yv = s.y[i];
        if (yv === null || xv === null || !isFinite(yv) || (o.x.log && xv <= 0)) continue;
        lx = X(xv); ly = Yf(yv);
        if (!started) { g.moveTo(lx, ly); started = true; } else g.lineTo(lx, ly);
      }
      if (s.tail && isFinite(s.tail.y) && !(o.x.log && s.tail.x <= 0)) {
        lx = X(s.tail.x); ly = Yf(s.tail.y);
        if (!started) { g.moveTo(lx, ly); started = true; } else g.lineTo(lx, ly);
      }
      if (!started) continue;
      g.strokeStyle = s.color;
      g.globalAlpha = s.alpha === undefined ? 1 : s.alpha;
      g.lineWidth = s.width || 2;
      g.setLineDash(s.dash || []);
      if (s.glow) { g.shadowColor = s.color; g.shadowBlur = 10; }
      g.stroke();
      g.shadowBlur = 0; g.setLineDash([]); g.globalAlpha = 1;
      if (s.dot) {
        g.fillStyle = s.color; g.shadowColor = s.color; g.shadowBlur = 14;
        g.beginPath(); g.arc(lx, ly, 4.5, 0, Math.PI * 2); g.fill(); g.shadowBlur = 0;
      }
    }
    for (const mk of d.markers || []) {
      const x = X(mk.x);
      g.strokeStyle = mk.color || "#fff"; g.setLineDash(mk.dash || [3, 3]); g.lineWidth = 1.3;
      g.beginPath(); g.moveTo(x, m.t); g.lineTo(x, m.t + ph); g.stroke(); g.setLineDash([]);
      if (mk.label) {
        g.fillStyle = mk.color || "#fff"; g.textAlign = mk.align || "left"; g.textBaseline = "top";
        g.font = "600 12px Segoe UI, system-ui, sans-serif";
        g.fillText(mk.label, x + (mk.align === "right" ? -5 : 5), m.t + 3);
        g.font = "11px Segoe UI, system-ui, sans-serif";
      }
    }
    if (d.cursor !== undefined && d.cursor !== null && isFinite(d.cursor)) {
      const x = X(d.cursor);
      g.strokeStyle = "rgba(255,255,255,0.5)"; g.lineWidth = 1;
      g.beginPath(); g.moveTo(x, m.t); g.lineTo(x, m.t + ph); g.stroke();
    }
    g.restore();
  }
}

/* ---------- transport (play / scrub / speed) ---------- */
class Transport {
  constructor(el, opts) {
    this.o = Object.assign({ duration: 14, speeds: [0.5, 1, 2, 4], label: () => "" }, opts);
    this.p = 0; this.playing = false; this.speed = 1;
    el.innerHTML = `
      <button class="play" title="Play / pause (Space)">▶</button>
      <button class="restart" title="Restart (R)">⟲ Restart</button>
      <div class="timeline"><input type="range" min="0" max="10000" value="0"></div>
      <span class="tlabel"></span>
      <div class="speed">${this.o.speeds.map((s) => `<button data-s="${s}" class="${s === 1 ? "on" : ""}">${s}×</button>`).join("")}</div>`;
    this.btn = el.querySelector(".play");
    this.range = el.querySelector("input");
    this.lbl = el.querySelector(".tlabel");
    this.btn.onclick = () => this.toggle();
    el.querySelector(".restart").onclick = () => this.restart(true);
    this.range.oninput = () => { this.p = this.range.value / 10000; this.pause(); this.changed(); };
    el.querySelectorAll(".speed button").forEach((b) => (b.onclick = () => {
      this.speed = +b.dataset.s;
      el.querySelectorAll(".speed button").forEach((x) => x.classList.toggle("on", x === b));
    }));
  }
  changed() {
    this.range.value = Math.round(this.p * 10000);
    this.lbl.textContent = this.o.label(this.p);
    if (this.o.onChange) this.o.onChange(this.p);
  }
  play() { if (this.p >= 1) { this.p = 0; if (this.o.onRestart) this.o.onRestart(); } this.playing = true; this.btn.textContent = "❚❚"; }
  pause() { this.playing = false; this.btn.textContent = "▶"; }
  toggle() { this.playing ? this.pause() : this.play(); }
  restart(play) { this.p = 0; if (this.o.onRestart) this.o.onRestart(); this.changed(); if (play) this.play(); }
  seek(p) { this.p = clamp(p, 0, 1); this.changed(); }
  nudge(d) { this.pause(); this.seek(this.p + d); }
  tick(dt) {
    if (!this.playing) return false;
    this.p = Math.min(1, this.p + (dt / this.o.duration) * this.speed);
    if (this.p >= 1) this.pause();
    this.changed();
    return true;
  }
}
