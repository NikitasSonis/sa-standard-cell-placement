/* Live simulated annealing in the browser - a JavaScript port of saplace.annealer (same move set,
   same Metropolis acceptance, same incremental HPWL, 10 N moves per temperature, T_min = 0.01). */
"use strict";

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function exponentialLevels(T0, Tmin, alpha) {
  return Math.floor(Math.log(Tmin / T0) / Math.log(alpha) + 1e-9) + 1;
}

class LiveSA {
  constructor(circuit, seed = 1) {
    this.c = prepareCircuit(circuit);
    const c = this.c;
    this.N = c.cells;
    this.slots = c.rows * c.cols;
    this.nets = c.nets;
    this.cellNets = c.cellNets;
    this.mark = new Int32Array(c.nets.length);
    this.stamp = 0;
    this.netCost = new Float64Array(c.nets.length);
    this.affN = new Int32Array(c.nets.length);
    this.affC = new Float64Array(c.nets.length);
    this.xs = new Float32Array(this.N);
    this.ys = new Float32Array(this.N);
    this.Tmin = 0.01;
    this.movesPerTemp = 10 * this.N;
    this.reset(seed);
  }

  reset(seed) {
    this.rng = mulberry32(seed);
    const perm = Array.from({ length: this.slots }, (_, i) => i);
    for (let i = this.slots - 1; i > 0; i--) {
      const j = Math.floor(this.rng() * (i + 1));
      [perm[i], perm[j]] = [perm[j], perm[i]];
    }
    this.slotOf = new Int32Array(this.N);
    this.cellAt = new Int32Array(this.slots).fill(-1);
    this.cx = new Int32Array(this.N);
    this.cy = new Int32Array(this.N);
    for (let i = 0; i < this.N; i++) this._place(i, perm[i]);
    this.total = 0;
    for (let n = 0; n < this.nets.length; n++) { this.netCost[n] = this._netHPWL(n); this.total += this.netCost[n]; }
    this.initial = this.total;
    this.startSlots = Int32Array.from(this.slotOf);
    this.running = false;
    this.done = false;
    this.history = [];
    this.iterations = 0;
  }

  restoreStart() {
    this.cellAt.fill(-1);
    for (let i = 0; i < this.N; i++) this._place(i, this.startSlots[i]);
    this.total = 0;
    for (let n = 0; n < this.nets.length; n++) { this.netCost[n] = this._netHPWL(n); this.total += this.netCost[n]; }
  }

  _place(cell, slot) {
    this.slotOf[cell] = slot;
    this.cellAt[slot] = cell;
    this.cx[cell] = slot % this.c.cols;
    this.cy[cell] = Math.floor(slot / this.c.cols);
  }

  _netHPWL(n) {
    const pins = this.nets[n], cx = this.cx, cy = this.cy;
    let x0 = cx[pins[0]], x1 = x0, y0 = cy[pins[0]], y1 = y0;
    for (let k = 1; k < pins.length; k++) {
      const x = cx[pins[k]], y = cy[pins[k]];
      if (x < x0) x0 = x; else if (x > x1) x1 = x;
      if (y < y0) y0 = y; else if (y > y1) y1 = y;
    }
    return x1 - x0 + y1 - y0;
  }

  /* cost change of moving cell a to slot t (swap with its occupant); no side effects */
  delta(a, t) {
    const b = this.cellAt[t];
    const stamp = ++this.stamp;
    const mark = this.mark, na = this.cellNets[a];
    for (let i = 0; i < na.length; i++) mark[na[i]] = stamp;
    const nb = b >= 0 ? this.cellNets[b] : null;
    if (nb) for (let i = 0; i < nb.length; i++) mark[nb[i]] = mark[nb[i]] === stamp ? -stamp : stamp;
    const ax = this.cx[a], ay = this.cy[a], tx = t % this.c.cols, ty = Math.floor(t / this.c.cols);
    this.cx[a] = tx; this.cy[a] = ty;
    if (b >= 0) { this.cx[b] = ax; this.cy[b] = ay; }
    let d = 0, k = 0;
    for (let i = 0; i < na.length; i++) {
      const n = na[i];
      if (mark[n] !== stamp) continue;
      const nc = this._netHPWL(n);
      d += nc - this.netCost[n]; this.affN[k] = n; this.affC[k++] = nc;
    }
    if (nb) for (let i = 0; i < nb.length; i++) {
      const n = nb[i];
      if (mark[n] !== stamp) continue;
      const nc = this._netHPWL(n);
      d += nc - this.netCost[n]; this.affN[k] = n; this.affC[k++] = nc;
    }
    this.cx[a] = ax; this.cy[a] = ay;
    if (b >= 0) { this.cx[b] = tx; this.cy[b] = ty; }
    this.pending = k; this.pa = a; this.pt = t; this.pd = d;
    return d;
  }

  commit() {
    for (let i = 0; i < this.pending; i++) this.netCost[this.affN[i]] = this.affC[i];
    const a = this.pa, t = this.pt, s = this.slotOf[a], b = this.cellAt[t];
    this._place(a, t);
    if (b >= 0) this._place(b, s); else this.cellAt[s] = -1;
    this.total += this.pd;
  }

  _propose() {
    const a = Math.floor(this.rng() * this.N);
    let t = Math.floor(this.rng() * (this.slots - 1));
    if (t >= this.slotOf[a]) t += 1;
    return [a, t];
  }

  autoT0(samples = 500, chi0 = 0.9) {
    let sum = 0, cnt = 0;
    for (let i = 0; i < samples; i++) {
      const [a, t] = this._propose();
      const d = this.delta(a, t);
      if (d > 0) { sum += d; cnt++; }
    }
    return cnt ? -(sum / cnt) / Math.log(chi0) : 1;
  }

  start({ alpha, T0, greedy }) {
    this.alpha = alpha; this.T0 = T0; this.greedy = greedy;
    this.T = greedy ? 0 : T0;
    this.budget = greedy ? exponentialLevels(T0, this.Tmin, 0.99) * this.movesPerTemp : Infinity;
    this.levelMoves = 0; this.upProp = 0; this.upAcc = 0;
    this.iterations = 0; this.history = []; this.done = false; this.running = true;
    this.best = this.total;
  }

  /* perform up to `budget` moves; returns true when the run has finished */
  run(budget) {
    const mpt = this.movesPerTemp, rng = this.rng;
    while (budget > 0 && !this.done) {
      const n = Math.min(budget, mpt - this.levelMoves, this.budget - this.iterations);
      const T = this.T;
      for (let i = 0; i < n; i++) {
        const a = Math.floor(rng() * this.N);
        let t = Math.floor(rng() * (this.slots - 1));
        if (t >= this.slotOf[a]) t += 1;
        const d = this.delta(a, t);
        if (d > 0) {
          this.upProp++;
          if (T <= 0 || rng() >= Math.exp(-d / T)) continue;
          this.upAcc++;
        }
        this.commit();
      }
      if (this.total < this.best) this.best = this.total;
      budget -= n; this.levelMoves += n; this.iterations += n;
      if (this.levelMoves >= mpt || this.iterations >= this.budget) this._endLevel();
    }
    return this.done;
  }

  _endLevel() {
    const rate = this.upProp ? this.upAcc / this.upProp : 0;
    this.history.push({ T: this.T, cost: this.total, uphill: rate, it: this.iterations });
    this.lastRate = rate;
    this.levelMoves = 0; this.upProp = 0; this.upAcc = 0;
    if (this.greedy) {
      if (this.iterations >= this.budget) this.finish();
    } else {
      const next = this.T * this.alpha;
      if (next < this.Tmin * (1 - 1e-9)) this.finish(); else this.T = next;
    }
  }

  finish() { this.done = true; this.running = false; }

  positions() {
    for (let i = 0; i < this.N; i++) { this.xs[i] = this.cx[i]; this.ys[i] = this.cy[i]; }
    return [this.xs, this.ys];
  }
}
