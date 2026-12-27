/* Showcase website: intro, anneal, schedule race, hidden picture, playground. */
"use strict";

const D = window.SHOWCASE_DATA;
const $ = (s) => document.querySelector(s);
const RACE_COLORS = {
  linear: "#4aa8ff", "exp_0.99": "#f0a500", "exp_0.90": "#19c39a", "exp_0.70": "#ff6a2b", greedy: "#e58fc4",
};
const RUN_PALETTE = ["#f0a500", "#19c39a", "#4aa8ff", "#ff6a2b", "#e58fc4", "#facc15", "#a78bfa"];
const SLOW = "#f0a500", FAST = "#19c39a", CYAN = "#22d3ee";

const run = (key) => D.runs[key];
const circuitOf = (key) => D.circuits[D.runs[key].circuit];
const track = (() => {
  const cache = {};
  return (key) => cache[key] || (cache[key] = new RunTrack(run(key), circuitOf(key)));
})();

function shortLabel(r) {
  return r.label.replace("Exp. ", "").replace(" (χ₀=0.9)", "");
}

function changeText(cost, start) {
  const d = 100 * (1 - cost / start);
  return `start ${fmtInt(start)} → ${d >= 0 ? "−" : "+"}${Math.abs(d).toFixed(1)} %`;
}

function phaseOf(rate, quench) {
  if (quench) return ["GREEDY · T = 0 · only downhill moves", "greedy"];
  if (rate > 0.2) return ["EXPLORATION · almost random", ""];
  if (rate > 0.05) return ["TRANSITION · structure forms", "transition"];
  return ["REFINEMENT · greedy fine-tuning", "refine"];
}

/* ====================================================================== INTRO */
const Intro = {
  init() {
    this.key = "exp3_scaling_a099/n500";
    this.t = track(this.key);
    this.chip = new ChipView($("#intro-chip"), circuitOf(this.key), { pins: true });
    this.clock = 0;
    $("#intro-title").textContent = D.meta.title;
  },
  frame(dt) {
    // forward 18 s, hold 3 s, re-heat 4 s, hold 1 s
    this.clock = (this.clock + dt) % 26;
    const c = this.clock;
    let p;
    if (c < 18) p = c / 18;
    else if (c < 21) p = 1;
    else if (c < 25) p = 1 - (c - 21) / 4;
    else p = 0;
    const f = p * (this.t.F - 1);
    this.chip.render(...this.t.positions(f));
    $("#intro-hpwl").textContent = fmtInt(this.t.cost(f));
    $("#intro-T").textContent = fmtT(this.t.T(f));
  },
};

/* ===================================================================== ANNEAL */
const Anneal = {
  init() {
    const sel = $("#an-select");
    const groups = D.groups.anneal.concat([{
      group: "Exp. 4 - structured circuits (α = 0.99)", runs: D.groups.hidden.map((h) => h.slow),
    }]);
    for (const g of groups) {
      const og = document.createElement("optgroup");
      og.label = g.group;
      for (const k of g.runs) {
        const r = run(k);
        const o = document.createElement("option");
        o.value = k;
        o.textContent = `${shortLabel(r)}  ·  ${r.cells} cells, ${r.nets} nets`;
        og.appendChild(o);
      }
      sel.appendChild(og);
    }
    sel.value = "exp1_cooling/exp_0.99";
    sel.onchange = () => { this.load(sel.value); sel.blur(); };
    this.chart = new LineChart($("#an-chart"), {
      x: { log: true, reverse: true, label: "temperature T (log) →  cooling" },
      y: { label: "HPWL" },
      y2: { min: 0, max: 1, color: CYAN, fmt: (v) => Math.round(v * 100) + "%" },
    });
    this.chartQ = new LineChart($("#an-chart"), { x: { label: "moves" }, y: { label: "HPWL" } });
    this.mode = "stress";
    document.querySelectorAll("#an-colormode button").forEach((b) => (b.onclick = () => this.setMode(b.dataset.mode)));
    this.tp = new Transport($("#an-transport"), {
      duration: 16,
      label: (p) => this.t ? `${fmtMoves(this.t.iteration(p * (this.t.F - 1)))} moves` : "",
      onChange: () => (this.dirty = true),
      onRestart: () => (this.prevT = Infinity),
    });
    this.load(sel.value);
  },

  load(key) {
    this.key = key;
    this.r = run(key);
    this.t = track(key);
    const c = circuitOf(key);
    if (!this.chip) this.chip = new ChipView($("#an-chip"), c);
    else this.chip.setCircuit(c);
    $("#an-planted-btn").disabled = !c.planted;
    if (!c.planted && this.mode === "planted") this.setMode("stress");
    else this.chip.setMode(this.mode);
    const grp = D.groups.anneal.find((g) => g.runs.includes(key));
    $("#an-eyebrow").textContent = (grp ? grp.group : "Exp. 4 - structured circuit") + " · median of 20 runs";
    $("#an-title").textContent = `${shortLabel(this.r)} · ${this.r.cells} cells · ${this.r.nets} nets · grid ${c.rows}×${c.cols}`;
    const s = this.r.stats;
    const ref = this.r.reference_hpwl ? ` · hidden reference ${fmtInt(this.r.reference_hpwl)} (median ratio ${s.ratio_median})` : "";
    $("#an-paper").innerHTML =
      `Recorded experiment, ${s.runs} runs of this configuration: final HPWL <b>${s.final_mean.toFixed(1)} ± ${s.final_std}</b> ` +
      `(best ${s.final_best}) · reduction <b>${s.improvement_pct} %</b> · ${fmtMoves(s.moves)} moves · ` +
      `runtime ${s.time_mean} s${s.Tstar ? ` · T* = <b>${s.Tstar}</b>` : ""}${ref}`;
    $("#an-moves-sub").textContent = `of ${fmtMoves(this.r.total_iterations)}`;
    $("#an-chart-title").textContent = this.t.quench
      ? "HPWL vs. moves (greedy: temperature is always 0)"
      : "HPWL (orange) and uphill acceptance (cyan, dashed) vs. temperature";
    const Tlo = Math.log(this.r.T_min), Thi = Math.log(Math.max(this.r.T0, 1e-9));
    this.thermoPos = (T) => clamp((Math.log(Math.max(T, this.r.T_min)) - Tlo) / (Thi - Tlo), 0, 1);
    if (s.Tstar) {
      $("#an-thermo-star").style.display = "";
      $("#an-thermo-star").style.left = (100 * this.thermoPos(s.Tstar)) + "%";
    } else $("#an-thermo-star").style.display = "none";
    this.prevT = Infinity;
    this.tp.pause();
    this.tp.seek(0);
    this.dirty = true;
  },

  setMode(mode) {
    this.mode = mode;
    document.querySelectorAll("#an-colormode button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
    this.chip.setMode(mode);
    $("#tab-anneal .legend").style.visibility = mode === "planted" ? "hidden" : "visible";
  },

  toast(t1, t2) {
    const el = $("#an-toast");
    el.innerHTML = `<div class="t1">${t1}</div><div class="t2">${t2}</div>`;
    el.classList.add("on");
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => el.classList.remove("on"), 2600);
  },

  frame(dt) {
    this.tp.tick(dt);
    if (!this.dirty) return;
    this.dirty = false;
    const t = this.t, r = this.r, f = this.tp.p * (t.F - 1);
    this.chip.render(...t.positions(f));
    const cost = t.cost(f), T = t.T(f), it = t.iteration(f);
    const hi = t.historyIndex(it);
    const h = t.hist;
    // before the first recorded step, show the rate of the first step instead of a placeholder 100 %
    const rate = h.uphill.length ? h.uphill[Math.max(0, hi)] : 1;
    $("#an-hpwl").textContent = fmtInt(cost);
    $("#an-hpwl-sub").textContent = changeText(cost, r.initial_hpwl);
    $("#an-T").textContent = fmtT(T);
    $("#an-acc").textContent = t.quench ? "0 %" : (100 * rate).toFixed(rate < 0.1 ? 1 : 0) + " %";
    $("#an-moves").textContent = fmtMoves(it);
    $("#an-thermo").style.width = (t.quench ? 0 : 100 * this.thermoPos(T)) + "%";
    const [txt, cls] = phaseOf(rate, t.quench);
    const ph = $("#an-phase");
    ph.textContent = txt;
    ph.className = "phase " + cls;

    const Ts = r.stats.Tstar;
    if (Ts && this.tp.playing && this.prevT > Ts && T <= Ts) {
      this.chip.flash();
      this.toast(`T* ≈ ${Ts} reached`, "uphill acceptance drops below 10 % - exploration ends, the structure freezes in");
    }
    this.prevT = T;

    const n = hi + 1;
    if (t.quench) {
      this.chartQ.draw({
        series: [
          { x: h.it, y: h.cost, color: "#fb923c", width: 1, alpha: 0.15 },
          { x: h.it, y: h.cost, n, color: "#fb923c", width: 2.4, glow: true, dot: true, tail: { x: it, y: cost } },
        ],
        cursor: it,
      });
    } else {
      this.chart.draw({
        series: [
          { x: h.T, y: h.cost, color: "#fb923c", width: 1, alpha: 0.15 },
          { x: h.T, y: h.uphill, axis: "y2", color: CYAN, width: 1, alpha: 0.12, dash: [4, 3] },
          { x: h.T, y: h.uphill, axis: "y2", n, color: CYAN, width: 1.6, dash: [5, 3] },
          { x: h.T, y: h.cost, n, color: "#fb923c", width: 2.4, glow: true, dot: true, tail: { x: T, y: cost } },
        ],
        markers: Ts ? [{ x: Ts, label: `T* = ${Ts}`, color: "#ffffff" }] : [],
        cursor: T,
      });
    }
  },
  toggle() { this.tp.toggle(); },
  restart() { this.tp.restart(true); },
  nudge(d) { this.tp.nudge(d); },
  colorToggle() { if (!$("#an-planted-btn").disabled) this.setMode(this.mode === "stress" ? "planted" : "stress"); },
};

/* ======================================================================= RACE */
const Race = {
  init() {
    this.keys = D.groups.race;
    this.budget = Math.max(...this.keys.map((k) => run(k).total_iterations));
    this.axis = "lin";
    const grid = $("#race-grid"), board = $("#race-board");
    board.innerHTML = `<div class="lb-title">Live leaderboard - current HPWL</div><div class="lb-note" id="race-note"></div>`;
    this.racers = this.keys.map((k) => {
      const r = run(k), color = RACE_COLORS[r.variant] || "#fff";
      const el = document.createElement("div");
      el.className = "racer";
      el.style.setProperty("--c", color);
      el.innerHTML = `
        <div class="racer-head"><b>${shortLabel(r)}</b><span class="rT">T = -</span></div>
        <div class="chip-host"></div>
        <div class="racer-foot"><span class="hp">-</span><span class="tt">-</span></div>
        <div class="badge"></div>`;
      grid.appendChild(el);
      const row = document.createElement("div");
      row.className = "lb-row";
      row.style.setProperty("--c", color);
      row.innerHTML = `<span class="rank"></span><span class="nm">${shortLabel(r)}</span><span class="bar"></span><span class="val"></span>`;
      board.appendChild(row);
      return {
        key: k, r, color, el, row, t: track(k),
        chip: new ChipView(el.querySelector(".chip-host"), circuitOf(k), { pins: false }),
        T: el.querySelector(".rT"), hp: el.querySelector(".hp"), tt: el.querySelector(".tt"), badge: el.querySelector(".badge"),
      };
    });
    const means = this.racers.map((x) => `${shortLabel(x.r)} ${x.r.stats.final_mean.toFixed(0)}`).join(" · ");
    $("#race-note").textContent = `Median runs shown. Experiment means (20 runs): ${means}`;
    this.chartLin = new LineChart($("#race-chart"), { x: { min: 0, max: this.budget, label: "moves" }, y: { label: "HPWL" } });
    this.chartLog = new LineChart($("#race-chart"), { x: { log: true, min: 1000, max: this.budget, label: "moves (log)" }, y: { label: "HPWL" } });
    document.querySelectorAll("#race-axis button").forEach((b) => (b.onclick = () => {
      this.axis = b.dataset.axis;
      document.querySelectorAll("#race-axis button").forEach((x) => x.classList.toggle("on", x === b));
      this.dirty = true;
    }));
    this.tp = new Transport($("#race-transport"), {
      duration: 24,
      label: (p) => `${fmtMoves(this.moves(p))} / ${fmtMoves(this.budget)} moves`,
      onChange: () => (this.dirty = true),
    });
    this.tp.seek(0);
  },

  moves(p) {
    if (this.axis === "lin") return p * this.budget;
    return p <= 0 ? 0 : Math.pow(10, 3 + p * (Math.log10(this.budget) - 3));
  },

  frame(dt) {
    this.tp.tick(dt);
    if (!this.dirty) return;
    this.dirty = false;
    const M = this.moves(this.tp.p);
    const series = [];
    const states = this.racers.map((x) => {
      const f = x.t.frameAtIteration(M);
      const cost = x.t.cost(f), T = x.t.T(f), it = Math.min(M, x.r.total_iterations);
      x.chip.render(...x.t.positions(f));
      x.T.textContent = `T = ${fmtT(T)}`;
      x.hp.textContent = fmtInt(cost);
      x.tt.textContent = `${fmtMoves(it)} moves`;
      const done = M >= x.r.total_iterations;
      x.badge.textContent = x.r.total_iterations < this.budget
        ? `✓ done after ${(100 * x.r.total_iterations / this.budget).toFixed(1)} % of the budget`
        : "✓ budget used";
      x.badge.classList.toggle("on", done);
      const h = x.t.hist, n = x.t.historyIndex(it) + 1;
      series.push({ x: h.it, y: h.cost, n: it > 0 ? n : 0, color: x.color, width: 2.2, glow: true, dot: true, tail: { x: Math.max(it, 1000), y: cost } });
      return { x, cost };
    });
    const sorted = states.slice().sort((a, b) => a.cost - b.cost);
    const boardH = $("#race-board").clientHeight, noteH = $("#race-note").offsetHeight;
    const gap = clamp((boardH - 32 - noteH - 10) / sorted.length, 24, 46);
    sorted.forEach((s, rank) => {
      s.x.row.style.top = `${32 + rank * gap}px`;
      s.x.row.querySelector(".rank").textContent = rank + 1;
      s.x.row.querySelector(".val").textContent = fmtInt(s.cost);
      s.x.row.querySelector(".bar").style.width = `${clamp(s.cost / 1650, 0.02, 1) * 100}%`;
      s.x.el.classList.toggle("leader", rank === 0 && M > 0);
    });
    const ch = this.axis === "lin" ? this.chartLin : this.chartLog;
    ch.draw({ series, cursor: this.axis === "lin" ? M : Math.max(M, 1000) });
  },
  toggle() { this.tp.toggle(); },
  restart() { this.tp.restart(true); },
  nudge(d) { this.tp.nudge(d); },
};

/* ===================================================================== HIDDEN */
const Hidden = {
  init() {
    const seg = $("#hid-n");
    D.groups.hidden.forEach((h) => {
      const b = document.createElement("button");
      b.textContent = `N = ${h.cells}`;
      b.dataset.n = h.cells;
      b.onclick = () => this.load(h.cells);
      seg.appendChild(b);
    });
    this.tp = new Transport($("#hid-transport"), {
      duration: 18,
      label: (p) => `T = ${fmtT(this.Tat(p))}`,
      onChange: () => (this.dirty = true),
    });
    this.mode = "planted";
    this.load(500);
  },

  load(n) {
    this.n = n;
    const h = D.groups.hidden.find((x) => x.cells === n);
    this.slow = { key: h.slow, r: run(h.slow), t: track(h.slow) };
    this.fast = { key: h.fast, r: run(h.fast), t: track(h.fast) };
    const c = circuitOf(h.slow);
    document.querySelectorAll("#hid-n button").forEach((b) => b.classList.toggle("on", +b.dataset.n === n));
    if (!this.slowChip) {
      this.slowChip = new ChipView($("#hid-slow-chip"), c, { mode: this.mode });
      this.fastChip = new ChipView($("#hid-fast-chip"), c, { mode: this.mode });
      this.refChip = new ChipView($("#hid-ref-chip"), c, { mode: "planted", pins: false, bloom: true });
    } else {
      this.slowChip.setCircuit(c); this.fastChip.setCircuit(c); this.refChip.setCircuit(c);
      this.slowChip.setMode(this.mode); this.fastChip.setMode(this.mode); this.refChip.setMode("planted");
    }
    this.refChip.render(...slotsToXY(c.planted, c.cols));
    const ref = this.slow.r.reference_hpwl;
    $("#hid-ref-cap").innerHTML = `Circuit generated around this layout: nets connect cells that are neighbours here. ` +
      `Its HPWL is <b>${fmtInt(ref)}</b> - a good placement, not necessarily the optimum. ` +
      `Rotated or mirrored copies of the picture are equally good: only neighbourhoods count.`;
    const ss = this.slow.r.stats, fs = this.fast.r.stats;
    $("#hid-paper").innerHTML =
      `Recorded experiment, 20 runs each at N = ${n}: α = 0.99 median ratio <b>${ss.ratio_median}</b>, beats the reference in <b>${ss.beats_reference}/20</b> runs; ` +
      `α = 0.90 ratio <b>${fs.ratio_median}</b>, <b>${fs.beats_reference}/20</b> runs. ` +
      `Slow cooling needs ${(ss.moves / fs.moves).toFixed(1)}× the moves.`;
    this.T0 = Math.max(this.slow.r.T0, this.fast.r.T0);
    this.Tmin = this.slow.r.T_min;
    this.tp.pause();
    this.tp.seek(0);
    this.dirty = true;
  },

  Tat(p) { return this.T0 ? this.T0 * Math.pow(this.Tmin / this.T0, p) : 0; },

  frame(dt) {
    this.tp.tick(dt);
    if (!this.dirty) return;
    this.dirty = false;
    const T = this.Tat(this.tp.p);
    $("#hid-T").textContent = fmtT(T);
    const ref = this.slow.r.reference_hpwl;
    for (const [side, chip, id] of [[this.slow, this.slowChip, "slow"], [this.fast, this.fastChip, "fast"]]) {
      const f = side.t.frameAtT(T);
      chip.render(...side.t.positions(f));
      const cost = side.t.cost(f), ratio = cost / ref, it = side.t.iteration(f);
      $(`#hid-${id}-ratio`).textContent = `HPWL ${fmtInt(cost)} · ${ratio.toFixed(2)}× ref`;
      $(`#hid-${id}-foot`).innerHTML = `<span>${fmtMoves(it)} moves</span><span>T* = ${side.r.stats.Tstar}</span>`;
      $(`#hid-meter-${id}`).style.width = `${clamp((ratio - 0.6) / 1.0, 0.01, 1) * 100}%`;
    }
  },
  toggle() { this.tp.toggle(); },
  restart() { this.tp.restart(true); },
  nudge(d) { this.tp.nudge(d); },
  colorToggle() {
    this.mode = this.mode === "planted" ? "stress" : "planted";
    this.slowChip.setMode(this.mode); this.fastChip.setMode(this.mode);
  },
};

/* ================================================================= PLAYGROUND */
const Play = {
  init() {
    const opts = [
      ["exp1_cooling/exp_0.99", "Exp. 1 circuit · 100 cells · 150 nets"],
      ["exp3_density_a099/sparse_50", "Sparse · 100 cells · 50 nets"],
      ["exp3_density_a099/dense_500", "Dense · 100 cells · 500 nets"],
      ["exp4_reference_gap_a099/n100", "Structured · 100 cells (hidden layout)"],
      ["exp4_reference_gap_a099/n250", "Structured · 250 cells (hidden layout)"],
      ["exp3_scaling_a099/n250", "Random · 250 cells · 375 nets"],
      ["exp3_scaling_a099/n500", "Random · 500 cells · 750 nets"],
    ].filter(([k]) => D.runs[k]);
    const sel = $("#pl-circuit");
    for (const [k, label] of opts) {
      const o = document.createElement("option");
      o.value = k; o.textContent = label;
      sel.appendChild(o);
    }
    sel.onchange = () => { this.load(sel.value); sel.blur(); };
    this.alphaOf = (v) => 1 - Math.pow(10, lerp(Math.log10(0.5), Math.log10(0.005), v / 1000));
    this.T0of = (v) => Math.pow(10, (4 * v) / 1000);
    this.speedOf = (v) => Math.pow(10, (3 * v) / 1000);
    const upd = () => {
      $("#pl-alpha-v").textContent = this.alphaOf(+$("#pl-alpha").value).toFixed(3);
      $("#pl-T0-v").textContent = fmtT(this.T0of(+$("#pl-T0").value));
      const s = this.speedOf(+$("#pl-speed").value);
      $("#pl-speed-v").textContent = `${s < 10 ? s.toFixed(1) : Math.round(s)} T-steps/s`;
    };
    ["#pl-alpha", "#pl-T0", "#pl-speed"].forEach((id) => ($(id).oninput = upd));
    upd();
    $("#pl-auto").onclick = () => {
      const T0 = this.sa.autoT0();
      $("#pl-T0").value = Math.round((1000 * Math.log10(clamp(T0, 1, 10000))) / 4);
      upd();
    };
    $("#pl-run").onclick = () => this.toggle();
    $("#pl-reset").onclick = () => this.newStart();
    document.querySelectorAll("#pl-colormode button").forEach((b) => (b.onclick = () => this.setMode(b.dataset.mode)));
    this.chart = new LineChart($("#pl-chart"), {
      x: { log: true, reverse: true, min: 0.01, max: 10000, label: "temperature T (log) →  cooling" },
      y: { label: "HPWL" },
    });
    this.mode = "stress";
    this.seed = 7;
    this.load(sel.value);
  },

  load(key) {
    this.key = key;
    const c = circuitOf(key);
    this.c = c;
    this.sa = new LiveSA(c, this.seed);
    if (!this.chip) this.chip = new ChipView($("#pl-chip"), c);
    else this.chip.setCircuit(c);
    $("#pl-planted-btn").disabled = !c.planted;
    this.setMode(c.planted ? "planted" : "stress");
    this.past = [];
    this.colorIdx = 0;
    $("#pl-log").innerHTML = "";
    const r = run(key);
    this.paperLines = [];
    if (r.alpha === 0.99) this.paperLines.push({ y: r.stats.final_mean, color: "rgba(240,165,0,0.8)", label: `recorded α = 0.99: mean ${r.stats.final_mean.toFixed(0)}` });
    if (r.reference_hpwl) this.paperLines.push({ y: r.reference_hpwl, color: "rgba(255,255,255,0.6)", label: `hidden reference ${r.reference_hpwl}` });
    $("#pl-title").textContent = `${c.cells} cells · ${c.nets.length} nets · grid ${c.rows}×${c.cols}`;
    this.snap();
  },

  newStart() {
    this.seed += 1;
    this.sa.reset(this.seed);
    this.running = false;
    $("#pl-run").textContent = "▶ Run";
    this.snap();
  },

  snap() {
    const [x, y] = this.sa.positions();
    this.dx = Float32Array.from(x); this.dy = Float32Array.from(y);
    this.dirty = true;
  },

  setMode(mode) {
    this.mode = mode;
    document.querySelectorAll("#pl-colormode button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
    this.chip.setMode(mode);
    this.dirty = true;
  },

  toggle() {
    if (this.running) { this.running = false; $("#pl-run").textContent = "▶ Resume"; return; }
    if (!this.sa.running || this.sa.done) {
      if (this.sa.done || this.sa.history.length) this.sa.restoreStart();
      this.snap();
      const greedy = $("#pl-greedy").checked;
      this.sa.start({ alpha: this.alphaOf(+$("#pl-alpha").value), T0: this.T0of(+$("#pl-T0").value), greedy });
      this.color = RUN_PALETTE[this.colorIdx++ % RUN_PALETTE.length];
    }
    this.running = true;
    $("#pl-run").textContent = "❚❚ Pause";
  },

  finished() {
    this.running = false;
    $("#pl-run").textContent = "▶ Run again (same start)";
    const sa = this.sa;
    const desc = sa.greedy ? `greedy, T₀ budget ${fmtT(sa.T0)}` : `α = ${sa.alpha.toFixed(3)}, T₀ = ${fmtT(sa.T0)}`;
    this.past.push({ color: this.color, hist: sa.history.slice(), greedy: sa.greedy });
    if (this.past.length > 6) this.past.shift();
    const row = document.createElement("div");
    row.innerHTML = `<span class="dot" style="background:${this.color}"></span><span>${desc} → <b style="color:#e7ecf7">${fmtInt(sa.total)}</b> · ${fmtMoves(sa.iterations)} moves</span>`;
    $("#pl-log").prepend(row);
  },

  frame(dt) {
    const sa = this.sa;
    if (this.running && sa.running) {
      const moves = Math.min(400000, Math.ceil(this.speedOf(+$("#pl-speed").value) * dt * sa.movesPerTemp));
      if (sa.run(moves)) this.finished();
      this.dirty = true;
    }
    const [tx, ty] = sa.positions();
    let moving = false;
    const k = Math.min(1, dt * 10);
    for (let i = 0; i < tx.length; i++) {
      const ex = tx[i] - this.dx[i], ey = ty[i] - this.dy[i];
      if (Math.abs(ex) > 0.01 || Math.abs(ey) > 0.01) { moving = true; this.dx[i] += ex * k; this.dy[i] += ey * k; }
      else { this.dx[i] = tx[i]; this.dy[i] = ty[i]; }
    }
    if (!moving && !this.dirty) return;
    this.chip.render(this.dx, this.dy);
    if (!this.dirty) return;
    this.dirty = false;
    $("#pl-hpwl").textContent = fmtInt(sa.total);
    $("#pl-hpwl-sub").textContent = changeText(sa.total, sa.initial);
    $("#pl-T").textContent = sa.running || sa.done ? fmtT(sa.T) : "-";
    $("#pl-acc").textContent = sa.history.length ? `uphill accepted ${(100 * sa.lastRate).toFixed(1)} %` : "";
    $("#pl-moves").textContent = fmtMoves(sa.iterations);
    $("#pl-steps").textContent = `${sa.history.length} T-steps`;
    const series = this.past.filter((p) => !p.greedy).map((p) => ({
      x: p.hist.map((h) => h.T), y: p.hist.map((h) => h.cost), color: p.color, width: 1.4, alpha: 0.45,
    }));
    if (sa.history.length && !sa.done && !sa.greedy) {
      series.push({
        x: sa.history.map((h) => h.T), y: sa.history.map((h) => h.cost), color: this.color, width: 2.4, glow: true, dot: true,
      });
    }
    if (!series.length) series.push({ x: [10000, 0.01], y: [sa.initial, sa.initial * 0.4], color: "transparent", width: 0 });
    this.chart.draw({ series, hlines: this.paperLines, cursor: sa.running && !sa.greedy ? sa.T : null });
  },
  restart() { if (this.running) this.toggle(); this.sa.restoreStart(); this.sa.running = false; this.sa.history = []; this.sa.iterations = 0; this.snap(); $("#pl-run").textContent = "▶ Run"; },
  nudge() {},
  colorToggle() { if (this.c.planted) this.setMode(this.mode === "stress" ? "planted" : "stress"); },
};

/* ====================================================================== SHELL */
const TABS = { intro: Intro, anneal: Anneal, race: Race, hidden: Hidden, play: Play };
let active = null;

function showTab(spec) {
  const [name0, ...params] = (spec || "").split("&");
  const name = TABS[name0] ? name0 : "intro";
  active = name;
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  document.querySelectorAll(".tab-page").forEach((p) => p.classList.toggle("on", p.id === `tab-${name}`));
  history.replaceState(null, "", `#${name}`);
  TABS[name].dirty = true;
  // optional deep link for rehearsals, e.g. #race&p=0.4
  for (const kv of params) {
    const [k, v] = kv.split("=");
    if (k === "p" && TABS[name].tp) TABS[name].tp.seek(+v);
  }
}

function boot() {
  $("#author").textContent = D.meta.author;
  $("#course").textContent = D.meta.course;
  for (const t of Object.values(TABS)) t.init();
  document.querySelectorAll(".tab").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
  document.addEventListener("click", (e) => { if (e.target.closest("button")) e.target.closest("button").blur(); });
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT" || e.ctrlKey || e.altKey || e.metaKey) return;
    const tab = TABS[active];
    const map = { "0": "intro", "1": "anneal", "2": "race", "3": "hidden", "4": "play" };
    if (map[e.key]) { showTab(map[e.key]); return; }
    switch (e.key) {
      case " ": e.preventDefault(); if (tab.toggle) tab.toggle(); break;
      case "ArrowRight": e.preventDefault(); if (tab.nudge) tab.nudge(e.shiftKey ? 0.1 : 0.02); break;
      case "ArrowLeft": e.preventDefault(); if (tab.nudge) tab.nudge(e.shiftKey ? -0.1 : -0.02); break;
      case "r": case "R": if (tab.restart) tab.restart(); break;
      case "c": case "C": if (tab.colorToggle) tab.colorToggle(); break;
      case "f": case "F":
        if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen();
        break;
    }
  });
  window.addEventListener("resize", () => { if (active) TABS[active].dirty = true; });
  window.addEventListener("hashchange", () => { if (location.hash.slice(1) !== active) showTab(location.hash.slice(1)); });
  showTab(location.hash.slice(1));
  let last = performance.now();
  const loop = (now) => {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    try { TABS[active].frame(dt); } catch (err) { console.error(err); }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

if (!D) {
  document.body.innerHTML = '<p style="padding:40px">data.js missing - run <code>saplace showcase</code> first.</p>';
} else {
  boot();
}
