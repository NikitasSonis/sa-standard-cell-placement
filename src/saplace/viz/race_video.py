"""Schedule-race video (MP4, GIF fallback) - backup of the website's race tab for the slides."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation, ticker  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RACE_VARIANTS = ("linear", "exp_0.99", "exp_0.90", "exp_0.70", "greedy")
COLORS = {"linear": "#4aa8ff", "exp_0.99": "#f0a500", "exp_0.90": "#19c39a", "exp_0.70": "#ff6a2b", "greedy": "#e58fc4"}
HEAT = LinearSegmentedColormap.from_list(
    "heat", [(0.0, "#22d3ee"), (0.3, "#4ade80"), (0.55, "#facc15"), (0.75, "#fb923c"), (1.0, "#f43f5e")]
)
BG, PANEL, TEXT, MUTED = "#05070d", "#0d1526", "#e7ecf7", "#8592ad"


class _Racer:
    """Placement snapshots of one recorded run, interpolated by number of moves (as on the website)."""

    def __init__(self, run: dict, circuit: dict) -> None:
        self.run = run
        cols = circuit["cols"]
        slots = np.array([f["slots"] for f in run["frames"]])
        self.xs, self.ys = slots % cols, slots // cols
        self.its = np.array([f["it"] for f in run["frames"]], dtype=float)
        self.costs = np.array([f["cost"] for f in run["frames"]], dtype=float)
        self.Ts = np.array([f["T"] for f in run["frames"]], dtype=float)
        self.hist_it = np.array(run["history"]["it"], dtype=float)
        self.hist_cost = np.array(run["history"]["cost"], dtype=float)

    def at(self, moves: float):
        f = float(np.interp(moves, self.its, np.arange(len(self.its))))
        i = min(int(f), len(self.its) - 2)
        u = f - i
        x = self.xs[i] + (self.xs[i + 1] - self.xs[i]) * u
        y = self.ys[i] + (self.ys[i + 1] - self.ys[i]) * u
        cost = self.costs[i] + (self.costs[i + 1] - self.costs[i]) * u
        a, b = self.Ts[i], self.Ts[i + 1]
        T = math.exp(math.log(a) + (math.log(b) - math.log(a)) * u) if a > 0 and b > 0 else a + (b - a) * u
        return x, y, cost, T


def _net_geometry(nets, x, y, length_ref):
    segs, heat = [], []
    cell_heat = np.zeros(len(x))
    cell_deg = np.zeros(len(x))
    for pins in nets:
        px, py = x[pins], y[pins]
        h = px.max() - px.min() + py.max() - py.min()
        min_h = math.ceil(2 * math.sqrt(len(pins)) - 2)
        t = min(1.0, max(0.0, (h - min_h) / (length_ref - min_h))) ** 1.3
        cell_heat[pins] += t
        cell_deg[pins] += 1
        if len(pins) == 2:
            segs.append([(px[0], py[0]), (px[1], py[1])])
            heat.append(t)
        else:
            cx, cy = px.mean(), py.mean()
            for qx, qy in zip(px, py, strict=True):
                segs.append([(cx, cy), (qx, qy)])
                heat.append(t)
    return segs, np.array(heat), cell_heat / np.maximum(cell_deg, 1)


def render_race_video(data: dict, out_path: str | Path, seconds: float = 24.0, fps: int = 30, dpi: int = 120) -> Path:
    keys = [k for k in data["groups"]["race"] if data["runs"][k]["variant"] in RACE_VARIANTS]
    runs = [data["runs"][k] for k in keys]
    circuit = data["circuits"][runs[0]["circuit"]]
    nets = [np.array(p) for p in circuit["nets"]]
    rows, cols = circuit["rows"], circuit["cols"]
    length_ref = max(2.0, 0.42 * (rows + cols))
    racers = [_Racer(r, circuit) for r in runs]
    budget = max(r["total_iterations"] for r in runs)

    plt.rcParams.update({"font.family": ["Segoe UI", "Segoe UI Symbol", "DejaVu Sans"], "text.color": TEXT,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    fig.text(0.02, 0.955, "Schedule race  ·  Exp. 1, same 100-cell circuit, median run of each schedule",
             fontsize=13, color="#22d3ee")
    fig.text(0.02, 0.915, "Linear and greedy get exactly the move budget of α = 0.99", fontsize=20, weight="bold")
    clock = fig.text(0.98, 0.93, "", fontsize=15, ha="right", family="monospace", color=MUTED)

    panels = []
    width = 0.96 / len(racers)
    for i, run in enumerate(runs):
        ax = fig.add_axes((0.02 + i * width + 0.006, 0.40, width - 0.012, 0.47), facecolor=PANEL)
        ax.set_xlim(-0.8, cols - 0.2)
        ax.set_ylim(rows - 0.2, -0.8)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(COLORS[run["variant"]])
            s.set_linewidth(1.5)
        label = run["label"].replace("Exp. ", "")
        ax.set_title(label, color=COLORS[run["variant"]], fontsize=17, weight="bold", loc="left")
        lc = LineCollection([], linewidths=0.9, alpha=0.5, zorder=1)
        ax.add_collection(lc)
        pitch_pt = (width - 0.012) * 16 / (cols + 0.6) * 72
        sc = ax.scatter([], [], marker="s", s=(0.7 * pitch_pt) ** 2, linewidths=0, zorder=2)
        hp = ax.text(0.02, -0.08, "", transform=ax.transAxes, fontsize=20, family="monospace", va="top")
        info = ax.text(0.98, -0.09, "", transform=ax.transAxes, fontsize=11, family="monospace", ha="right",
                       va="top", color=MUTED)
        done = ax.text(0.5, 0.96, "", transform=ax.transAxes, fontsize=11, ha="center", va="top", weight="bold",
                       color="#081018",
                       bbox={"boxstyle": "round,pad=0.35", "fc": COLORS[run["variant"]], "ec": "none"})
        done.set_visible(False)
        panels.append((ax, lc, sc, hp, info, done))

    chart = fig.add_axes((0.06, 0.07, 0.9, 0.22), facecolor=BG)
    chart.set_xlim(0, budget)
    lo = min(r.hist_cost.min() for r in racers)
    hi = max(r.hist_cost.max() for r in racers)
    chart.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    chart.set_xlabel("moves performed (equal budget 1.146 M)")
    chart.set_ylabel("HPWL")
    chart.grid(color="#1b2540", linewidth=0.6)
    for s in chart.spines.values():
        s.set_color("#1b2540")
    chart.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.2f} M" if v else "0"))
    lines = [chart.plot([], [], color=COLORS[r["variant"]], linewidth=2.2)[0] for r in runs]

    n_frames = int(seconds * fps)
    hold = int(2.5 * fps)

    def update(k: int):
        p = min(1.0, k / (n_frames - hold))
        moves = p * budget
        clock.set_text(f"{moves / 1e6:5.2f} M / {budget / 1e6:.2f} M moves")
        for racer, run, (_, lc, sc, hp, info, done), line in zip(racers, runs, panels, lines, strict=True):
            x, y, cost, T = racer.at(moves)
            segs, heat, cell_heat = _net_geometry(nets, x, y, length_ref)
            lc.set_segments(segs)
            lc.set_color(HEAT(heat))
            sc.set_offsets(np.column_stack([x, y]))
            sc.set_facecolors(HEAT(cell_heat))
            hp.set_text(f"{cost:,.0f}")
            used = min(moves, run["total_iterations"])
            info.set_text(f"T = {T:.3g}\n{used / 1e3:,.0f} k moves")
            finished = moves >= run["total_iterations"]
            done.set_visible(finished)
            if finished:
                share = 100 * run["total_iterations"] / budget
                done.set_text("✓ budget used" if share > 99.9 else f"✓ done after {share:.1f} % of the budget")
            n = int(np.searchsorted(racer.hist_it, used, side="right"))
            line.set_data(np.append(racer.hist_it[:n], used), np.append(racer.hist_cost[:n], cost))
        return []

    anim = animation.FuncAnimation(fig, update, frames=n_frames, blit=False)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio_ffmpeg

        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        writer = animation.FFMpegWriter(fps=fps, bitrate=6000, codec="libx264",
                                        extra_args=["-pix_fmt", "yuv420p"])
        out = out.with_suffix(".mp4")
    except ImportError:
        writer = animation.PillowWriter(fps=min(fps, 15))
        out = out.with_suffix(".gif")
    anim.save(out, writer=writer, dpi=dpi, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    return out
