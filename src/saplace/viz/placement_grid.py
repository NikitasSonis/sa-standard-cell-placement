"""Before/after placement grid plots."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from ..netlist import Netlist
from .style import fig_size


def _net_segments(netlist: Netlist, xs: np.ndarray, ys: np.ndarray) -> list:
    """2-pin nets as straight lines, multi-pin nets as stars from the pin centroid."""
    segs = []
    for pins in netlist.nets:
        px, py = xs[list(pins)], ys[list(pins)]
        if len(pins) == 2:
            segs.append([(px[0], py[0]), (px[1], py[1])])
        else:
            mx, my = px.mean(), py.mean()
            segs.extend([(mx, my), (x, y)] for x, y in zip(px, py, strict=True))
    return segs


def draw_placement(
    ax: plt.Axes,
    netlist: Netlist,
    rows: int,
    cols: int,
    slots: Sequence[int],
    norm: Normalize,
    title: str,
):
    slots = np.asarray(slots)
    xs, ys = slots % cols, slots // cols
    degree = np.array([len(n) for n in netlist.cell_nets], dtype=float)
    img = np.full((rows, cols), np.nan)
    img[ys, xs] = degree
    cmap = plt.get_cmap("viridis").with_extremes(bad="#f0f0f0")
    im = ax.imshow(
        img, origin="lower", cmap=cmap, norm=norm, interpolation="nearest",
        extent=(-0.5, cols - 0.5, -0.5, rows - 0.5),
    )
    ax.add_collection(
        LineCollection(_net_segments(netlist, xs, ys), colors="black", linewidths=0.35, alpha=0.35)
    )
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title)
    return im


def plot_before_after(
    netlist: Netlist,
    rows: int,
    cols: int,
    initial_slots: Sequence[int],
    final_slots: Sequence[int],
    initial_hpwl: int,
    final_hpwl: int,
    suptitle: str | None = None,
) -> plt.Figure:
    degree = [len(n) for n in netlist.cell_nets]
    norm = Normalize(vmin=min(degree), vmax=max(max(degree), min(degree) + 1))
    fig, axes = plt.subplots(1, 2, figsize=fig_size("double", 0.5))
    draw_placement(axes[0], netlist, rows, cols, initial_slots, norm,
                   f"(a) Random, HPWL = {initial_hpwl}")
    im = draw_placement(axes[1], netlist, rows, cols, final_slots, norm,
                        f"(b) Annealed, HPWL = {final_hpwl}")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Cell degree (nets per cell)")
    if suptitle:
        fig.suptitle(suptitle)
    return fig
