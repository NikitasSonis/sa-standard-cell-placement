"""Shared figure style: sizes matched to the paper template, colour-blind safe palette."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe & Ito (2008) colour-blind safe palette.
OKABE_ITO = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#000000",
)

# Column widths in inches and base font size in pt.
TEMPLATES = {
    "ieee": {"single": 3.5, "double": 7.16, "font": 8},
    # LNCS is single column (12.2 cm = 4.8"); "single" figures are ~70 % of the text width.
    "lncs": {"single": 3.4, "double": 4.8, "font": 9},
    "a4": {"single": 3.3, "double": 6.3, "font": 9},
    # 16:9 presentation slides (10" x 5.6"), sans-serif to match the slide font.
    "slides": {"single": 4.4, "double": 9.0, "font": 12, "family": "sans-serif",
               "sans": ["Candara", "Calibri", "DejaVu Sans"]},
}

_current = {"template": "ieee"}


def _drop_light_variants(families) -> None:
    """Some Windows fonts (e.g. Candara Light, Candaral.ttf) are registered by matplotlib under the regular
    family name with weight 400, so they can be picked instead of the regular face."""
    from matplotlib import font_manager

    fm = font_manager.fontManager
    keep = [f for f in fm.ttflist
            if not (f.name.split(" Light")[0] in families and Path(f.fname).stem.lower().endswith(("l", "li")))]
    if len(keep) != len(fm.ttflist):
        fm.ttflist = keep
        fm._findfont_cached.cache_clear()


def apply_style(template: str = "ieee") -> None:
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template!r}; choose from {sorted(TEMPLATES)}")
    _current["template"] = template
    if "sans" in TEMPLATES[template]:
        _drop_light_variants(TEMPLATES[template]["sans"])
    size = TEMPLATES[template]["font"]
    mpl.rcParams.update(
        {
            "font.family": TEMPLATES[template].get("family", "serif"),
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "font.sans-serif": TEMPLATES[template].get("sans", ["DejaVu Sans"]),
            "mathtext.fontset": "stixsans" if TEMPLATES[template].get("family") == "sans-serif" else "stix",
            "font.size": size,
            "axes.titlesize": size,
            "axes.labelsize": size,
            "xtick.labelsize": size - 1,
            "ytick.labelsize": size - 1,
            "legend.fontsize": size - 1,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.2,
            "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
            "figure.constrained_layout.use": True,
            "savefig.dpi": 300,
            # TrueType embedding; Type 3 fonts are rejected by IEEE PDF eXpress.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def fig_size(width: str = "single", aspect: float = 0.62) -> tuple[float, float]:
    w = TEMPLATES[_current["template"]][width]
    return w, w * aspect


def variant_colors(variant_ids) -> dict[str, str]:
    return {v: OKABE_ITO[i % len(OKABE_ITO)] for i, v in enumerate(variant_ids)}


def plain_log_axis(axis) -> None:
    """Log-axis ticks at 1/2/5 x 10^k labelled as plain numbers, no (overlapping) minor labels."""
    from matplotlib import ticker

    axis.set_major_locator(ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.12g}"))
    axis.set_minor_locator(ticker.LogLocator(subs="auto"))
    axis.set_minor_formatter(ticker.NullFormatter())


def save_figure(fig: plt.Figure, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths
