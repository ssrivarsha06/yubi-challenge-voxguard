"""Dependency-free inline-SVG charts for the static report.

Design rules (validated palette, see report/template.py tokens): thin marks, 2px lines, >= 8px
markers with a 2px surface ring, hairline solid gridlines, text in ink tokens (never the series
color), a native <title> tooltip on every mark, and a table twin for every chart.
All text is escaped - labels can come from policy files.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape


@dataclass(frozen=True)
class Interval:
    """A point estimate with an optional confidence interval (all in [0, 1])."""

    value: float | None
    lo: float | None = None
    hi: float | None = None
    n: int | None = None


def _fmt(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def forest_svg(
    title: str,
    rows: Sequence[tuple[str, str]],
    series: Sequence[tuple[str, str, dict[str, Interval]]],
    *,
    width: int = 520,
) -> str:
    """Dot + CI whisker per row and series. ``rows`` = (key, label); ``series`` = (name, css var, data)."""
    label_w, pad_r, top, row_h, bottom = 168, 18, 14, 30, 34
    x0, x1 = label_w, width - pad_r
    height = top + row_h * len(rows) + bottom

    def sx(v: float) -> float:
        return x0 + (x1 - x0) * max(0.0, min(1.0, v))

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">'
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = sx(tick)
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{height - bottom + 4}"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="{height - bottom + 20}" text-anchor="middle">{tick:g}</text>')
    offsets = [(-(len(series) - 1) / 2 + i) * 8 for i in range(len(series))]
    for r, (key, label) in enumerate(rows):
        cy = top + row_h * r + row_h / 2
        parts.append(f'<text class="row-label" x="{label_w - 10}" y="{cy + 4:.1f}" text-anchor="end">{escape(label)}</text>')
        for (name, var, data), off in zip(series, offsets, strict=True):
            iv = data.get(key)
            y = cy + off
            if iv is None or iv.value is None:
                continue
            tip = f"{label} - {name}: {_fmt(iv.value, 3)}"
            if iv.lo is not None and iv.hi is not None:
                tip += f" (95% CI {_fmt(iv.lo, 3)}-{_fmt(iv.hi, 3)})"
                parts.append(
                    f'<line class="ci" style="stroke:var({var})" x1="{sx(iv.lo):.1f}" y1="{y:.1f}" '
                    f'x2="{sx(iv.hi):.1f}" y2="{y:.1f}"/>'
                )
            if iv.n is not None:
                tip += f", n={iv.n}"
            parts.append(
                f'<g class="mark"><title>{escape(tip)}</title>'
                f'<circle class="hit" cx="{sx(iv.value):.1f}" cy="{y:.1f}" r="12"/>'
                f'<circle class="dot" style="fill:var({var})" cx="{sx(iv.value):.1f}" cy="{y:.1f}" r="4.5"/></g>'
            )
    parts.append("</svg>")
    return "".join(parts)


def reliability_svg(
    title: str,
    series: Sequence[tuple[str, str, Sequence[dict]]],
    *,
    size: int = 300,
) -> str:
    """Reliability diagram: x = mean predicted probability, y = observed positive rate, per bin."""
    left, bottom, top, right = 44, 40, 12, 12
    w = h = size
    pw, ph = w - left - right, h - top - bottom

    def sx(v: float) -> float:
        return left + pw * v

    def sy(v: float) -> float:
        return top + ph * (1 - v)

    parts = [f'<svg class="chart square" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">']
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line class="grid" x1="{sx(tick):.1f}" y1="{sy(0):.1f}" x2="{sx(tick):.1f}" y2="{sy(1):.1f}"/>')
        parts.append(f'<line class="grid" x1="{sx(0):.1f}" y1="{sy(tick):.1f}" x2="{sx(1):.1f}" y2="{sy(tick):.1f}"/>')
        parts.append(f'<text class="tick" x="{sx(tick):.1f}" y="{h - bottom + 16}" text-anchor="middle">{tick:g}</text>')
        parts.append(f'<text class="tick" x="{left - 6}" y="{sy(tick) + 4:.1f}" text-anchor="end">{tick:g}</text>')
    parts.append(f'<line class="ref" x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(1):.1f}" y2="{sy(1):.1f}"/>')
    parts.append(f'<text class="axis" x="{left + pw / 2:.1f}" y="{h - 6}" text-anchor="middle">mean predicted probability</text>')
    parts.append(
        f'<text class="axis" transform="translate(12 {top + ph / 2:.1f}) rotate(-90)" text-anchor="middle">observed rate</text>'
    )
    for name, var, bins in series:
        pts = [(b["mean_pred"], b["frac_pos"], b) for b in bins if b.get("count")]
        if not pts:
            continue
        path = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y, _b) in enumerate(pts))
        parts.append(f'<path class="line" style="stroke:var({var})" d="{path}"/>')
        for x, y, b in pts:
            tip = (f"{name}: bin {b['lo']:.1f}-{b['hi']:.1f}, predicted {x:.3f}, observed {y:.3f}, "
                   f"n={b['count']}")
            parts.append(
                f'<g class="mark"><title>{escape(tip)}</title>'
                f'<circle class="hit" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="12"/>'
                f'<circle class="dot" style="fill:var({var})" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4"/></g>'
            )
    parts.append("</svg>")
    return "".join(parts)


def hbar_svg(title: str, items: Sequence[tuple[str, float | None, str]], *, var: str = "--series-1",
             width: int = 520, max_value: float = 1.0) -> str:
    """Single-series horizontal bars with the value at the tip. ``items`` = (label, value, tooltip)."""
    label_w, pad_r, top, row_h, bar_h = 168, 56, 8, 26, 14
    height = top * 2 + row_h * len(items)
    x0, x1 = label_w, width - pad_r
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">']
    parts.append(f'<line class="axisline" x1="{x0}" y1="{top - 2}" x2="{x0}" y2="{height - top + 2}"/>')
    for i, (label, value, tip) in enumerate(items):
        cy = top + row_h * i + row_h / 2
        parts.append(f'<text class="row-label" x="{label_w - 10}" y="{cy + 4:.1f}" text-anchor="end">{escape(label)}</text>')
        if value is None:
            parts.append(f'<text class="tick" x="{x0 + 6}" y="{cy + 4:.1f}">n/a</text>')
            continue
        length = (x1 - x0) * max(0.0, min(1.0, value / max_value))
        r = min(4.0, length)
        y = cy - bar_h / 2
        d = (f"M{x0},{y:.1f} H{x0 + length - r:.1f} Q{x0 + length:.1f},{y:.1f} {x0 + length:.1f},{y + r:.1f} "
             f"V{y + bar_h - r:.1f} Q{x0 + length:.1f},{y + bar_h:.1f} {x0 + length - r:.1f},{y + bar_h:.1f} "
             f"H{x0} Z")
        parts.append(f'<g class="mark"><title>{escape(tip)}</title>'
                     f'<rect class="hit" x="{x0}" y="{cy - row_h / 2:.1f}" width="{x1 - x0}" height="{row_h}"/>'
                     f'<path class="bar" style="fill:var({var})" d="{d}"/></g>')
        parts.append(f'<text class="value" x="{x0 + length + 6:.1f}" y="{cy + 4:.1f}">{value:.2f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def legend_html(series: Sequence[tuple[str, str]], kind: str = "dot") -> str:
    items = "".join(
        f'<span class="key"><span class="swatch {kind}" style="background:var({var})"></span>{escape(name)}</span>'
        for name, var in series
    )
    return f'<div class="legend">{items}</div>'
