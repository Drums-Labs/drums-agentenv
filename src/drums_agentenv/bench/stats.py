"""The statistics every bench table uses.

wilson(k, n)       Wilson 95% score interval for a pass rate k/n.
quantile(xs, p)    nearest-rank quantile: the ceil(p * n)-th smallest.
med_range(xs)      median [min-max] of per-run values.
No rounding here; the tables round when they print."""

from __future__ import annotations

import math
from typing import Iterable, Optional

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return (None, None)
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def quantile(xs: Iterable[Optional[float]], p: float) -> Optional[float]:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[max(0, math.ceil(p * len(xs)) - 1)]


def median(xs: Iterable[Optional[float]]) -> Optional[float]:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def med_range(xs: Iterable[Optional[float]]) -> tuple[Optional[float], Optional[float], Optional[float]]:
    xs = [x for x in xs if x is not None]
    if not xs:
        return (None, None, None)
    return (median(xs), min(xs), max(xs))


def fmt_mr(values: Iterable[Optional[float]], nd: int = 1, unit: str = "", thousands: bool = False) -> str:
    """One run: its value. Several: median [min-max]. None of them measured: a dash. ``unit`` follows the median."""
    values = list(values)
    m, lo, hi = med_range(values)
    if m is None:
        return "-"
    spec = f"{',' if thousands else ''}.{nd}f"
    if len([v for v in values if v is not None]) == 1:
        return f"{m:{spec}}{unit}"
    return f"{m:{spec}}{unit} [{lo:{spec}}–{hi:{spec}}]"


def fmt_rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    if lo is None:
        return f"{k}/{n}"
    return f"{k}/{n} ({100 * lo:.2f}–{100 * hi:.2f}%)"


def _pct(x: float) -> str:
    return "100" if x >= 1 else f"{100 * x:.2f}"


def fmt_of(k: int, n: int) -> str:
    """'k of n (lo–hi%)': k of n with its Wilson 95% interval."""
    lo, hi = wilson(k, n)
    if lo is None:
        return f"{k:,} of {n:,}"
    return f"{k:,} of {n:,} ({_pct(lo)}–{_pct(hi)}%)"
