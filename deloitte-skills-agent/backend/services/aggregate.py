"""Agent 3 — Aggregation & Prevalence (year-level share, combined YoY).

For each Scope (company, plus pooled "Combined") x Function x Skill:
  - year-level prevalence (share) = postings mentioning the skill in that
    function-YEAR / total postings in that function-year,
  - a single combined prevalence from those yearly shares, via PREVALENCE_METHOD:
        recency : recency-weighted average (recent years weighted more) [default]
        mean    : simple average of yearly shares
        latest  : the most recent year's share
        pooled  : total mentions / total postings

All prevalence values are reported as percentages (0-100).
"""
from __future__ import annotations

from collections import defaultdict

from config import get_settings

_s = get_settings()


def _ordered_years(year_labels) -> list[str]:
    ys = {str(y) for y in year_labels}
    numeric = sorted(y for y in ys if y.isdigit())
    rest = sorted(y for y in ys if not y.isdigit())
    return numeric + rest


def collect_years(records: list[dict]) -> list[str]:
    return _ordered_years((r.get("year") or "Unknown") for r in records)


def _combine(year_shares: list[float], method: str) -> float:
    """year_shares aligned to years in ascending (oldest -> newest) order."""
    n = len(year_shares)
    if n == 0:
        return 0.0
    if method == "latest":
        return year_shares[-1]
    if method == "mean":
        return sum(year_shares) / n
    # recency: linear weights 1..n (newest gets the largest weight)
    weights = list(range(1, n + 1))
    return sum(s * w for s, w in zip(year_shares, weights)) / sum(weights)


def _slope(shares_pct: list[float]) -> float:
    """OLS slope of prevalence (percentage points) over evenly-spaced years."""
    n = len(shares_pct)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(shares_pct) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    num = sum((x - mx) * (y - my) for x, y in zip(xs, shares_pct))
    return num / den


def stat_category(slope: float, n_years: int) -> str:
    """Pure-statistics trend category from the YoY slope."""
    if n_years < 2:
        return "Stable"          # not enough history to judge a trend
    band = _s.TREND_SLOPE_BAND
    if slope >= band:
        return "Emerging"
    if slope <= -band:
        return "Declining"
    return "Stable"


def build_scope_rows(records: list[dict]) -> tuple[list[dict], dict]:
    """For one scope, return (rows, func_year_totals).

    rows item: {function, skill, year_counts, year_prev, mentions, prevalence(pct),
                score(0-100), slope, stat_category}.
    """
    method = _s.PREVALENCE_METHOD
    func_year_totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    counts: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )

    for r in records:
        fn = r["function"]
        yr = str(r.get("year") or "Unknown")
        func_year_totals[fn][yr] += 1
        seen = set()
        for sk in r["skills"]:
            key = sk.strip()
            if key and key.lower() not in seen:
                seen.add(key.lower())
                counts[fn][key][yr] += 1

    rows: list[dict] = []
    for fn in sorted(counts):
        totals = func_year_totals[fn]
        years = _ordered_years([y for y, t in totals.items() if t > 0])
        skill_rows = []
        for skill in counts[fn]:
            yc = counts[fn][skill]
            shares = [yc.get(y, 0) / totals[y] for y in years]  # 0 where absent
            if method == "pooled":
                tot_c = sum(yc.get(y, 0) for y in years)
                tot_p = sum(totals[y] for y in years)
                combined = (tot_c / tot_p) if tot_p else 0.0
            else:
                combined = _combine(shares, method)
            slope = _slope([s * 100 for s in shares])
            mentions = sum(yc.get(y, 0) for y in years)
            # only evaluate a trend when demand is high enough to be meaningful
            if mentions > _s.TREND_MIN_MENTIONS:
                sc = stat_category(slope, len(years))
            else:
                sc = "Low volume"
            skill_rows.append({
                "function": fn,
                "skill": skill,
                "year_counts": {y: yc.get(y, 0) for y in years},
                "year_prev": {y: round(yc.get(y, 0) / totals[y] * 100, 1) for y in years},
                "mentions": mentions,
                "prevalence": round(combined * 100, 1),
                "slope": round(slope, 2),
                "stat_category": sc,
            })

        # 0-100 demand score: normalize recency-weighted prevalence within the function.
        max_prev = max((r["prevalence"] for r in skill_rows), default=0.0)
        for r in skill_rows:
            r["score"] = round(r["prevalence"] / max_prev * 100) if max_prev else 0

        skill_rows.sort(key=lambda r: (-r["score"], r["skill"]))
        rows.extend(skill_rows)

    return rows, {fn: dict(v) for fn, v in func_year_totals.items()}
