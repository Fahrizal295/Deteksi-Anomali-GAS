"""Offline, pilot-derived characterization of an S2 concentration profile."""
from __future__ import annotations

import statistics

from .provenance import explicit_utc

MAX_RATE = 50.0
P95_RATE = 25.0
MIN_RISE_DURATION = 15.0
PRIMARY_SLOPE_SECONDS = 10
SLOPE_WINDOWS = (5, PRIMARY_SLOPE_SECONDS, 30)


def _reading(row):
    if row["co2_valid"].lower() != "true" or not row["co2_ppm"] or not row["co2_timestamp"]:
        return None
    return explicit_utc(row["co2_timestamp"]), float(row["co2_ppm"])


def _crossings(data, values):
    result = {}
    for level in (700, 1000, 1500, 1800):
        result[str(level)] = next((
            {"sample_index": end["sample_index"], "ppm": end[values], "timestamp_utc": end["timestamp_utc"]}
            for previous, end in zip(data, data[1:])
            if end["sample_index"] == previous["sample_index"] + 1
            and previous[values] is not None and end[values] is not None
            and previous[values] < level <= end[values]
        ), None)
    return result


def characterize(rows, start_slot: int, stop_slot: int) -> dict:
    if not 0 <= start_slot < stop_slot:
        raise ValueError("Invalid scheduled increase window")
    raw = {int(row["sample_index"]): row for row in rows}
    details = []
    positive_rates = []
    longest = 0.0
    run = 0.0
    for i in range(start_slot, stop_slot):
        row = raw.get(i)
        current = _reading(row) if row else None
        previous = _reading(raw[i - 1]) if i > start_slot and i - 1 in raw else None
        rate, delta = None, None
        if previous is not None and current is not None:
            elapsed = (current[0] - previous[0]).total_seconds()
            if elapsed > 0:
                delta = current[1] - previous[1]
                rate = delta / elapsed
                if rate > 0:
                    positive_rates.append(rate)
                    run += elapsed
                    longest = max(longest, run)
        if rate is None or rate <= 0:
            run = 0.0
        ma = row.get("co2_ma") if row and row["valid"].lower() == "true" else None
        if ma in (None, "", "nan", "NaN"):
            ma = None
        else:
            ma = float(ma)
        sample = {
            "sample_index": i, "timestamp_utc": current[0].isoformat() if current else None,
            "raw_co2_ppm": current[1] if current else None, "ma5_co2_ppm": ma,
            "delta_ppm": delta, "rate_ppm_s": rate,
        }
        for seconds in SLOPE_WINDOWS:
            points = [_reading(raw[n]) if n in raw and n >= start_slot else None for n in range(i - seconds, i + 1)]
            slope = None
            if all(p is not None for p in points):
                x = [(p[0] - points[0][0]).total_seconds() for p in points]
                if all(b > a for a, b in zip(x, x[1:])):
                    slope = statistics.linear_regression(x, [p[1] for p in points]).slope
            sample[f"slope_{seconds}s_ppm_s"] = slope
        details.append(sample)

    max_rate = max(positive_rates, default=None)
    p95 = (statistics.quantiles(positive_rates, n=100, method="inclusive")[94]
           if len(positive_rates) > 1 else max_rate)
    slopes = [r["slope_10s_ppm_s"] for r in details if r["slope_10s_ppm_s"] is not None]
    possible_slopes = max(0, stop_slot - start_slot - PRIMARY_SLOPE_SECONDS)
    n_positive = sum(value > 0 for value in slopes)
    valid_rates = sum(r["rate_ppm_s"] is not None for r in details)
    checks = {
        "maximum_positive_rate": "N/A" if max_rate is None else ("PASS" if max_rate <= MAX_RATE else "FAIL"),
        "p95_positive_rate": "N/A" if p95 is None else ("PASS" if p95 <= P95_RATE else "FAIL"),
        "continuous_increase": "N/A" if not valid_rates else ("PASS" if longest >= MIN_RISE_DURATION else "FAIL"),
        "positive_rolling_10s": (
            "FAIL" if n_positive != len(slopes) else
            ("PASS" if possible_slopes and len(slopes) == possible_slopes else "N/A")
        ),
    }
    return {
        "scope": "OFFLINE_SCENARIO_CHARACTERIZATION_ONLY",
        "criteria_origin": "Proposed from S2 pilots; not a universal standard",
        "scheduled_increase_slots": [start_slot, stop_slot],
        "rules": {"max_positive_rate_ppm_s": MAX_RATE, "p95_positive_rate_ppm_s": P95_RATE,
                  "min_continuous_rise_s": MIN_RISE_DURATION,
                  "rolling_10s_rule": "strictly positive in every complete eligible window; N/A if coverage incomplete and no observed failure"},
        "checks": checks, "max_positive_rate_ppm_s": max_rate, "p95_positive_rate_ppm_s": p95,
        "median_positive_rate_ppm_s": statistics.median(positive_rates) if positive_rates else None,
        "longest_continuous_rise_s": longest if valid_rates else None,
        "observed_rate_pairs": valid_rates, "positive_rate_pairs": len(positive_rates),
        "rolling_10s": {"eligible": len(slopes), "possible": possible_slopes, "positive": n_positive},
        "raw_crossings": _crossings(details, "raw_co2_ppm"),
        "ma5_crossings": _crossings(details, "ma5_co2_ppm"),
        "per_sample": details,
    }
