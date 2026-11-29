#!/usr/bin/env python3
"""Combine the per-tree SDO hourly ledgers into a unified view.

For each AIA wavelength, report per UTC hour whether a file exists in the L0
tree, the fits tree, both, or neither; emit the union missing-hour list and a
per wave/year coverage table. HMI (from the run that included hmi/fits) is
summarized per series and year. A machine-readable analysis.json with
tree-overlap statistics (if provided) is folded into README.md.
"""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


def hours_in_window_by_year(start, end):
    """Count UTC hours of the [start, end) window per calendar year."""
    per_year = defaultdict(int)
    hour = start.replace(minute=0, second=0, microsecond=0)
    while hour < end:
        per_year[hour.year] += 1
        hour += timedelta(hours=1)
    return per_year


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def aia_index(rows):
    hours = defaultdict(set)
    selected = {}
    for row in rows:
        product = row["product"]
        if product.startswith("AIA_") and row["status"] == "present":
            hours[product].add(row["hour_utc"])
            selected[(product, row["hour_utc"])] = row["selected_path"]
    return hours, selected


def hmi_index(rows):
    hours = defaultdict(set)
    for row in rows:
        if row["product"].startswith("hmi.") and row["status"] == "present":
            hours[row["product"]].add(row["hour_utc"])
    return hours


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build(args):
    def aia_missing(directory):
        missing = defaultdict(set)
        for row in read_rows(directory / "missing_hourly_intervals.csv"):
            if row["product"].startswith("AIA_"):
                missing[row["product"]].add(row["hour_utc"])
        return missing

    l0_summary = json.loads((args.l0 / "summary.json").read_text())
    window_start = datetime.fromisoformat(l0_summary["start_utc_inclusive"].replace("Z", "+00:00"))
    window_end = datetime.fromisoformat(l0_summary["end_utc_exclusive"].replace("Z", "+00:00"))
    window_hours_by_year = hours_in_window_by_year(window_start, window_end)

    l0 = read_rows(args.l0 / "hourly_coverage_manifest.csv")
    fits = read_rows(args.fits / "hourly_coverage_manifest.csv")
    l0_missing = aia_missing(args.l0)
    fits_missing = aia_missing(args.fits)

    l0_hours, l0_sel = aia_index(l0)
    fits_hours, fits_sel = aia_index(fits)
    hmi_hours = hmi_index(l0)
    waves = sorted(set(l0_hours) | set(fits_hours) | set(l0_missing) | set(fits_missing))

    cov_rows = []
    union_missing_rows = []
    year_rows = []
    for wave in waves:
        a = l0_hours.get(wave, set())
        b = fits_hours.get(wave, set())
        ma = l0_missing.get(wave, set())
        mb = fits_missing.get(wave, set())
        union_present = a | b
        union_missing = ma & mb
        for hour in sorted(union_present | union_missing):
            in_a, in_b = hour in a, hour in b
            status = "both" if in_a and in_b else ("l0_only" if in_a else ("fits_only" if in_b else "neither"))
            cov_rows.append({
                "wave": wave, "hour_utc": hour, "in_l0": int(in_a), "in_fits": int(in_b),
                "union_status": status,
                "l0_selected": l0_sel.get((wave, hour), ""), "fits_selected": fits_sel.get((wave, hour), ""),
            })
            if status == "neither":
                union_missing_rows.append({"wave": wave, "hour_utc": hour})
        l0_year = defaultdict(int)
        for row in l0:
            if row["product"] == wave:
                l0_year[row["hour_utc"][:4]] += 1
        fits_year = defaultdict(int)
        for row in fits:
            if row["product"] == wave:
                fits_year[row["hour_utc"][:4]] += 1
        present_year = defaultdict(int)
        for hour in union_present:
            present_year[hour[:4]] += 1
        for year in sorted(set(l0_year) | set(fits_year) | set(present_year)):
            year_rows.append({
                "wave": wave, "year": year,
                "l0_files": l0_year.get(year, 0), "fits_files": fits_year.get(year, 0),
                "union_present_hours": present_year.get(year, 0),
                "union_missing_hours": window_hours_by_year.get(int(year), 0) - present_year.get(year, 0),
            })

    hmi_rows = []
    for series in sorted(hmi_hours):
        per_year = defaultdict(int)
        for hour in hmi_hours[series]:
            per_year[hour[:4]] += 1
        for year in sorted(per_year):
            hmi_rows.append({
                "series": series, "year": year,
                "present_hours": per_year[year],
                "expected_hours": window_hours_by_year.get(int(year), 0),
            })

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "unified_hourly_coverage.csv",
              ["wave", "hour_utc", "in_l0", "in_fits", "union_status", "l0_selected", "fits_selected"],
              cov_rows)
    write_csv(args.out / "unified_missing_intervals.csv", ["wave", "hour_utc"], union_missing_rows)
    write_csv(args.out / "wave_year_coverage.csv",
              ["wave", "year", "l0_files", "fits_files", "union_present_hours", "union_missing_hours"],
              year_rows)
    write_csv(args.out / "hmi_series_year_coverage.csv",
              ["series", "year", "present_hours", "expected_hours"], hmi_rows)

    fits_summary = json.loads((args.fits / "summary.json").read_text())
    analysis = None
    if args.analysis is not None:
        analysis = json.loads(args.analysis.read_text())

    excluded = 0
    if args.excluded is not None and args.excluded.exists():
        excluded = sum(1 for line in args.excluded.read_text().splitlines() if line.strip() and not line.startswith("#"))

    summary = {
        "created": "unified view of per-tree ledgers",
        "window_utc": [l0_summary["start_utc_inclusive"], l0_summary["end_utc_exclusive"]],
        "l0_run": l0_summary["totals"],
        "fits_run": fits_summary["totals"],
        "excluded_files": excluded,
        "unified": {
            "coverage_hours_rows": len(cov_rows),
            "union_missing_hours": len(union_missing_rows),
            "hmi_series_years": len(hmi_rows),
        },
        "analysis": analysis,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_readme(args, summary)
    print(json.dumps(summary, indent=2))


def write_readme(args, summary):
    lines = []
    lines.append("# SDO hourly archive ledger - unified view")
    lines.append("")
    lines.append(f"Window (UTC): {summary['window_utc'][0]} .. {summary['window_utc'][1]} (exclusive)")
    lines.append("")
    lines.append("## Per-tree run totals")
    lines.append("")
    lines.append("| run | hourly rows | missing hours | unneeded sub-hourly files | unrecognized |")
    lines.append("|---|---|---|---|---|")
    for name, totals in (("aia/L0 + hmi", summary["l0_run"]), ("aia/fits", summary["fits_run"])):
        lines.append(f"| {name} | {totals['hourly_manifest_rows']} | {totals['missing_hourly_intervals']} | {totals['unneeded_subhourly_files']} | {totals['unrecognized_fits_files']} |")
    lines.append("")
    lines.append(f"Excluded files (structurally unreadable, see excluded_files.txt): {summary['excluded_files']}")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("- `unified_hourly_coverage.csv`: one row per wave/UTC hour; `union_status` in {both, l0_only, fits_only, neither}.")
    lines.append("- `unified_missing_intervals.csv`: wave/hour with no file in either tree.")
    lines.append("- `wave_year_coverage.csv`: file counts and hourly coverage per wave/year.")
    lines.append("- `hmi_series_year_coverage.csv`: present vs expected hours per HMI series/year.")
    lines.append("")
    lines.append("## Rules")
    lines.append("")
    lines.append("- One file kept per product/UTC hour: the file whose T_OBS is closest to the hour boundary (<=30 min), from the per-tree ledgers.")
    lines.append("- 'unneeded sub-hourly files' = files beyond the one kept per hour, in each tree.")
    lines.append("- For a single unified archive: for each (wave, hour) with union_status 'both', the two copies are interchangeable (verified identical by sampling); keep one (prefer L0) and drop the other plus all unneeded and excluded files.")
    if summary.get("analysis"):
        lines.append("")
        lines.append("## Tree overlap (filename-level)")
        lines.append("")
        a = summary["analysis"]
        lines.append(f"- AIA files present in both L0 and fits: {a.get('aia_in_both')}")
        lines.append(f"- AIA files only in L0: {a.get('aia_l0_only')}; only in fits: {a.get('aia_fits_only')}")
        lines.append(f"- aia/hmi/fits files also present in hmi/fits: {a.get('hmi_in_both')} (subset: {str(bool(a.get('hmi_aia_only'))).lower() == 'false' and 'yes' or 'no'})")
    (args.out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l0", type=Path, required=True, help="output dir of the L0-tree ledger run")
    parser.add_argument("--fits", type=Path, required=True, help="output dir of the fits-tree ledger run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--excluded", type=Path, default=None, help="excluded files list (for the README count)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis.json with tree-overlap statistics")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
