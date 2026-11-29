#!/usr/bin/env python3
"""Inventory hourly AIA/HMI coverage and extra sub-hourly FITS files."""

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import time

from astropy.io import fits
from astropy.time import Time


# AIA filenames use either a 4-digit (HHMM) or 6-digit (HHMMSS) time field.
AIA_NAME = re.compile(r"AIA(?P<date>\d{8})_(?P<time>\d{4}|\d{6})_(?P<wave>\d{4})\.fits$")
HMI_NAME = re.compile(
    r"(?P<series>hmi\.[^.]+)\.(?P<date>\d{8})_(?P<time>\d{6})_TAI\.fits$"
)
HOUR = timedelta(hours=1)


def parse_utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("timestamps must include a UTC offset or Z")
    return parsed.astimezone(timezone.utc)


def default_end():
    return datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


def file_obs_time(path, instrument):
    """Read the actual observation time from the FITS header.

    Standard SDO packages carry the image (and T_OBS) in HDU 1; some files in
    /mnt/sun are single-HDU packages with the image in the primary HDU. Check
    the primary header first, then HDU 1. Deliberately never calls len(hdus):
    that forces astropy to read ALL HDUs, which crashes on files whose later
    HDUs are corrupt even though HDU 1 (the image we need) is fine.
    """
    with fits.open(path, mode="readonly", memmap=False) as hdus:
        if "T_OBS" in hdus[0].header:
            header = hdus[0].header
        else:
            header = hdus[1].header
        raw = header["T_OBS"]
        if instrument == "AIA":
            observed = Time(raw, format="isot", scale="utc")
        else:
            tai_date, tai_clock = raw.removesuffix("_TAI").split("_")
            tai_text = f"{tai_date.replace('.', '-')}T{tai_clock}"
            observed = Time(tai_text, format="isot", scale="tai")
        obs_utc = observed.utc.to_datetime(timezone=timezone.utc)
        dimensions = f"{header.get('NAXIS1', 'unknown')}x{header.get('NAXIS2', 'unknown')}"
    return obs_utc, raw, dimensions


def nearest_hour(observed):
    hour = observed.replace(minute=0, second=0, microsecond=0)
    if observed - hour >= timedelta(minutes=30):
        hour += HOUR
    return hour


def product_files(aia_root, hmi_root, start, end, excluded=frozenset()):
    products = defaultdict(list)
    unrecognized = []
    first_year, last_year = start.year, (end - timedelta(microseconds=1)).year

    for wave_dir in sorted(path for path in aia_root.iterdir() if path.is_dir() and path.name.isdigit()):
        wave = wave_dir.name
        products[f"AIA_{wave}"]
        before_count = len(products[f"AIA_{wave}"])
        print(f"Scanning AIA {wave}", flush=True)
        for year in range(first_year, last_year + 1):
            year_dir = wave_dir / str(year)
            if not year_dir.is_dir():
                continue
            for path in sorted(year_dir.rglob("*.fits")):
                if str(path) in excluded:
                    continue
                match = AIA_NAME.fullmatch(path.name)
                if match is None or match.group("wave") != wave:
                    unrecognized.append(("AIA", path, "filename does not match wavelength directory"))
                    continue
                time_field = match.group("time")
                if len(time_field) == 5:
                    unrecognized.append(("AIA", path, "filename time field has 5 digits"))
                    continue
                raw_stamp = match.group("date") + (time_field + "00" if len(time_field) == 4 else time_field)
                filename_time = datetime.strptime(raw_stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                if not start - HOUR <= filename_time < end + HOUR:
                    continue
                observed, raw_header_time, dimensions = file_obs_time(path, "AIA")
                products[f"AIA_{wave}"].append(
                    (path, observed, raw_header_time, "UTC", dimensions)
                )
        print(f"  Read {len(products[f'AIA_{wave}']) - before_count} FITS headers", flush=True)

    products["hmi.M_720s"]
    for year in range(first_year, last_year + 1):
        year_dir = hmi_root / str(year)
        if not year_dir.is_dir():
            continue
        print(f"Scanning HMI {year}", flush=True)
        before_count = sum(len(records) for records in products.values())
        for path in sorted(year_dir.rglob("*.fits")):
            if str(path) in excluded:
                continue
            match = HMI_NAME.fullmatch(path.name)
            if match is None:
                unrecognized.append(("HMI", path, "filename does not match HMI TAI pattern"))
                continue
            raw_stamp = match.group("date") + match.group("time")
            filename_time = datetime.strptime(raw_stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            if not start - HOUR <= filename_time < end + HOUR:
                continue
            observed, raw_header_time, dimensions = file_obs_time(path, "HMI")
            products[match.group("series")].append(
                (path, observed, raw_header_time, "TAI", dimensions)
            )
        after_count = sum(len(records) for records in products.values())
        print(f"  Read {after_count - before_count} FITS headers", flush=True)

    return products, unrecognized


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build(args):
    start = parse_utc(args.start)
    end = parse_utc(args.end) if args.end else default_end()
    if start >= end:
        raise SystemExit("start must precede end")
    if start.minute or start.second or start.microsecond or end.minute or end.second or end.microsecond:
        raise SystemExit("start and end must be on UTC hour boundaries")
    if args.tolerance_minutes <= 0 or args.tolerance_minutes > 30:
        raise SystemExit("tolerance must be greater than 0 and at most 30 minutes")
    if not args.aia_root.is_dir() or not args.hmi_root.is_dir():
        raise SystemExit("AIA or HMI archive root is missing")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"output directory is not empty: {args.output_dir}")

    excluded = set()
    if args.exclude_file is not None:
        lines = [line.strip() for line in args.exclude_file.read_text().splitlines()]
        excluded = {line for line in lines if line and not line.startswith("#")}
    products, unrecognized = product_files(args.aia_root, args.hmi_root, start, end, excluded)
    if not products:
        raise SystemExit("no matching AIA or HMI FITS files found in the requested interval")

    selected_rows = []
    missing_rows = []
    extra_rows = []
    summary_products = {}
    tolerance = timedelta(minutes=args.tolerance_minutes)
    hours = []
    hour = start
    while hour < end:
        hours.append(hour)
        hour += HOUR

    for product, observations in sorted(products.items()):
        by_hour = defaultdict(list)
        for record in observations:
            path, observed, raw_header_time, time_scale, dimensions = record
            target_hour = nearest_hour(observed)
            by_hour[target_hour].append(record)

        product_selected = set()
        present_count = 0
        for expected_hour in hours:
            candidates = [
                record for record in by_hour.get(expected_hour, [])
                if abs(record[1] - expected_hour) <= tolerance
            ]
            candidates.sort(key=lambda record: (abs((record[1] - expected_hour).total_seconds()), str(record[0])))
            if candidates:
                chosen = candidates[0]
                path, observed, raw_header_time, time_scale, dimensions = chosen
                product_selected.add(path)
                present_count += 1
                row = {
                    "product": product,
                    "hour_utc": expected_hour.isoformat(),
                    "status": "present",
                    "selected_path": str(path),
                    "t_obs_header": raw_header_time,
                    "t_obs_scale": time_scale,
                    "t_obs_utc": observed.isoformat(),
                    "offset_seconds": round((observed - expected_hour).total_seconds(), 3),
                    "image_dimensions": dimensions,
                    "files_assigned_to_hour": len(by_hour.get(expected_hour, [])),
                }
            else:
                row = {
                    "product": product,
                    "hour_utc": expected_hour.isoformat(),
                    "status": "missing",
                    "selected_path": "",
                    "t_obs_header": "",
                    "t_obs_scale": "",
                    "t_obs_utc": "",
                    "offset_seconds": "",
                    "image_dimensions": "",
                    "files_assigned_to_hour": len(by_hour.get(expected_hour, [])),
                }
                missing_rows.append({"product": product, "hour_utc": expected_hour.isoformat()})
            selected_rows.append(row)

        extra_count = 0
        for expected_hour, records in by_hour.items():
            for path, observed, raw_header_time, time_scale, dimensions in records:
                if path in product_selected:
                    continue
                extra_count += 1
                extra_rows.append({
                    "product": product,
                    "hour_utc": expected_hour.isoformat(),
                    "path": str(path),
                    "t_obs_header": raw_header_time,
                    "t_obs_scale": time_scale,
                    "t_obs_utc": observed.isoformat(),
                    "offset_seconds": round((observed - expected_hour).total_seconds(), 3),
                    "image_dimensions": dimensions,
                    "reason": "additional observation assigned to an already sampled hour",
                })
        summary_products[product] = {
            "files_in_range": len(observations),
            "hourly_slots": len(hours),
            "present_hourly_slots": present_count,
            "missing_hourly_slots": len(hours) - present_count,
            "unneeded_subhourly_files": extra_count,
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "hourly_coverage_manifest.csv",
        ["product", "hour_utc", "status", "selected_path", "t_obs_header", "t_obs_scale",
         "t_obs_utc", "offset_seconds", "image_dimensions", "files_assigned_to_hour"],
        selected_rows,
    )
    write_csv(
        args.output_dir / "missing_hourly_intervals.csv",
        ["product", "hour_utc"], missing_rows,
    )
    write_csv(
        args.output_dir / "unneeded_subhourly_files.csv",
        ["product", "hour_utc", "path", "t_obs_header", "t_obs_scale", "t_obs_utc",
         "offset_seconds", "image_dimensions", "reason"],
        extra_rows,
    )
    write_csv(
        args.output_dir / "unrecognized_fits.csv",
        ["instrument", "path", "reason"],
        ({"instrument": instrument, "path": str(path), "reason": reason}
         for instrument, path, reason in unrecognized),
    )

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "start_utc_inclusive": start.isoformat(),
        "end_utc_exclusive": end.isoformat(),
        "hourly_match_tolerance_minutes": args.tolerance_minutes,
        "hourly_selection": "one file per product/hour, nearest actual T_OBS to the UTC hour boundary",
        "time_source": "FITS T_OBS (image extension, or primary header for single-HDU packages); AIA parsed as UTC, HMI parsed as TAI then converted to UTC",
        "archive_roots": {"aia": str(args.aia_root), "hmi": str(args.hmi_root)},
        "excluded_files": {
            "count": len(excluded),
            "exclude_file": str(args.exclude_file) if args.exclude_file is not None else None,
            "reason": "files skipped on purpose, see exclude file",
        },
        "products": summary_products,
        "totals": {
            "hourly_manifest_rows": len(selected_rows),
            "missing_hourly_intervals": len(missing_rows),
            "unneeded_subhourly_files": len(extra_rows),
            "unrecognized_fits_files": len(unrecognized),
        },
        "notes": [
            "AIA filenames use either a 4-digit (HHMM) or 6-digit (HHMMSS) time field; HHMM files are treated as HHMM:00 only for the filename pre-filter, final assignment still uses T_OBS.",
            "Excluded files (if any) are skipped before parsing and are NOT counted in any product.",
            "Read-only inventory: no source FITS files were changed, removed, or downloaded.",
            "Unneeded files are only listed; the script does not delete or move them.",
            "Quality flags and pixel decodability are not evaluated.",
        ],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aia-root", type=Path, default=Path("/mnt/sun/sdo/aia/L0"))
    parser.add_argument("--hmi-root", type=Path, default=Path("/mnt/sun/sdo/hmi/fits"))
    parser.add_argument("--start", default="2024-01-01T00:00:00Z")
    parser.add_argument("--end", help="UTC exclusive end on an hour boundary; default is now rounded down to the hour")
    parser.add_argument("--tolerance-minutes", type=int, default=30)
    parser.add_argument("--exclude-file", type=Path, default=None,
                        help="text file listing absolute FITS paths to skip, one per line (# comments allowed)")
    parser.add_argument("--output-dir", type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
