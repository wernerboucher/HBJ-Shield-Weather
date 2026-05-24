r"""
Fetch and shape Open-Meteo historical weather for NZC match timelines.

Stage:
  data\processed\nzc\<dataset>\06_weather\

Inputs, preferred staged layout:
  data\processed\nzc\<dataset>\00_match_index\<dataset>_matches.csv
  data\processed\nzc\<dataset>\05_venues\<dataset>_venue_master.csv
  data\processed\nzc\<dataset>\05_venues\<dataset>_match_venue_bridge.csv

Fallback flat layout is also supported:
  data\processed\nzc\<dataset>_matches.csv
  data\processed\nzc\<dataset>_venue_master_v02.csv
  data\processed\nzc\<dataset>_match_venue_bridge_v02.csv

Outputs:
  <dataset>_weather_request_plan.csv
  cache\open_meteo_<venue_id>_<start>_<end>.json
  <dataset>_weather_hourly_raw.csv
  <dataset>_weather_hourly_clean.csv
  <dataset>_match_weather_context_v01.csv
  <dataset>_weather_qa_v01.csv

Default behaviour:
  --plan-only builds the request plan and stops.
  --fetch reads the request plan, fetches/cache weather, flattens hourly data,
          and builds match-level antecedent weather context.

Example:
  py scripts\nzc_get_open_meteo_weather.py hbj_shield_202526 --plan-only
  py scripts\nzc_get_open_meteo_weather.py hbj_shield_202526 --fetch --sleep-seconds 3
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_ROOT = Path(r"D:\Docs\NZC extracts")
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

DEFAULT_HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "weather_code",
    "surface_pressure",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "soil_temperature_0_to_7cm",
    "soil_moisture_0_to_7cm",
    "vapour_pressure_deficit",
]


@dataclass(frozen=True)
class Paths:
    root: Path
    dataset: str

    @property
    def processed_flat(self) -> Path:
        return self.root / "data" / "processed" / "nzc"

    @property
    def processed_dataset(self) -> Path:
        return self.processed_flat / self.dataset

    @property
    def match_index_dir(self) -> Path:
        return self.processed_dataset / "00_match_index"

    @property
    def venues_dir(self) -> Path:
        return self.processed_dataset / "05_venues"

    @property
    def weather_dir(self) -> Path:
        return self.processed_dataset / "06_weather"

    @property
    def weather_cache_dir(self) -> Path:
        return self.weather_dir / "cache"

    @property
    def request_plan_csv(self) -> Path:
        return self.weather_dir / f"{self.dataset}_weather_request_plan.csv"

    @property
    def hourly_raw_csv(self) -> Path:
        return self.weather_dir / f"{self.dataset}_weather_hourly_raw.csv"

    @property
    def hourly_clean_csv(self) -> Path:
        return self.weather_dir / f"{self.dataset}_weather_hourly_clean.csv"

    @property
    def match_context_csv(self) -> Path:
        return self.weather_dir / f"{self.dataset}_match_weather_context_v01.csv"

    @property
    def qa_csv(self) -> Path:
        return self.weather_dir / f"{self.dataset}_weather_qa_v01.csv"


def first_existing(paths: Iterable[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("None of these paths exist:\n" + "\n".join(str(p) for p in paths))


def ensure_output_dirs(paths: Paths) -> None:
    paths.weather_dir.mkdir(parents=True, exist_ok=True)
    paths.weather_cache_dir.mkdir(parents=True, exist_ok=True)


def read_inputs(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matches_path = first_existing([
        paths.match_index_dir / f"{paths.dataset}_matches.csv",
        paths.processed_flat / f"{paths.dataset}_matches.csv",
    ])

    venue_master_path = first_existing([
        paths.venues_dir / f"{paths.dataset}_venue_master.csv",
        paths.venues_dir / f"{paths.dataset}_venue_master_v02.csv",
        paths.processed_flat / f"{paths.dataset}_venue_master.csv",
        paths.processed_flat / f"{paths.dataset}_venue_master_v02.csv",
    ])

    bridge_path = first_existing([
        paths.venues_dir / f"{paths.dataset}_match_venue_bridge.csv",
        paths.venues_dir / f"{paths.dataset}_match_venue_bridge_v02.csv",
        paths.processed_flat / f"{paths.dataset}_match_venue_bridge.csv",
        paths.processed_flat / f"{paths.dataset}_match_venue_bridge_v02.csv",
    ])

    matches = pd.read_csv(matches_path)
    venue_master = pd.read_csv(venue_master_path)
    bridge = pd.read_csv(bridge_path)

    required_matches = {"match_gid", "match_gid_short", "start_date", "start_datetime_utc", "ground_name"}
    required_venues = {"venue_id", "latitude", "longitude", "timezone"}
    required_bridge = {"match_gid", "venue_id"}

    missing = required_matches - set(matches.columns)
    if missing:
        raise ValueError(f"Matches file missing columns: {sorted(missing)}")

    missing = required_venues - set(venue_master.columns)
    if missing:
        raise ValueError(f"Venue master missing columns: {sorted(missing)}")

    missing = required_bridge - set(bridge.columns)
    if missing:
        raise ValueError(f"Match-venue bridge missing columns: {sorted(missing)}")

    return matches, venue_master, bridge


def to_local_datetime_from_utc(series: pd.Series, timezone: str = "Pacific/Auckland") -> pd.Series:
    # start_datetime_utc is currently stored as a naive UTC string.
    # utc=True makes that explicit before converting to NZ local time.
    return pd.to_datetime(series, utc=True, errors="coerce").dt.tz_convert(timezone)


def build_weather_request_plan(
    paths: Paths,
    lookback_days: int,
    post_days: int,
    variables: list[str],
) -> pd.DataFrame:
    matches, venue_master, bridge = read_inputs(paths)

    bridge_small = bridge[["match_gid", "venue_id"]].drop_duplicates()
    match_venue = matches.merge(bridge_small, on="match_gid", how="left")

    missing_venues = match_venue.loc[match_venue["venue_id"].isna(), ["match_gid", "ground_name"]]
    if len(missing_venues):
        raise ValueError(
            "Some matches do not have venue_id. Fix match_venue_bridge first:\n"
            + missing_venues.to_string(index=False)
        )

    venue_cols = [
        "venue_id",
        "venue_name_canonical",
        "venue_display_name",
        "city",
        "region",
        "country",
        "latitude",
        "longitude",
        "timezone",
    ]
    venue_cols = [c for c in venue_cols if c in venue_master.columns]

    match_venue = match_venue.merge(venue_master[venue_cols], on="venue_id", how="left")

    missing_coords = match_venue.loc[
        match_venue["latitude"].isna() | match_venue["longitude"].isna(),
        ["venue_id", "ground_name"],
    ].drop_duplicates()
    if len(missing_coords):
        raise ValueError(
            "Some mapped venues are missing latitude/longitude:\n"
            + missing_coords.to_string(index=False)
        )

    # This project is NZ-only for now. If future comps introduce multiple timezones,
    # build one request per venue+timezone and convert per row.
    match_venue["match_start_local"] = to_local_datetime_from_utc(
        match_venue["start_datetime_utc"],
        timezone="Pacific/Auckland",
    )
    match_venue["match_local_date"] = match_venue["match_start_local"].dt.date

    rows = []
    for venue_id, group in match_venue.groupby("venue_id", dropna=False):
        group = group.sort_values("match_start_local")
        first_match_date = pd.to_datetime(group["match_local_date"].min()).date()
        last_match_date = pd.to_datetime(group["match_local_date"].max()).date()
        start_date = (pd.Timestamp(first_match_date) - pd.Timedelta(days=lookback_days)).date()
        end_date = (pd.Timestamp(last_match_date) + pd.Timedelta(days=post_days)).date()

        first = group.iloc[0]
        request_id = f"{venue_id}_{start_date}_{end_date}"

        rows.append({
            "weather_request_id": request_id,
            "dataset": paths.dataset,
            "venue_id": venue_id,
            "venue_name_canonical": first.get("venue_name_canonical", ""),
            "venue_display_name": first.get("venue_display_name", first.get("ground_name", "")),
            "city": first.get("city", ""),
            "region": first.get("region", ""),
            "country": first.get("country", ""),
            "latitude": float(first["latitude"]),
            "longitude": float(first["longitude"]),
            "timezone": first.get("timezone", "Pacific/Auckland") or "Pacific/Auckland",
            "first_match_date": str(first_match_date),
            "last_match_date": str(last_match_date),
            "weather_fetch_start_date": str(start_date),
            "weather_fetch_end_date": str(end_date),
            "lookback_days": lookback_days,
            "post_days": post_days,
            "match_count": len(group),
            "match_gids": "|".join(group["match_gid"].astype(str).tolist()),
            "hourly_variables": ",".join(variables),
            "variable_count": len(variables),
            "request_status": "planned",
            "cache_filename": f"open_meteo_{venue_id}_{start_date}_{end_date}.json",
        })

    plan = pd.DataFrame(rows).sort_values(["weather_fetch_start_date", "venue_id"])
    ensure_output_dirs(paths)
    plan.to_csv(paths.request_plan_csv, index=False)
    return plan


def build_open_meteo_url(row: pd.Series, variables: list[str]) -> str:
    params = {
        "latitude": row["latitude"],
        "longitude": row["longitude"],
        "start_date": row["weather_fetch_start_date"],
        "end_date": row["weather_fetch_end_date"],
        "hourly": ",".join(variables),
        "timezone": row.get("timezone", "Pacific/Auckland") or "Pacific/Auckland",
        "timeformat": "iso8601",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }
    return OPEN_METEO_ARCHIVE_URL + "?" + urllib.parse.urlencode(params)


def fetch_json(url: str, timeout_seconds: int = 60) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "nzc-weather-analytics/0.1 (personal non-commercial research)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        body = response.read().decode("utf-8")
    data = json.loads(body)

    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"Open-Meteo error: {data.get('reason', data)}")

    return data


def load_or_fetch_request(
    paths: Paths,
    row: pd.Series,
    variables: list[str],
    force: bool,
    sleep_seconds: float,
) -> tuple[dict, str]:
    cache_path = paths.weather_cache_dir / str(row["cache_filename"])

    if cache_path.exists() and not force:
        with cache_path.open("r", encoding="utf-8") as f:
            return json.load(f), "cache_hit"

    url = build_open_meteo_url(row, variables)
    data = fetch_json(url)
    cache_payload = {
        "request_url": url,
        "weather_request_id": row["weather_request_id"],
        "venue_id": row["venue_id"],
        "fetched_at_note": "Fetched by nzc_get_open_meteo_weather.py",
        "response": data,
    }

    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(cache_payload, f, ensure_ascii=False, indent=2)

    if sleep_seconds > 0:
        time.sleep(sleep_seconds)

    return cache_payload, "fetched"


def flatten_open_meteo_response(row: pd.Series, payload: dict, variables: list[str]) -> tuple[pd.DataFrame, dict]:
    response = payload.get("response", payload)
    hourly = response.get("hourly", {})

    if "time" not in hourly:
        raise ValueError(f"No hourly.time in response for {row['weather_request_id']}")

    out = pd.DataFrame({"weather_datetime_local": hourly["time"]})
    missing_vars = []

    for variable in variables:
        if variable in hourly:
            out[variable] = hourly[variable]
        else:
            out[variable] = pd.NA
            missing_vars.append(variable)

    out.insert(0, "weather_request_id", row["weather_request_id"])
    out.insert(1, "dataset", row["dataset"])
    out.insert(2, "venue_id", row["venue_id"])
    out.insert(3, "latitude", row["latitude"])
    out.insert(4, "longitude", row["longitude"])
    out.insert(5, "timezone", row.get("timezone", "Pacific/Auckland"))

    qa = {
        "weather_request_id": row["weather_request_id"],
        "venue_id": row["venue_id"],
        "rows_returned": len(out),
        "missing_variables": ",".join(missing_vars),
        "missing_variable_count": len(missing_vars),
        "response_latitude": response.get("latitude"),
        "response_longitude": response.get("longitude"),
        "response_timezone": response.get("timezone"),
        "response_elevation": response.get("elevation"),
        "generationtime_ms": response.get("generationtime_ms"),
        "utc_offset_seconds": response.get("utc_offset_seconds"),
    }

    return out, qa


def fetch_weather_from_plan(
    paths: Paths,
    force: bool,
    sleep_seconds: float,
    variables: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not paths.request_plan_csv.exists():
        raise FileNotFoundError(
            f"Request plan does not exist: {paths.request_plan_csv}\n"
            "Run with --plan-only first."
        )

    ensure_output_dirs(paths)
    plan = pd.read_csv(paths.request_plan_csv)

    hourly_frames = []
    qa_rows = []

    for _, row in plan.iterrows():
        print(f"Weather request: {row['weather_request_id']}")
        payload, status = load_or_fetch_request(
            paths=paths,
            row=row,
            variables=variables,
            force=force,
            sleep_seconds=sleep_seconds,
        )
        frame, qa = flatten_open_meteo_response(row, payload, variables)
        qa["fetch_status"] = status
        qa["cache_filename"] = row["cache_filename"]
        hourly_frames.append(frame)
        qa_rows.append(qa)

    hourly_raw = pd.concat(hourly_frames, ignore_index=True) if hourly_frames else pd.DataFrame()
    qa = pd.DataFrame(qa_rows)

    hourly_raw.to_csv(paths.hourly_raw_csv, index=False)

    hourly_clean = clean_hourly_weather(hourly_raw)
    hourly_clean.to_csv(paths.hourly_clean_csv, index=False)

    qa.to_csv(paths.qa_csv, index=False)
    return hourly_clean, qa


def clean_hourly_weather(hourly: pd.DataFrame) -> pd.DataFrame:
    out = hourly.copy()
    out["weather_datetime_local"] = pd.to_datetime(out["weather_datetime_local"], errors="coerce")
    out["weather_date_local"] = out["weather_datetime_local"].dt.date.astype(str)
    out["weather_hour_local"] = out["weather_datetime_local"].dt.hour
    out = out.sort_values(["venue_id", "weather_datetime_local"]).reset_index(drop=True)

    numeric_cols = [
        c for c in out.columns
        if c not in {
            "weather_request_id",
            "dataset",
            "venue_id",
            "timezone",
            "weather_datetime_local",
            "weather_date_local",
        }
    ]
    for c in numeric_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    # Keep explicit aliases for the rolling-window calculations.
    if "precipitation" in out.columns:
        out["precipitation_mm_prev_hour"] = out["precipitation"]
    if "rain" in out.columns:
        out["rain_mm_prev_hour"] = out["rain"]

    return out


def safe_sum(series: pd.Series) -> float:
    return float(pd.to_numeric(series, errors="coerce").fillna(0).sum())


def safe_max(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return None if values.empty else float(values.max())


def safe_mean(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return None if values.empty else float(values.mean())


def wetness_risk(row: dict) -> str:
    """Very deliberately a proxy, not a factual ground-condition label."""
    rain24 = row.get("rain_mm_prev_24h") or 0
    rain48 = row.get("rain_mm_prev_48h") or 0
    rain72 = row.get("rain_mm_prev_72h") or 0
    rain96 = row.get("rain_mm_prev_96h") or 0
    rain7d = row.get("rain_mm_prev_7d") or 0
    hours_since = row.get("hours_since_last_rain")
    soil = row.get("soil_moisture_0_to_7cm_latest_pre_match")

    soil_known_high = soil is not None and not (isinstance(soil, float) and math.isnan(soil)) and soil >= 0.40

    if rain24 >= 20 or rain48 >= 35 or rain72 >= 50 or soil_known_high:
        return "saturated_possible"
    if rain24 >= 10 or rain48 >= 20 or rain72 >= 35 or rain96 >= 45:
        return "high"
    if rain24 >= 3 or rain48 >= 10 or rain72 >= 20 or rain96 >= 30:
        return "moderate"
    if rain7d > 0 or (hours_since is not None and not math.isnan(hours_since) and hours_since < 48):
        return "low"
    return "dry"


def build_match_weather_context(paths: Paths, rain_threshold_mm: float = 0.1) -> pd.DataFrame:
    if not paths.hourly_clean_csv.exists():
        raise FileNotFoundError(
            f"Hourly clean weather does not exist: {paths.hourly_clean_csv}\n"
            "Run with --fetch first."
        )

    matches, venue_master, bridge = read_inputs(paths)
    hourly = pd.read_csv(paths.hourly_clean_csv)

    hourly["weather_datetime_local"] = pd.to_datetime(hourly["weather_datetime_local"], errors="coerce")

    match_venue = matches.merge(
        bridge[["match_gid", "venue_id"]].drop_duplicates(),
        on="match_gid",
        how="left",
    )

    match_venue = match_venue.merge(
        venue_master[["venue_id", "timezone"]].drop_duplicates(),
        on="venue_id",
        how="left",
        suffixes=("", "_venue"),
    )

    match_venue["timezone"] = match_venue["timezone"].fillna("Pacific/Auckland")
    # NZ-only assumption for now. Future multi-timezone comps should convert per row.
    match_venue["match_start_local"] = to_local_datetime_from_utc(
        match_venue["start_datetime_utc"],
        timezone="Pacific/Auckland",
    ).dt.tz_localize(None)

    rows = []
    windows = [6, 12, 24, 48, 72, 96, 168]

    for _, match in match_venue.iterrows():
        venue_id = match["venue_id"]
        match_start = match["match_start_local"]

        wh = hourly[hourly["venue_id"] == venue_id].copy()
        wh = wh[wh["weather_datetime_local"] < match_start]

        out = {
            "dataset": match.get("dataset", paths.dataset),
            "match_gid": match["match_gid"],
            "match_gid_short": match.get("match_gid_short", ""),
            "start_date": match.get("start_date", ""),
            "match_start_local": match_start,
            "venue_id": venue_id,
            "ground_name": match.get("ground_name", ""),
            "team1_name": match.get("team1_name", ""),
            "team2_name": match.get("team2_name", ""),
            "rain_threshold_mm": rain_threshold_mm,
        }

        precip_col = "precipitation_mm_prev_hour" if "precipitation_mm_prev_hour" in wh.columns else "precipitation"
        rain_col = "rain_mm_prev_hour" if "rain_mm_prev_hour" in wh.columns else "rain"

        for hours in windows:
            start_window = match_start - pd.Timedelta(hours=hours)
            ww = wh[(wh["weather_datetime_local"] >= start_window) & (wh["weather_datetime_local"] < match_start)]

            suffix = f"{hours}h" if hours < 168 else "7d"
            out[f"precip_mm_prev_{suffix}"] = safe_sum(ww[precip_col]) if precip_col in ww.columns else None
            out[f"rain_mm_prev_{suffix}"] = safe_sum(ww[rain_col]) if rain_col in ww.columns else None
            out[f"wet_hours_prev_{suffix}"] = int((pd.to_numeric(ww[precip_col], errors="coerce").fillna(0) >= rain_threshold_mm).sum()) if precip_col in ww.columns else None
            out[f"max_hourly_precip_prev_{suffix}"] = safe_max(ww[precip_col]) if precip_col in ww.columns else None

        # Drying/context variables: mostly useful over 24h and 48h.
        for hours in [24, 48, 72]:
            start_window = match_start - pd.Timedelta(hours=hours)
            ww = wh[(wh["weather_datetime_local"] >= start_window) & (wh["weather_datetime_local"] < match_start)]
            suffix = f"{hours}h"

            for var in [
                "temperature_2m",
                "relative_humidity_2m",
                "dew_point_2m",
                "apparent_temperature",
                "surface_pressure",
                "cloud_cover",
                "wind_speed_10m",
                "wind_gusts_10m",
                "vapour_pressure_deficit",
                "soil_temperature_0_to_7cm",
                "soil_moisture_0_to_7cm",
            ]:
                if var in ww.columns:
                    out[f"avg_{var}_prev_{suffix}"] = safe_mean(ww[var])

        # Latest pre-match soil moisture, if available.
        if "soil_moisture_0_to_7cm" in wh.columns:
            soil_known = wh.dropna(subset=["soil_moisture_0_to_7cm"]).sort_values("weather_datetime_local")
            out["soil_moisture_0_to_7cm_latest_pre_match"] = (
                None if soil_known.empty else float(soil_known.iloc[-1]["soil_moisture_0_to_7cm"])
            )

        # Hours since last meaningful rain.
        if precip_col in wh.columns:
            wet = wh[pd.to_numeric(wh[precip_col], errors="coerce").fillna(0) >= rain_threshold_mm]
            if wet.empty:
                out["hours_since_last_rain"] = None
                out["last_rain_datetime_local"] = None
            else:
                last_rain_time = wet["weather_datetime_local"].max()
                out["last_rain_datetime_local"] = last_rain_time
                out["hours_since_last_rain"] = (match_start - last_rain_time).total_seconds() / 3600

        out["antecedent_wetness_risk"] = wetness_risk(out)
        out["antecedent_wetness_risk_basis"] = (
            "Proxy based on Open-Meteo hourly precipitation/rain windows, "
            "drying-condition variables, and soil moisture where available. "
            "This is not a factual observation of ground or outfield condition."
        )

        rows.append(out)

    context = pd.DataFrame(rows).sort_values(["start_date", "match_gid_short"])
    context.to_csv(paths.match_context_csv, index=False)
    return context


def parse_variable_list(value: str | None) -> list[str]:
    if not value:
        return DEFAULT_HOURLY_VARIABLES
    return [v.strip() for v in value.split(",") if v.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="hbj_shield_202526")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--lookback-days", type=int, default=7)
    parser.add_argument("--post-days", type=int, default=1)
    parser.add_argument("--sleep-seconds", type=float, default=3.0)
    parser.add_argument("--force", action="store_true", help="Refetch even when cached JSON exists.")
    parser.add_argument("--plan-only", action="store_true", help="Build weather request plan and stop.")
    parser.add_argument("--fetch", action="store_true", help="Fetch/cache weather and build match weather context.")
    parser.add_argument(
        "--hourly-variables",
        default=None,
        help="Comma-separated Open-Meteo hourly variables. Defaults to project weather set.",
    )

    args = parser.parse_args()
    paths = Paths(root=Path(args.root), dataset=args.dataset)
    variables = parse_variable_list(args.hourly_variables)

    if not args.plan_only and not args.fetch:
        parser.error("Choose --plan-only or --fetch")

    ensure_output_dirs(paths)

    if args.plan_only:
        plan = build_weather_request_plan(
            paths=paths,
            lookback_days=args.lookback_days,
            post_days=args.post_days,
            variables=variables,
        )
        print(f"Wrote request plan: {paths.request_plan_csv}")
        print(f"Planned requests: {len(plan)}")
        print(plan[[
            "weather_request_id",
            "venue_id",
            "weather_fetch_start_date",
            "weather_fetch_end_date",
            "match_count",
            "variable_count",
        ]].to_string(index=False))

    if args.fetch:
        if not paths.request_plan_csv.exists():
            print("No request plan found, building one first.")
            build_weather_request_plan(
                paths=paths,
                lookback_days=args.lookback_days,
                post_days=args.post_days,
                variables=variables,
            )

        hourly, qa = fetch_weather_from_plan(
            paths=paths,
            force=args.force,
            sleep_seconds=args.sleep_seconds,
            variables=variables,
        )
        context = build_match_weather_context(paths=paths)

        print(f"Wrote hourly raw: {paths.hourly_raw_csv}")
        print(f"Wrote hourly clean: {paths.hourly_clean_csv}")
        print(f"Wrote match context: {paths.match_context_csv}")
        print(f"Wrote QA: {paths.qa_csv}")
        print(f"Hourly rows: {len(hourly)}")
        print(f"Match context rows: {len(context)}")
        print(f"QA rows: {len(qa)}")


if __name__ == "__main__":
    main()
