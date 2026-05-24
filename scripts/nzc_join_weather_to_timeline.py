r"""
Join Open-Meteo hourly weather onto NZC innings timeline samples.

This script keeps the model practical:
  - smooth weather variables are linearly interpolated to the cricket sample time
  - rain/precipitation are attached as hourly bucket values
  - weather_code and wind_direction use nearest-hour values
  - only a few method fields are kept

Inputs, preferred staged layout:
  data\processed\nzc\<dataset>\04_innings_timeline\<dataset>_innings_timeline_samples_v01_1.csv
  data\processed\nzc\<dataset>\05_venues\<dataset>_match_venue_bridge.csv or *_v02.csv
  data\processed\nzc\<dataset>\05_venues\<dataset>_venue_master.csv or *_v02.csv
  data\processed\nzc\<dataset>\06_weather\<dataset>_weather_hourly_clean.csv

Outputs:
  data\processed\nzc\<dataset>\06_weather\<dataset>_weather_joined_timeline_v01.csv
  data\processed\nzc\<dataset>\06_weather\<dataset>_weather_joined_timeline_qa_v01.csv

Example:
  cd /d "D:\Docs\NZC extracts"
  py scripts\nzc_join_weather_to_timeline.py hbj_shield_202526
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_ROOT = Path(r"D:\Docs\NZC extracts")


SMOOTH_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "surface_pressure",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "wind_speed_10m",
    "wind_gusts_10m",
    "soil_temperature_0_to_7cm",
    "soil_moisture_0_to_7cm",
    "vapour_pressure_deficit",
]

NEAREST_VARS = [
    "weather_code",
    "wind_direction_10m",
]

RAIN_BUCKET_CANDIDATES = {
    "precipitation_mm_hour_bucket": ["precipitation_mm_prev_hour", "precipitation"],
    "rain_mm_hour_bucket": ["rain_mm_prev_hour", "rain"],
}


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
    def timeline_dir(self) -> Path:
        return self.processed_dataset / "04_innings_timeline"

    @property
    def venues_dir(self) -> Path:
        return self.processed_dataset / "05_venues"

    @property
    def weather_dir(self) -> Path:
        return self.processed_dataset / "06_weather"

    @property
    def output_csv(self) -> Path:
        return self.weather_dir / f"{self.dataset}_weather_joined_timeline_v01.csv"

    @property
    def qa_csv(self) -> Path:
        return self.weather_dir / f"{self.dataset}_weather_joined_timeline_qa_v01.csv"


def first_existing(paths: Iterable[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("None of these paths exist:\n" + "\n".join(str(p) for p in paths))


def ensure_dirs(paths: Paths) -> None:
    paths.weather_dir.mkdir(parents=True, exist_ok=True)


def read_inputs(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    timeline_path = first_existing([
        paths.timeline_dir / f"{paths.dataset}_innings_timeline_samples.csv",
        paths.timeline_dir / f"{paths.dataset}_innings_timeline_samples_v01_1.csv",
        paths.timeline_dir / f"{paths.dataset}_innings_timeline_samples_v01.csv",
        paths.processed_flat / f"{paths.dataset}_innings_timeline_samples_v01_1.csv",
        paths.processed_flat / f"{paths.dataset}_innings_timeline_samples_v01.csv",
    ])

    bridge_path = first_existing([
        paths.venues_dir / f"{paths.dataset}_match_venue_bridge.csv",
        paths.venues_dir / f"{paths.dataset}_match_venue_bridge_v02.csv",
        paths.processed_flat / f"{paths.dataset}_match_venue_bridge.csv",
        paths.processed_flat / f"{paths.dataset}_match_venue_bridge_v02.csv",
    ])

    venue_master_path = first_existing([
        paths.venues_dir / f"{paths.dataset}_venue_master.csv",
        paths.venues_dir / f"{paths.dataset}_venue_master_v02.csv",
        paths.processed_flat / f"{paths.dataset}_venue_master.csv",
        paths.processed_flat / f"{paths.dataset}_venue_master_v02.csv",
    ])

    weather_path = first_existing([
        paths.weather_dir / f"{paths.dataset}_weather_hourly_clean.csv",
        paths.processed_flat / f"{paths.dataset}_weather_hourly_clean.csv",
    ])

    timeline = pd.read_csv(timeline_path)
    bridge = pd.read_csv(bridge_path)
    venue_master = pd.read_csv(venue_master_path)
    weather = pd.read_csv(weather_path)

    required_timeline = {"match_gid", "match_gid_short", "innings_number", "sample_datetime_local"}
    required_bridge = {"match_gid", "venue_id"}
    required_weather = {"venue_id", "weather_datetime_local"}

    missing = required_timeline - set(timeline.columns)
    if missing:
        raise ValueError(f"Timeline file missing columns: {sorted(missing)}")

    missing = required_bridge - set(bridge.columns)
    if missing:
        raise ValueError(f"Match-venue bridge missing columns: {sorted(missing)}")

    missing = required_weather - set(weather.columns)
    if missing:
        raise ValueError(f"Weather hourly file missing columns: {sorted(missing)}")

    print(f"Timeline input: {timeline_path}")
    print(f"Bridge input:   {bridge_path}")
    print(f"Venue input:    {venue_master_path}")
    print(f"Weather input:  {weather_path}")

    return timeline, bridge, venue_master, weather


def prepare_timeline(
    timeline: pd.DataFrame,
    bridge: pd.DataFrame,
    venue_master: pd.DataFrame,
) -> pd.DataFrame:
    out = timeline.copy()
    out["sample_datetime_local"] = pd.to_datetime(out["sample_datetime_local"], errors="coerce")

    bridge_small_cols = ["match_gid", "venue_id"]
    for optional_col in ["ground_name"]:
        if optional_col in bridge.columns:
            bridge_small_cols.append(optional_col)

    bridge_small = bridge[bridge_small_cols].drop_duplicates("match_gid")
    out = out.merge(bridge_small, on="match_gid", how="left")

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
    out = out.merge(venue_master[venue_cols].drop_duplicates("venue_id"), on="venue_id", how="left")

    return out


def prepare_weather(weather: pd.DataFrame) -> pd.DataFrame:
    out = weather.copy()
    out["weather_datetime_local"] = pd.to_datetime(out["weather_datetime_local"], errors="coerce")
    out = out.dropna(subset=["venue_id", "weather_datetime_local"])
    out = out.sort_values(["venue_id", "weather_datetime_local"]).reset_index(drop=True)

    for col in SMOOTH_VARS + NEAREST_VARS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    for candidate_cols in RAIN_BUCKET_CANDIDATES.values():
        for col in candidate_cols:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def merge_weather_asof(
    timeline: pd.DataFrame,
    weather: pd.DataFrame,
    weather_cols: list[str],
    direction: str,
    suffix: str,
) -> pd.DataFrame:
    """Run pandas.merge_asof by venue to avoid global sorting edge cases."""
    pieces = []

    right_cols = ["venue_id", "weather_datetime_local"] + weather_cols
    right_cols = [c for c in right_cols if c in weather.columns]

    for venue_id, left_group in timeline.groupby("venue_id", dropna=False):
        left_group = left_group.sort_values("sample_datetime_local").copy()

        if pd.isna(venue_id):
            # Preserve rows with no venue mapping; weather columns remain blank.
            for col in right_cols:
                if col not in ("venue_id",):
                    left_group[f"{col}{suffix}"] = pd.NA
            pieces.append(left_group)
            continue

        right_group = weather.loc[weather["venue_id"] == venue_id, right_cols].sort_values("weather_datetime_local").copy()

        if right_group.empty:
            for col in right_cols:
                if col not in ("venue_id",):
                    left_group[f"{col}{suffix}"] = pd.NA
            pieces.append(left_group)
            continue

        merged = pd.merge_asof(
            left_group,
            right_group,
            left_on="sample_datetime_local",
            right_on="weather_datetime_local",
            by="venue_id",
            direction=direction,
        )

        rename_map = {
            c: f"{c}{suffix}"
            for c in right_cols
            if c not in {"venue_id"}
        }
        merged = merged.rename(columns=rename_map)
        pieces.append(merged)

    return pd.concat(pieces, ignore_index=True)


def add_interpolated_smooth_vars(df: pd.DataFrame, smooth_vars: list[str]) -> pd.DataFrame:
    out = df.copy()

    before_time = pd.to_datetime(out["weather_datetime_local_before"], errors="coerce")
    after_time = pd.to_datetime(out["weather_datetime_local_after"], errors="coerce")
    sample_time = pd.to_datetime(out["sample_datetime_local"], errors="coerce")

    total_seconds = (after_time - before_time).dt.total_seconds()
    after_weight = (sample_time - before_time).dt.total_seconds() / total_seconds
    after_weight = after_weight.where(total_seconds != 0, 0)
    after_weight = after_weight.clip(lower=0, upper=1)

    out["weather_hour_before"] = before_time
    out["weather_hour_after"] = after_time

    exact_hour = before_time.notna() & after_time.notna() & (before_time == after_time)
    has_both = before_time.notna() & after_time.notna()
    out["weather_interp_method"] = "linear_between_hours"
    out.loc[exact_hour, "weather_interp_method"] = "exact_hour"
    out.loc[~has_both, "weather_interp_method"] = "weather_missing"

    for var in smooth_vars:
        b = f"{var}_before"
        a = f"{var}_after"
        if b not in out.columns or a not in out.columns:
            continue

        before_value = pd.to_numeric(out[b], errors="coerce")
        after_value = pd.to_numeric(out[a], errors="coerce")

        # Main case: interpolate between before and after.
        interpolated = before_value + (after_value - before_value) * after_weight

        # Fallbacks if one side is missing.
        interpolated = interpolated.where(~interpolated.isna(), before_value)
        interpolated = interpolated.where(~interpolated.isna(), after_value)

        out[var] = interpolated

    return out


def add_nearest_vars(df: pd.DataFrame, nearest_vars: list[str]) -> pd.DataFrame:
    out = df.copy()

    nearest_time = pd.to_datetime(out.get("weather_datetime_local_nearest"), errors="coerce")
    sample_time = pd.to_datetime(out["sample_datetime_local"], errors="coerce")
    out["weather_nearest_hour"] = nearest_time
    out["weather_minutes_from_nearest_hour"] = (
        (sample_time - nearest_time).dt.total_seconds().abs() / 60
    )

    for var in nearest_vars:
        col = f"{var}_nearest"
        if col in out.columns:
            out[var] = out[col]

    return out


def add_rain_bucket_vars(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach rain/precipitation as the hourly bucket ending at the next hourly timestamp.

    Open-Meteo hourly precipitation/rain values are best treated as hourly bucket values,
    not linearly interpolated values. For a 10:50 sample, the 11:00 bucket is the useful
    local-hour bucket. If no forward bucket exists, the previous bucket is used as fallback.
    """
    bucket_source_cols = []
    for final_col, candidates in RAIN_BUCKET_CANDIDATES.items():
        source_col = next((c for c in candidates if c in weather.columns), None)
        if source_col:
            bucket_source_cols.append(source_col)

    bucket_source_cols = sorted(set(bucket_source_cols))
    if not bucket_source_cols:
        df["precipitation_mm_hour_bucket"] = pd.NA
        df["rain_mm_hour_bucket"] = pd.NA
        df["rain_flag_hour_bucket"] = pd.NA
        df["weather_rain_bucket_time"] = pd.NaT
        return df

    # Use forward as the preferred bucket.
    forward = merge_weather_asof(
        timeline=df,
        weather=weather,
        weather_cols=bucket_source_cols,
        direction="forward",
        suffix="_rain_bucket",
    )

    # Use backward as fallback for the very end of a weather window.
    backward = merge_weather_asof(
        timeline=df,
        weather=weather,
        weather_cols=bucket_source_cols,
        direction="backward",
        suffix="_rain_bucket_fallback",
    )

    out = forward.copy()

    out["weather_rain_bucket_time"] = pd.to_datetime(
        out.get("weather_datetime_local_rain_bucket"),
        errors="coerce",
    )

    fallback_time = pd.to_datetime(
        backward.get("weather_datetime_local_rain_bucket_fallback"),
        errors="coerce",
    )
    out["weather_rain_bucket_time"] = out["weather_rain_bucket_time"].where(
        out["weather_rain_bucket_time"].notna(),
        fallback_time,
    )

    for final_col, candidates in RAIN_BUCKET_CANDIDATES.items():
        source_col = next((c for c in candidates if c in weather.columns), None)
        if not source_col:
            out[final_col] = pd.NA
            continue

        preferred_col = f"{source_col}_rain_bucket"
        fallback_col = f"{source_col}_rain_bucket_fallback"

        preferred = pd.to_numeric(out.get(preferred_col), errors="coerce")
        fallback = pd.to_numeric(backward.get(fallback_col), errors="coerce")
        out[final_col] = preferred.where(preferred.notna(), fallback)

    out["rain_flag_hour_bucket"] = (
        pd.to_numeric(out["precipitation_mm_hour_bucket"], errors="coerce").fillna(0) > 0
    ) | (
        pd.to_numeric(out["rain_mm_hour_bucket"], errors="coerce").fillna(0) > 0
    )

    return out



def remove_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate column names caused by staged merges.

    Pandas returns a DataFrame, not a Series, when selecting a duplicated column name.
    That breaks simple QA checks like joined["venue_id"].isna().sum().
    """
    return df.loc[:, ~df.columns.duplicated()].copy()

def drop_working_weather_columns(df: pd.DataFrame) -> pd.DataFrame:
    keep_drop_suffixes = (
        "_before",
        "_after",
        "_nearest",
        "_rain_bucket",
        "_rain_bucket_fallback",
    )

    protected = {
        "weather_hour_before",
        "weather_hour_after",
        "weather_nearest_hour",
        "weather_rain_bucket_time",
    }

    drop_cols = []
    for col in df.columns:
        if col in protected:
            continue
        if col.startswith("weather_datetime_local_"):
            drop_cols.append(col)
            continue
        if any(col.endswith(suffix) for suffix in keep_drop_suffixes):
            drop_cols.append(col)

    out = df.drop(columns=drop_cols, errors="ignore")
    return remove_duplicate_columns(out)


def build_joined_timeline(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dirs(paths)
    timeline, bridge, venue_master, weather = read_inputs(paths)

    timeline = prepare_timeline(timeline, bridge, venue_master)
    weather = prepare_weather(weather)

    smooth_vars = [v for v in SMOOTH_VARS if v in weather.columns]
    nearest_vars = [v for v in NEAREST_VARS if v in weather.columns]

    base_cols = list(timeline.columns)
    timeline = timeline.sort_values(["venue_id", "sample_datetime_local"]).reset_index(drop=True)

    joined = merge_weather_asof(
        timeline=timeline,
        weather=weather,
        weather_cols=smooth_vars,
        direction="backward",
        suffix="_before",
    )

    joined = merge_weather_asof(
        timeline=joined,
        weather=weather,
        weather_cols=smooth_vars,
        direction="forward",
        suffix="_after",
    )

    joined = add_interpolated_smooth_vars(joined, smooth_vars)

    joined = merge_weather_asof(
        timeline=joined,
        weather=weather,
        weather_cols=nearest_vars,
        direction="nearest",
        suffix="_nearest",
    )

    joined = add_nearest_vars(joined, nearest_vars)
    joined = add_rain_bucket_vars(joined, weather)
    joined = drop_working_weather_columns(joined)

    # Make sure key timeline columns still lead the output.
    added_cols = [c for c in joined.columns if c not in base_cols]
    preferred_added_order = [
        "venue_id",
        "ground_name",
        "venue_name_canonical",
        "venue_display_name",
        "city",
        "region",
        "country",
        "latitude",
        "longitude",
        "timezone",
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "apparent_temperature",
        "surface_pressure",
        "cloud_cover",
        "cloud_cover_low",
        "cloud_cover_mid",
        "cloud_cover_high",
        "wind_speed_10m",
        "wind_gusts_10m",
        "wind_direction_10m",
        "weather_code",
        "soil_temperature_0_to_7cm",
        "soil_moisture_0_to_7cm",
        "vapour_pressure_deficit",
        "precipitation_mm_hour_bucket",
        "rain_mm_hour_bucket",
        "rain_flag_hour_bucket",
        "weather_hour_before",
        "weather_hour_after",
        "weather_nearest_hour",
        "weather_rain_bucket_time",
        "weather_minutes_from_nearest_hour",
        "weather_interp_method",
    ]

    ordered_added = [c for c in preferred_added_order if c in joined.columns]
    remaining_added = [c for c in added_cols if c not in ordered_added]
    output_cols = base_cols + ordered_added + remaining_added
    # De-duplicate output column list while preserving order.
    output_cols = list(dict.fromkeys(output_cols))
    joined = joined.loc[:, ~joined.columns.duplicated()]
    joined = joined[output_cols]

    joined = remove_duplicate_columns(joined)
    joined = round_output_columns(joined)
    joined = joined.sort_values(["match_gid_short", "innings_number", "sample_order"]).reset_index(drop=True)

    qa = build_qa(joined, timeline, weather, smooth_vars, nearest_vars)

    joined.to_csv(paths.output_csv, index=False)
    qa.to_csv(paths.qa_csv, index=False)

    return joined, qa



def round_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Round weather output fields for practical CSV / Power BI use.

    This is presentation rounding on the exported weather timeline. It avoids
    ugly floating-point interpolation artefacts like 21.033333333333333.
    """
    out = df.copy()

    decimals = {
        # Temperatures / comfort
        "temperature_2m": 1,
        "apparent_temperature": 1,
        "dew_point_2m": 1,
        "soil_temperature_0_to_7cm": 1,

        # Percent / cloud / wind / pressure
        "relative_humidity_2m": 1,
        "cloud_cover": 1,
        "cloud_cover_low": 1,
        "cloud_cover_mid": 1,
        "cloud_cover_high": 1,
        "wind_speed_10m": 1,
        "wind_gusts_10m": 1,
        "surface_pressure": 1,

        # Rain buckets
        "precipitation_mm_hour_bucket": 2,
        "rain_mm_hour_bucket": 2,

        # Soil / atmospheric moisture
        "soil_moisture_0_to_7cm": 3,
        "vapour_pressure_deficit": 2,

        # Coordinates
        "latitude": 5,
        "longitude": 5,

        # Helper metric
        "weather_minutes_from_nearest_hour": 0,
    }

    for col, places in decimals.items():
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(places)

    # Keep categorical/code-like fields clean.
    for col in ["weather_code", "wind_direction_10m"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(0).astype("Int64")

    return out

def build_qa(
    joined: pd.DataFrame,
    timeline: pd.DataFrame,
    weather: pd.DataFrame,
    smooth_vars: list[str],
    nearest_vars: list[str],
) -> pd.DataFrame:
    joined = remove_duplicate_columns(joined)
    rows = []

    rows.append({"check_name": "timeline_rows_input", "check_value": len(timeline), "notes": ""})
    rows.append({"check_name": "timeline_rows_output", "check_value": len(joined), "notes": ""})
    rows.append({"check_name": "weather_hourly_rows_input", "check_value": len(weather), "notes": ""})
    rows.append({"check_name": "unique_matches_output", "check_value": joined["match_gid"].nunique(), "notes": ""})
    rows.append({"check_name": "unique_venues_output", "check_value": joined["venue_id"].nunique(dropna=True), "notes": ""})
    rows.append({"check_name": "missing_venue_id_rows", "check_value": int(joined["venue_id"].isna().sum()), "notes": ""})
    rows.append({"check_name": "weather_missing_rows", "check_value": int((joined["weather_interp_method"] == "weather_missing").sum()), "notes": ""})
    rows.append({"check_name": "smooth_variables_interpolated", "check_value": len(smooth_vars), "notes": ",".join(smooth_vars)})
    rows.append({"check_name": "nearest_variables_attached", "check_value": len(nearest_vars), "notes": ",".join(nearest_vars)})

    if "rain_flag_hour_bucket" in joined.columns:
        rows.append({
            "check_name": "timeline_rows_with_rain_bucket_flag_true",
            "check_value": int(joined["rain_flag_hour_bucket"].fillna(False).sum()),
            "notes": "",
        })

    if "weather_minutes_from_nearest_hour" in joined.columns:
        rows.append({
            "check_name": "max_minutes_from_nearest_hour",
            "check_value": float(pd.to_numeric(joined["weather_minutes_from_nearest_hour"], errors="coerce").max()),
            "notes": "Should usually be <= 30 for hourly weather.",
        })

    # Per-venue quick row count is useful in the QA file without making the main table messy.
    by_venue = (
        joined.groupby("venue_id", dropna=False)
        .size()
        .reset_index(name="timeline_rows")
        .sort_values("venue_id")
    )
    for _, row in by_venue.iterrows():
        rows.append({
            "check_name": f"timeline_rows_for_venue::{row['venue_id']}",
            "check_value": int(row["timeline_rows"]),
            "notes": "",
        })

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="hbj_shield_202526")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    args = parser.parse_args()

    paths = Paths(root=Path(args.root), dataset=args.dataset)

    joined, qa = build_joined_timeline(paths)

    print(f"Wrote joined timeline: {paths.output_csv}")
    print(f"Wrote QA:              {paths.qa_csv}")
    print(f"Rows written:          {len(joined)}")
    print(f"Matches:               {joined['match_gid'].nunique()}")
    print(f"Venues:                {joined['venue_id'].nunique(dropna=True)}")

    weather_missing = int((joined["weather_interp_method"] == "weather_missing").sum())
    print(f"Weather missing rows:  {weather_missing}")

    if "rain_flag_hour_bucket" in joined.columns:
        rain_rows = int(joined["rain_flag_hour_bucket"].fillna(False).sum())
        print(f"Rows with rain bucket: {rain_rows}")


if __name__ == "__main__":
    main()
