r"""
Build cricket/weather analysis summaries from joined timeline weather.

Inputs:
  data\processed\nzc\<dataset>\06_weather\<dataset>_weather_joined_timeline_v01.csv
  data\processed\nzc\<dataset>\06_weather\<dataset>_match_weather_context_v01.csv

Outputs:
  data\processed\nzc\<dataset>\07_analysis\<dataset>_innings_weather_summary_v01.csv
  data\processed\nzc\<dataset>\07_analysis\<dataset>_match_weather_summary_v01.csv
  data\processed\nzc\<dataset>\07_analysis\<dataset>_weather_analysis_qa_v01.csv

Purpose:
  Keep Power BI simple. This script creates analysis-ready flags and
  innings/match summaries from the lower-level weather timeline.

Example:
  cd /d "D:\Docs\NZC extracts"
  py scripts\nzc_build_weather_analysis_flags.py hbj_shield_202526
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_ROOT = Path(r"D:\Docs\NZC extracts")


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
    def weather_dir(self) -> Path:
        return self.processed_dataset / "06_weather"

    @property
    def analysis_dir(self) -> Path:
        return self.processed_dataset / "07_analysis"

    @property
    def joined_timeline_csv(self) -> Path:
        return self.weather_dir / f"{self.dataset}_weather_joined_timeline_v01.csv"

    @property
    def match_context_csv(self) -> Path:
        return self.weather_dir / f"{self.dataset}_match_weather_context_v01.csv"

    @property
    def innings_summary_csv(self) -> Path:
        return self.analysis_dir / f"{self.dataset}_innings_weather_summary_v01.csv"

    @property
    def match_summary_csv(self) -> Path:
        return self.analysis_dir / f"{self.dataset}_match_weather_summary_v01.csv"

    @property
    def qa_csv(self) -> Path:
        return self.analysis_dir / f"{self.dataset}_weather_analysis_qa_v01.csv"


def first_existing(paths: Iterable[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("None of these paths exist:\n" + "\n".join(str(p) for p in paths))


def read_inputs(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    joined_path = first_existing([
        paths.joined_timeline_csv,
        paths.processed_flat / f"{paths.dataset}_weather_joined_timeline_v01.csv",
    ])

    context_path = first_existing([
        paths.match_context_csv,
        paths.processed_flat / f"{paths.dataset}_match_weather_context_v01.csv",
    ])

    timeline = pd.read_csv(joined_path)
    context = pd.read_csv(context_path)

    required_timeline = {"match_gid", "match_gid_short", "innings_number", "sample_datetime_local"}
    missing = required_timeline - set(timeline.columns)
    if missing:
        raise ValueError(f"Joined timeline missing columns: {sorted(missing)}")

    if "match_gid" not in context.columns:
        raise ValueError("Match weather context missing column: match_gid")

    print(f"Joined timeline input: {joined_path}")
    print(f"Match context input:   {context_path}")

    return timeline, context


def to_num(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def value_at_first_valid(group: pd.DataFrame, col: str):
    if col not in group.columns:
        return pd.NA
    s = group[col].dropna()
    return pd.NA if s.empty else s.iloc[0]


def value_at_last_valid(group: pd.DataFrame, col: str):
    if col not in group.columns:
        return pd.NA
    s = group[col].dropna()
    return pd.NA if s.empty else s.iloc[-1]


def classify_innings_weather(row: pd.Series) -> str:
    rain = bool(row.get("api_rain_signal_during_innings", False))
    cloud_avg = row.get("avg_cloud_cover")
    humidity_avg = row.get("avg_relative_humidity_2m")
    wind_avg = row.get("avg_wind_speed_10m")

    cloud_avg = 0 if pd.isna(cloud_avg) else cloud_avg
    humidity_avg = 0 if pd.isna(humidity_avg) else humidity_avg
    wind_avg = 0 if pd.isna(wind_avg) else wind_avg

    if rain:
        return "api_rain_signal"
    if cloud_avg >= 75 and humidity_avg >= 75:
        return "humid_overcast"
    if cloud_avg >= 70:
        return "overcast"
    if humidity_avg >= 80:
        return "humid"
    if wind_avg >= 25:
        return "windy"
    if cloud_avg <= 25:
        return "clear"
    return "mixed"


def classify_change(diff, threshold: float, positive_label: str, negative_label: str) -> str:
    if diff is None or pd.isna(diff):
        return "unknown"
    if diff >= threshold:
        return positive_label
    if diff <= -threshold:
        return negative_label
    return "similar"


def build_innings_summary(timeline: pd.DataFrame) -> pd.DataFrame:
    df = timeline.copy()
    df["sample_datetime_local"] = pd.to_datetime(df["sample_datetime_local"], errors="coerce")

    numeric_cols = [
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "apparent_temperature",
        "surface_pressure",
        "cloud_cover",
        "wind_speed_10m",
        "wind_gusts_10m",
        "precipitation_mm_hour_bucket",
        "rain_mm_hour_bucket",
        "soil_temperature_0_to_7cm",
        "soil_moisture_0_to_7cm",
        "vapour_pressure_deficit",
        "estimated_balls_float",
        "estimated_balls_completed",
        "known_legal_balls",
    ]
    df = to_num(df, numeric_cols)

    if "rain_flag_hour_bucket" in df.columns:
        df["rain_flag_hour_bucket"] = df["rain_flag_hour_bucket"].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        df["rain_flag_hour_bucket"] = False

    group_cols = ["match_gid", "match_gid_short", "innings_number"]

    rows = []
    for keys, g in df.sort_values("sample_datetime_local").groupby(group_cols, dropna=False):
        match_gid, match_gid_short, innings_number = keys

        row = {
            "match_gid": match_gid,
            "match_gid_short": match_gid_short,
            "innings_number": innings_number,
            "sample_count": len(g),
            "innings_start_time": g["sample_datetime_local"].min(),
            "innings_end_time": g["sample_datetime_local"].max(),
            "venue_id": value_at_first_valid(g, "venue_id"),
            "ground_name": value_at_first_valid(g, "ground_name"),
            "venue_name_canonical": value_at_first_valid(g, "venue_name_canonical"),
            "city": value_at_first_valid(g, "city"),
            "region": value_at_first_valid(g, "region"),
        }

        for col in ["estimated_over_ball", "estimated_balls_completed", "known_over_ball", "known_legal_balls"]:
            row[f"start_{col}"] = value_at_first_valid(g, col)
            row[f"end_{col}"] = value_at_last_valid(g, col)

        weather_vars = [
            "temperature_2m",
            "relative_humidity_2m",
            "dew_point_2m",
            "apparent_temperature",
            "surface_pressure",
            "cloud_cover",
            "wind_speed_10m",
            "wind_gusts_10m",
            "soil_temperature_0_to_7cm",
            "soil_moisture_0_to_7cm",
            "vapour_pressure_deficit",
        ]

        for var in weather_vars:
            if var in g.columns:
                row[f"start_{var}"] = value_at_first_valid(g, var)
                row[f"end_{var}"] = value_at_last_valid(g, var)
                row[f"avg_{var}"] = g[var].mean()
                row[f"min_{var}"] = g[var].min()
                row[f"max_{var}"] = g[var].max()
                row[f"change_{var}"] = (
                    row[f"end_{var}"] - row[f"start_{var}"]
                    if pd.notna(row[f"start_{var}"]) and pd.notna(row[f"end_{var}"])
                    else pd.NA
                )

        # API rain signal means Open-Meteo rain/precip appeared in a sampled hourly bucket.
        # It does not mean rain stopped play.
        row["rain_sample_count"] = int(g["rain_flag_hour_bucket"].sum())
        row["api_rain_signal_during_innings"] = row["rain_sample_count"] > 0

        if "precipitation_mm_hour_bucket" in g.columns:
            row["sum_precipitation_mm_hour_buckets"] = g["precipitation_mm_hour_bucket"].fillna(0).sum()
            row["max_precipitation_mm_hour_bucket"] = g["precipitation_mm_hour_bucket"].max()

        if "rain_mm_hour_bucket" in g.columns:
            row["sum_rain_mm_hour_buckets"] = g["rain_mm_hour_bucket"].fillna(0).sum()
            row["max_rain_mm_hour_bucket"] = g["rain_mm_hour_bucket"].max()

        row["temp_shift_label"] = classify_change(row.get("change_temperature_2m"), 2.0, "warmer_late", "cooler_late")
        row["humidity_shift_label"] = classify_change(row.get("change_relative_humidity_2m"), 10.0, "more_humid_late", "less_humid_late")
        row["cloud_shift_label"] = classify_change(row.get("change_cloud_cover"), 20.0, "cloudier_late", "clearer_late")
        row["innings_weather_label"] = classify_innings_weather(pd.Series({
            "api_rain_signal_during_innings": row["api_rain_signal_during_innings"],
            "avg_cloud_cover": row.get("avg_cloud_cover"),
            "avg_relative_humidity_2m": row.get("avg_relative_humidity_2m"),
            "avg_wind_speed_10m": row.get("avg_wind_speed_10m"),
        }))

        rows.append(row)

    out = pd.DataFrame(rows)
    out = round_summary_columns(out)
    return out.sort_values(["match_gid_short", "innings_number"]).reset_index(drop=True)


def build_match_summary(innings: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for match_gid, g in innings.groupby("match_gid", dropna=False):
        g = g.sort_values("innings_number")
        first = g[g["innings_number"] == 1]
        second = g[g["innings_number"] == 2]

        one = first.iloc[0] if len(first) else pd.Series(dtype="object")
        two = second.iloc[0] if len(second) else pd.Series(dtype="object")

        row = {
            "match_gid": match_gid,
            "match_gid_short": value_at_first_valid(g, "match_gid_short"),
            "venue_id": value_at_first_valid(g, "venue_id"),
            "ground_name": value_at_first_valid(g, "ground_name"),
            "venue_name_canonical": value_at_first_valid(g, "venue_name_canonical"),
            "city": value_at_first_valid(g, "city"),
            "region": value_at_first_valid(g, "region"),
            "innings_count_in_summary": len(g),
        }

        compare_vars = [
            "avg_temperature_2m",
            "avg_relative_humidity_2m",
            "avg_dew_point_2m",
            "avg_apparent_temperature",
            "avg_surface_pressure",
            "avg_cloud_cover",
            "avg_wind_speed_10m",
            "avg_soil_moisture_0_to_7cm",
            "rain_sample_count",
        ]

        for var in compare_vars:
            row[f"innings1_{var}"] = one.get(var, pd.NA)
            row[f"innings2_{var}"] = two.get(var, pd.NA)
            if pd.notna(row[f"innings1_{var}"]) and pd.notna(row[f"innings2_{var}"]):
                row[f"diff_2nd_minus_1st_{var}"] = row[f"innings2_{var}"] - row[f"innings1_{var}"]
            else:
                row[f"diff_2nd_minus_1st_{var}"] = pd.NA

        row["api_rain_signal_in_first_innings"] = bool(one.get("api_rain_signal_during_innings", False)) if len(first) else pd.NA
        row["api_rain_signal_in_second_innings"] = bool(two.get("api_rain_signal_during_innings", False)) if len(second) else pd.NA
        row["api_rain_signal_in_match_timeline"] = bool(
            (row["api_rain_signal_in_first_innings"] is True) or (row["api_rain_signal_in_second_innings"] is True)
        )

        row["temperature_between_innings_label"] = classify_change(
            row.get("diff_2nd_minus_1st_avg_temperature_2m"),
            2.0,
            "second_innings_warmer",
            "second_innings_cooler",
        )
        row["humidity_between_innings_label"] = classify_change(
            row.get("diff_2nd_minus_1st_avg_relative_humidity_2m"),
            10.0,
            "second_innings_more_humid",
            "second_innings_less_humid",
        )
        row["cloud_between_innings_label"] = classify_change(
            row.get("diff_2nd_minus_1st_avg_cloud_cover"),
            20.0,
            "second_innings_cloudier",
            "second_innings_clearer",
        )

        change_labels = [
            row["temperature_between_innings_label"],
            row["humidity_between_innings_label"],
            row["cloud_between_innings_label"],
        ]
        row["conditions_changed_between_innings"] = any(label not in ["similar", "unknown"] for label in change_labels)

        rows.append(row)

    summary = pd.DataFrame(rows)

    context_cols_to_keep = [
        "match_gid",
        "rain_mm_prev_24h",
        "rain_mm_prev_48h",
        "rain_mm_prev_72h",
        "rain_mm_prev_96h",
        "rain_mm_prev_7d",
        "precip_mm_prev_24h",
        "precip_mm_prev_48h",
        "precip_mm_prev_72h",
        "hours_since_last_rain",
        "antecedent_wetness_risk",
    ]
    context_cols_to_keep = [c for c in context_cols_to_keep if c in context.columns]

    summary = summary.merge(context[context_cols_to_keep].drop_duplicates("match_gid"), on="match_gid", how="left")
    summary = round_summary_columns(summary)

    return summary.sort_values(["match_gid_short"]).reset_index(drop=True)


def round_summary_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in out.columns:
        if col.startswith(("avg_", "min_", "max_", "start_", "end_", "change_", "diff_2nd_minus_1st_")):
            if any(token in col for token in ["temperature", "humidity", "dew_point", "apparent", "pressure", "cloud", "wind", "gusts"]):
                out[col] = pd.to_numeric(out[col], errors="coerce").round(1)
            elif "soil_moisture" in col:
                out[col] = pd.to_numeric(out[col], errors="coerce").round(3)
            elif "vapour_pressure_deficit" in col:
                out[col] = pd.to_numeric(out[col], errors="coerce").round(2)

        if any(token in col for token in ["rain_mm", "precip", "precipitation"]):
            out[col] = pd.to_numeric(out[col], errors="coerce").round(2)

    return out


def build_qa(timeline: pd.DataFrame, context: pd.DataFrame, innings: pd.DataFrame, match_summary: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"check_name": "joined_timeline_rows", "check_value": len(timeline), "notes": ""},
        {"check_name": "match_context_rows", "check_value": len(context), "notes": ""},
        {"check_name": "innings_summary_rows", "check_value": len(innings), "notes": ""},
        {"check_name": "match_summary_rows", "check_value": len(match_summary), "notes": ""},
        {"check_name": "unique_matches_timeline", "check_value": timeline["match_gid"].nunique(), "notes": ""},
        {"check_name": "unique_matches_summary", "check_value": match_summary["match_gid"].nunique(), "notes": ""},
        {"check_name": "matches_with_two_innings_summary_rows", "check_value": int((match_summary["innings_count_in_summary"] == 2).sum()), "notes": ""},
        {"check_name": "matches_with_one_innings_summary_row", "check_value": int((match_summary["innings_count_in_summary"] == 1).sum()), "notes": ""},
    ]

    if "api_rain_signal_during_innings" in innings.columns:
        rows.append({
            "check_name": "innings_with_api_rain_signal_during_timeline",
            "check_value": int(innings["api_rain_signal_during_innings"].fillna(False).sum()),
            "notes": "",
        })

    if "api_rain_signal_in_match_timeline" in match_summary.columns:
        rows.append({
            "check_name": "matches_with_api_rain_signal_during_timeline",
            "check_value": int(match_summary["api_rain_signal_in_match_timeline"].fillna(False).sum()),
            "notes": "",
        })

    if "conditions_changed_between_innings" in match_summary.columns:
        rows.append({
            "check_name": "matches_with_conditions_changed_between_innings",
            "check_value": int(match_summary["conditions_changed_between_innings"].fillna(False).sum()),
            "notes": "Uses practical thresholds: temp 2C, humidity 10pp, cloud 20pp.",
        })

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="hbj_shield_202526")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    args = parser.parse_args()

    paths = Paths(root=Path(args.root), dataset=args.dataset)
    paths.analysis_dir.mkdir(parents=True, exist_ok=True)

    timeline, context = read_inputs(paths)

    innings = build_innings_summary(timeline)
    match_summary = build_match_summary(innings, context)
    qa = build_qa(timeline, context, innings, match_summary)

    innings.to_csv(paths.innings_summary_csv, index=False)
    match_summary.to_csv(paths.match_summary_csv, index=False)
    qa.to_csv(paths.qa_csv, index=False)

    print(f"Wrote innings summary: {paths.innings_summary_csv}")
    print(f"Wrote match summary:   {paths.match_summary_csv}")
    print(f"Wrote QA:              {paths.qa_csv}")
    print(f"Innings rows:          {len(innings)}")
    print(f"Match rows:            {len(match_summary)}")
    print(f"QA rows:               {len(qa)}")

    if "api_rain_signal_in_match_timeline" in match_summary.columns:
        print(f"Matches with API rain signal: {int(match_summary['api_rain_signal_in_match_timeline'].fillna(False).sum())}")

    if "conditions_changed_between_innings" in match_summary.columns:
        print(f"Changed-condition matches:     {int(match_summary['conditions_changed_between_innings'].fillna(False).sum())}")


if __name__ == "__main__":
    main()
