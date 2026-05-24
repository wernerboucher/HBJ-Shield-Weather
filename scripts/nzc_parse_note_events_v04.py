from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None


BASE_DIR = Path(r"D:\Docs\NZC extracts")
PROCESSED_DIR = BASE_DIR / "data" / "processed" / "nzc"

DEFAULT_DATASET = "hbj_shield_202526"
DEFAULT_TIMEZONE = "Pacific/Auckland"

TIME_RE = r"(\d{1,2}:\d{2})"

SCORE_CONTEXT_RE = re.compile(
    r"(?P<team>.+?)\s+-\s+"
    r"(?P<runs>\d{1,3})/(?P<wickets>\d{1,2})\s+in\s+"
    r"(?P<over_ball>\d{1,2}\.\d)\s+overs",
    flags=re.I,
)

TEAM_CONTEXT_EVENT_TYPES = {
    "team_score_milestone",
    "drinks",
    "innings_break",
    "rain",
    "injury_check",
    "lunch",
    "stumps",
    "innings_end_marker",
    "end_of_match",
    "in_play",
}


def over_ball_to_balls(over_ball: str | None) -> int | None:
    if not over_ball:
        return None

    over_ball = str(over_ball).strip()

    if "." not in over_ball:
        return int(over_ball) * 6

    over_str, ball_str = over_ball.split(".", 1)
    overs = int(over_str)
    balls = int(ball_str)

    # This normalises source quirks like 15.6 -> 16.0.
    return overs * 6 + balls


def balls_to_over_ball(total_balls: int | None) -> str | None:
    if total_balls is None:
        return None

    overs = total_balls // 6
    balls = total_balls % 6
    return f"{overs}.{balls}"


def time_to_minutes(hhmm: str | None) -> int | None:
    if not hhmm:
        return None

    hour, minute = hhmm.split(":")
    return int(hour) * 60 + int(minute)


def combine_local_time(match_date: datetime, hhmm: str | None) -> datetime | None:
    mins = time_to_minutes(hhmm)

    if mins is None:
        return None

    hour = mins // 60
    minute = mins % 60

    return match_date.replace(hour=hour, minute=minute, second=0, microsecond=0)


def dt_to_text(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.strftime("%Y-%m-%d %H:%M:%S")


def load_json(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_matches_csv(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        print(f"WARNING: matches CSV not found: {path}")
        return {}

    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    return {row["match_gid"]: row for row in rows if row.get("match_gid")}


def parse_start_datetime_utc(value: str | None) -> datetime | None:
    if not value:
        return None

    value = value.strip()

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    return None


def utc_to_local(value: datetime | None, timezone_name: str) -> datetime | None:
    if value is None:
        return None

    if ZoneInfo is None:
        # NZ summer fallback for this season window.
        return (value + timedelta(hours=13)).replace(tzinfo=None)

    return value.astimezone(ZoneInfo(timezone_name)).replace(tzinfo=None)


def blank_event(match: dict[str, Any], event_order: int | None, raw_note: str) -> dict[str, Any]:
    sort_order = float(event_order) if event_order is not None else None

    return {
        "dataset": match.get("dataset"),
        "match_gid": match.get("match_gid"),
        "match_gid_short": match.get("match_gid_short"),
        "match_url": match.get("match_url"),

        "sort_order": sort_order,
        "event_order": event_order,
        "event_source": "note" if event_order is not None else "synthetic",
        "raw_note": raw_note,

        "event_type_raw": "generic_note",
        "event_type": "generic_note",
        "innings_number": None,
        "match_phase": None,

        "event_start_time": None,
        "event_end_time": None,
        "event_start_datetime_local": None,
        "event_end_datetime_local": None,
        "event_time_local": None,
        "event_time_source": None,

        "team_context": None,
        "score_runs": None,
        "score_wickets": None,

        "over_ball_raw": None,
        "over_ball": None,
        "legal_balls": None,

        "powerplay_number": None,
        "powerplay_start_over": None,
        "powerplay_end_over": None,
        "powerplay_start_balls": None,
        "powerplay_end_balls": None,
        "powerplay_runs": None,
        "powerplay_wickets": None,

        "toss_winner": None,
        "toss_decision": None,

        "milestone_runs": None,
        "milestone_minutes": None,
        "milestone_balls": None,

        "partnership_wicket": None,
        "partnership_runs": None,
        "partnership_balls": None,

        "bowler_name": None,
        "bowler_wickets": None,
        "bowling_figures": None,

        "is_interruption": False,
        "is_weather_event": False,
        "is_decision_window": False,
        "is_timing_anchor": False,

        "is_synthetic_anchor": False,
        "include_in_visible_timeline": True,
        "include_in_anchor_table": False,

        "innings_timing_confidence": None,
        "match_timing_confidence": None,

        "needs_review": False,
        "review_reason": None,

        "notes_parser_version": "0.4",
    }


def normalise_event_type(event: dict[str, Any]) -> None:
    """
    v0.4 keeps the source event label separately from the modelling label.

    The main known source-label problem is:
      Stumps (...) in a limited-overs match

    This is not Test-match stumps. Treat it as an innings-end marker, but keep
    the raw label and force a review flag so it remains visible in QA.
    """
    current_type = event.get("event_type") or "generic_note"
    raw_type = event.get("event_type_raw") or current_type

    if raw_type == "generic_note" and current_type != "generic_note":
        raw_type = current_type

    event["event_type_raw"] = raw_type

    if raw_type == "stumps" or current_type == "stumps":
        event["event_type_raw"] = "stumps"
        event["event_type"] = "innings_end_marker"
        event["needs_review"] = True

        reason = event.get("review_reason")
        stumps_reason = "source_label_stumps_in_limited_overs_match"

        if reason and stumps_reason not in reason:
            event["review_reason"] = f"{reason}|{stumps_reason}"
        else:
            event["review_reason"] = stumps_reason



def set_flags(event: dict[str, Any]) -> None:
    normalise_event_type(event)
    event_type = event["event_type"]

    event["is_interruption"] = event_type in {
        "innings_start",
        "drinks",
        "innings_break",
        "rain",
        "umpire_inspection",
        "lunch",
        "stumps",
        "innings_end_marker",
        "injury_check",
        "play_resume",
        "play_start",
    }

    event["is_weather_event"] = event_type in {
        "rain",
        "weather",
        "bad_light",
    }

    event["is_decision_window"] = event_type in {
        "toss",
        "innings_start",
        "drinks",
        "innings_break",
        "rain",
        "umpire_inspection",
        "lunch",
        "play_resume",
        "play_start",
    }

    event["is_timing_anchor"] = event_type in {
        "innings_start",
        "play_start",
        "play_resume",
        "drinks",
        "innings_break",
        "rain",
        "umpire_inspection",
        "lunch",
        "stumps",
        "innings_end_marker",
        "end_of_match",
        "in_play",
        "injury_check",
        "team_score_milestone",
    }


def clean_score_context_text(note: str) -> str:
    """
    Extract the score context after the event time block.

    Correct:
      Drinks (11:33 to 11:34): Northern Districts Women - 61/5 in 14.3 overs

    Wrong old behaviour:
      split at the colon inside 11:33
    """
    if "):" in note:
        return note.split("):", 1)[1].strip()

    # Single-time format:
    # End of match (17:09): Team - 145/10 in 44.1 overs
    m = re.search(r"\(\d{1,2}:\d{2}\):\s*(.*)$", note)
    if m:
        return m.group(1).strip()

    return note.strip()


def apply_score_context(event: dict[str, Any], note: str) -> None:
    text = clean_score_context_text(note)
    m = SCORE_CONTEXT_RE.search(text)

    if not m:
        return

    over_raw = m.group("over_ball")
    legal_balls = over_ball_to_balls(over_raw)

    event["team_context"] = m.group("team").strip()
    event["score_runs"] = int(m.group("runs"))
    event["score_wickets"] = int(m.group("wickets"))
    event["over_ball_raw"] = over_raw
    event["legal_balls"] = legal_balls
    event["over_ball"] = balls_to_over_ball(legal_balls)


def parse_note(match: dict[str, Any], raw_note: str, event_order: int) -> dict[str, Any]:
    note = raw_note.strip()
    event = blank_event(match, event_order, note)

    # Toss
    m = re.match(r"(.+?) wins the toss and elects to (bat|bowl|field)$", note, flags=re.I)
    if m:
        event["event_type"] = "toss"
        event["toss_winner"] = m.group(1).strip()
        event["toss_decision"] = m.group(2).lower()
        event["team_context"] = event["toss_winner"]
        set_flags(event)
        return event

    # Toss scheduled
    m = re.match(r"Toss to occur at " + TIME_RE + r"$", note, flags=re.I)
    if m:
        event["event_type"] = "toss_scheduled"
        event["event_start_time"] = m.group(1)
        set_flags(event)
        return event

    # Play start / resume
    m = re.match(r"Play to start at " + TIME_RE + r"$", note, flags=re.I)
    if m:
        event["event_type"] = "play_start"
        event["event_start_time"] = m.group(1)
        set_flags(event)
        return event

    m = re.match(r"Play to resume at " + TIME_RE + r"$", note, flags=re.I)
    if m:
        event["event_type"] = "play_resume"
        event["event_start_time"] = m.group(1)
        set_flags(event)
        return event

    # Range events with score context
    range_patterns = [
        ("drinks", r"Drinks\s*\(" + TIME_RE + r"\s+to\s+" + TIME_RE + r"\)"),
        ("innings_break", r"Innings break\s*\(" + TIME_RE + r"\s+to\s+" + TIME_RE + r"\)"),
        ("rain", r"Rain\s*\(" + TIME_RE + r"\s+to\s+" + TIME_RE + r"\)"),
        ("injury_check", r"Injury / concussion check\s*\(" + TIME_RE + r"\s+to\s+" + TIME_RE + r"\)"),
        ("in_play", r"In play\s*\(" + TIME_RE + r"\s+to\s+" + TIME_RE + r"\)"),
    ]

    for event_type, pattern in range_patterns:
        m = re.match(pattern, note, flags=re.I)
        if m:
            event["event_type"] = event_type
            event["event_start_time"] = m.group(1)
            event["event_end_time"] = m.group(2)
            apply_score_context(event, note)
            set_flags(event)
            return event

    # Single-time events with optional score context
    single_patterns = [
        ("innings_break", r"Innings break\s*\(" + TIME_RE + r"\)"),
        ("rain", r"Rain\s*\(" + TIME_RE + r"\)"),
        ("lunch", r"Lunch\s*\(" + TIME_RE + r"\)"),
        ("stumps", r"Stumps\s*\(" + TIME_RE + r"\)"),
        ("end_of_match", r"End of match\s*\(" + TIME_RE + r"\)"),
    ]

    for event_type, pattern in single_patterns:
        m = re.match(pattern, note, flags=re.I)
        if m:
            event["event_type"] = event_type
            event["event_start_time"] = m.group(1)
            apply_score_context(event, note)
            set_flags(event)
            return event

    # Umpire inspection
    m = re.match(r"Umpire Inspection at " + TIME_RE + r"$", note, flags=re.I)
    if m:
        event["event_type"] = "umpire_inspection"
        event["event_start_time"] = m.group(1)
        set_flags(event)
        return event

    # Powerplay
    m = re.match(
        r"Powerplay\s+(?P<num>\d+):\s+Overs\s+"
        r"(?P<start>\d+)\s+-\s+(?P<end>\d+),\s+"
        r"(?P<runs>\d+)\s+runs,\s+(?P<wickets>\d+)\s+wickets",
        note,
        flags=re.I,
    )
    if m:
        start_over = int(m.group("start"))
        end_over = int(m.group("end"))

        event["event_type"] = "powerplay"
        event["powerplay_number"] = int(m.group("num"))
        event["powerplay_start_over"] = start_over
        event["powerplay_end_over"] = end_over
        event["powerplay_start_balls"] = (start_over - 1) * 6
        event["powerplay_end_balls"] = end_over * 6
        event["powerplay_runs"] = int(m.group("runs"))
        event["powerplay_wickets"] = int(m.group("wickets"))
        set_flags(event)
        return event

    # Team score milestone
    m = re.match(
        r"(?P<team>.+?):\s+"
        r"(?P<runs>50|100|150|200|250|300|350)\s+runs in\s+"
        r"(?P<over_ball>\d{1,2}\.\d)\s+overs,\s+"
        r"(?P<minutes>\d+)\s+minutes",
        note,
        flags=re.I,
    )
    if m:
        over_raw = m.group("over_ball")
        legal_balls = over_ball_to_balls(over_raw)

        event["event_type"] = "team_score_milestone"
        event["team_context"] = m.group("team").strip()
        event["milestone_runs"] = int(m.group("runs"))
        event["milestone_minutes"] = int(m.group("minutes"))
        event["over_ball_raw"] = over_raw
        event["legal_balls"] = legal_balls
        event["over_ball"] = balls_to_over_ball(legal_balls)
        set_flags(event)
        return event

    # Partnership
    m = re.match(
        r"Partnership:\s+"
        r"(?P<runs>\d+)\s+runs for\s+"
        r"(?P<wicket>\d+(?:st|nd|rd|th))\s+wicket in\s+"
        r"(?P<balls>\d+)\s+balls",
        note,
        flags=re.I,
    )
    if m:
        event["event_type"] = "partnership"
        event["partnership_runs"] = int(m.group("runs"))
        event["partnership_wicket"] = m.group("wicket")
        event["partnership_balls"] = int(m.group("balls"))
        set_flags(event)
        return event

    # Individual score milestone. Do not use this for innings assignment.
    m = re.match(
        r"(?P<player>.+?):\s+"
        r"(?P<runs>50|51|52|53|100|101|102|139)\s+in\s+"
        r"(?P<balls>\d+)\s+balls,\s+"
        r"(?P<minutes>\d+)\s+minutes",
        note,
        flags=re.I,
    )
    if m:
        event["event_type"] = "individual_score_milestone"
        event["team_context"] = m.group("player").strip()
        event["milestone_runs"] = int(m.group("runs"))
        event["milestone_balls"] = int(m.group("balls"))
        event["milestone_minutes"] = int(m.group("minutes"))
        set_flags(event)
        return event

    # Bowler milestone
    m = re.match(
        r"(?P<bowler>.+?):\s+"
        r"(?P<wickets>3|4|5)\s+wickets\s+"
        r"\((?P<figures>[^)]+)\)",
        note,
        flags=re.I,
    )
    if m:
        event["event_type"] = "bowler_milestone"
        event["bowler_name"] = m.group("bowler").strip()
        event["bowler_wickets"] = int(m.group("wickets"))
        event["bowling_figures"] = m.group("figures").strip()
        set_flags(event)
        return event

    event["needs_review"] = True
    event["review_reason"] = "generic_note_unclassified"
    set_flags(event)
    return event


def team_context_can_drive_innings(event: dict[str, Any]) -> bool:
    return (
        event["event_type"] in TEAM_CONTEXT_EVENT_TYPES
        and bool(event.get("team_context"))
    )


def find_first_batting_team(events: list[dict[str, Any]], innings_break_order: int | None) -> str | None:
    for event in events:
        if not team_context_can_drive_innings(event):
            continue

        order = event.get("event_order")

        if innings_break_order is not None and order is not None and order > innings_break_order:
            continue

        return event["team_context"]

    return None


def assign_innings(events: list[dict[str, Any]]) -> None:
    """
    v0.3 innings assignment.

    Priority:
      1. If we have an innings break, use note order as the main state machine.
      2. If no innings break exists, use team-context fallback.
      3. Never let player names drive innings assignment.
    """
    innings_break_events = [e for e in events if e["event_type"] == "innings_break"]
    first_break = innings_break_events[0] if innings_break_events else None

    break_order = first_break.get("event_order") if first_break else None
    break_start_minutes = time_to_minutes(first_break.get("event_start_time")) if first_break else None

    first_batting_team = find_first_batting_team(events, break_order)

    if break_order is not None:
        for event in events:
            event_type = event["event_type"]
            order = event.get("event_order")

            if event_type in {"toss", "toss_scheduled"}:
                event["innings_number"] = None
                event["match_phase"] = "pre_match"
                continue

            if event_type == "innings_break" and order == break_order:
                event["innings_number"] = 1
                event["match_phase"] = "innings_interval"
                continue

            # Normal case: before break = innings 1, after break = innings 2.
            if order is not None and order < break_order:
                # Edge-case fix:
                # some notes have "Play to resume at 14:25" just before a single-time innings break.
                # If it has a clock after the innings-break start, treat it as innings 2.
                event_start_minutes = time_to_minutes(event.get("event_start_time"))

                if (
                    event_type in {"play_resume", "play_start", "rain", "in_play", "end_of_match"}
                    and break_start_minutes is not None
                    and event_start_minutes is not None
                    and event_start_minutes >= break_start_minutes
                ):
                    event["innings_number"] = 2
                    event["match_phase"] = "innings_2"
                else:
                    event["innings_number"] = 1
                    event["match_phase"] = "innings_1"

                continue

            if order is not None and order > break_order:
                event["innings_number"] = 2
                event["match_phase"] = "innings_2"
                continue

            # Fallback
            event["innings_number"] = 1
            event["match_phase"] = "innings_1"

        return

    # No innings break: fallback based on first batting team and team score context.
    current_innings = 1

    for event in events:
        event_type = event["event_type"]

        if event_type in {"toss", "toss_scheduled"}:
            event["innings_number"] = None
            event["match_phase"] = "pre_match"
            continue

        if (
            first_batting_team
            and team_context_can_drive_innings(event)
            and event.get("team_context") != first_batting_team
        ):
            current_innings = 2

        event["innings_number"] = current_innings
        event["match_phase"] = f"innings_{current_innings}"


def apply_explicit_datetimes(events: list[dict[str, Any]], match_start_local: datetime | None) -> None:
    if match_start_local is None:
        return

    match_date = match_start_local.replace(hour=0, minute=0, second=0, microsecond=0)

    for event in events:
        start_dt = combine_local_time(match_date, event.get("event_start_time"))
        end_dt = combine_local_time(match_date, event.get("event_end_time"))

        if start_dt and end_dt and end_dt < start_dt:
            end_dt += timedelta(days=1)

        event["event_start_datetime_local"] = dt_to_text(start_dt)
        event["event_end_datetime_local"] = dt_to_text(end_dt)

        if start_dt:
            event["event_time_local"] = dt_to_text(start_dt)
            event["event_time_source"] = "explicit_clock_time"


def find_innings_starts(
    events: list[dict[str, Any]],
    scheduled_start_local: datetime | None,
) -> tuple[dict[int, datetime | None], dict[int, str | None], dict[int, float | None]]:
    innings_starts: dict[int, datetime | None] = {
        1: scheduled_start_local,
        2: None,
    }

    innings_start_sources: dict[int, str | None] = {
        1: "scheduled_start",
        2: None,
    }

    innings_start_sort_orders: dict[int, float | None] = {
        1: 0.0,
        2: None,
    }

    # Explicit match/innings 1 start overrides scheduled.
    for event in events:
        if event["event_type"] == "play_start" and event.get("innings_number") == 1:
            if event.get("event_start_datetime_local"):
                innings_starts[1] = datetime.strptime(
                    event["event_start_datetime_local"], "%Y-%m-%d %H:%M:%S"
                )
                innings_start_sources[1] = "explicit_play_start"
                innings_start_sort_orders[1] = max(0.0, float(event.get("event_order") or 1) - 0.1)
                break

    # Innings 2 start: first play_resume/play_start assigned to innings 2.
    for event in events:
        if event.get("innings_number") == 2 and event["event_type"] in {"play_resume", "play_start"}:
            if event.get("event_start_datetime_local"):
                innings_starts[2] = datetime.strptime(
                    event["event_start_datetime_local"], "%Y-%m-%d %H:%M:%S"
                )
                innings_start_sources[2] = "explicit_play_resume_or_play_start"
                innings_start_sort_orders[2] = max(0.0, float(event.get("event_order") or 999) - 0.1)
                return innings_starts, innings_start_sources, innings_start_sort_orders

    # Fallback: use innings-break end time where available.
    for event in events:
        if event["event_type"] == "innings_break" and event.get("event_end_datetime_local"):
            innings_starts[2] = datetime.strptime(
                event["event_end_datetime_local"], "%Y-%m-%d %H:%M:%S"
            )
            innings_start_sources[2] = "derived_from_innings_break_end"
            innings_start_sort_orders[2] = float(event.get("event_order") or 999) + 0.1
            break

    return innings_starts, innings_start_sources, innings_start_sort_orders


def make_synthetic_innings_start(
    match: dict[str, Any],
    innings_number: int,
    start_dt: datetime,
    source: str,
    sort_order: float,
) -> dict[str, Any]:
    event = blank_event(match, None, f"Synthetic innings {innings_number} start")
    event["sort_order"] = sort_order
    event["event_type"] = "innings_start"
    event["innings_number"] = innings_number
    event["match_phase"] = f"innings_{innings_number}"
    event["legal_balls"] = 0
    event["over_ball_raw"] = "0.0"
    event["over_ball"] = "0.0"
    event["event_start_datetime_local"] = dt_to_text(start_dt)
    event["event_time_local"] = dt_to_text(start_dt)
    event["event_time_source"] = source
    event["is_synthetic_anchor"] = True
    event["include_in_visible_timeline"] = False
    set_flags(event)
    return event


def apply_milestone_times(
    events: list[dict[str, Any]],
    innings_starts: dict[int, datetime | None],
) -> None:
    for event in events:
        if event["event_type"] != "team_score_milestone":
            continue

        innings = event.get("innings_number")
        minutes = event.get("milestone_minutes")

        if innings not in {1, 2} or minutes is None:
            continue

        start_dt = innings_starts.get(innings)

        if start_dt is None:
            continue

        derived_dt = start_dt + timedelta(minutes=int(minutes))

        event["event_start_datetime_local"] = dt_to_text(derived_dt)
        event["event_time_local"] = dt_to_text(derived_dt)
        event["event_time_source"] = "derived_from_team_milestone_minutes"


def build_anchors(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    anchors = []

    for event in events:
        innings = event.get("innings_number")
        legal_balls = event.get("legal_balls")
        time_text = event.get("event_time_local")

        if innings not in {1, 2}:
            continue

        if legal_balls is None:
            continue

        if not time_text:
            continue

        try:
            dt = datetime.strptime(time_text, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue

        anchors.append(
            {
                "innings_number": int(innings),
                "legal_balls": int(legal_balls),
                "dt": dt,
                "anchor_type": event["event_type"],
                "raw_note": event["raw_note"],
            }
        )

    return anchors


def interpolate_time_for_balls(
    anchors: list[dict[str, Any]],
    innings_number: int,
    target_balls: int,
    fallback_start: datetime | None,
) -> tuple[datetime | None, str | None]:
    relevant = sorted(
        [a for a in anchors if a["innings_number"] == innings_number],
        key=lambda x: x["legal_balls"],
    )

    if not relevant:
        if fallback_start:
            return fallback_start + timedelta(minutes=(target_balls / 6) * 3.8), "fallback_3_8_min_per_over"
        return None, None

    before = None
    after = None

    for anchor in relevant:
        if anchor["legal_balls"] <= target_balls:
            before = anchor

        if anchor["legal_balls"] >= target_balls:
            after = anchor
            break

    if before and after and before["legal_balls"] != after["legal_balls"]:
        span_balls = after["legal_balls"] - before["legal_balls"]
        span_seconds = (after["dt"] - before["dt"]).total_seconds()
        ratio = (target_balls - before["legal_balls"]) / span_balls
        return before["dt"] + timedelta(seconds=span_seconds * ratio), "interpolated_between_anchors"

    if before and before["legal_balls"] == target_balls:
        return before["dt"], "exact_anchor_ball"

    if before:
        extra_balls = target_balls - before["legal_balls"]
        return before["dt"] + timedelta(minutes=(extra_balls / 6) * 3.8), "extrapolated_after_anchor_3_8"

    if after:
        missing_balls = after["legal_balls"] - target_balls
        return after["dt"] - timedelta(minutes=(missing_balls / 6) * 3.8), "extrapolated_before_anchor_3_8"

    return None, None


def apply_powerplay_times(
    events: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    innings_starts: dict[int, datetime | None],
) -> None:
    for event in events:
        if event["event_type"] != "powerplay":
            continue

        innings = event.get("innings_number")

        if innings not in {1, 2}:
            continue

        start_balls = event.get("powerplay_start_balls")
        end_balls = event.get("powerplay_end_balls")

        if start_balls is None or end_balls is None:
            continue

        start_dt, start_source = interpolate_time_for_balls(
            anchors,
            int(innings),
            int(start_balls),
            innings_starts.get(int(innings)),
        )

        end_dt, end_source = interpolate_time_for_balls(
            anchors,
            int(innings),
            int(end_balls),
            innings_starts.get(int(innings)),
        )

        event["event_start_datetime_local"] = dt_to_text(start_dt)
        event["event_end_datetime_local"] = dt_to_text(end_dt)
        event["event_time_local"] = dt_to_text(start_dt)

        if start_source and end_source:
            event["event_time_source"] = f"powerplay_{start_source}_to_{end_source}"
        else:
            event["event_time_source"] = None


INNINGS_END_EVENT_TYPES = {
    "innings_break",
    "innings_end_marker",
    "end_of_match",
}

EXTRA_TIMING_ANCHOR_TYPES = {
    "drinks",
    "team_score_milestone",
    "rain",
    "injury_check",
    "lunch",
    "in_play",
}


def confidence_rank(value: str | None) -> int:
    return {
        "A": 3,
        "B+": 2,
        "B": 1,
        "C": 0,
    }.get(value or "C", 0)


def calculate_innings_timing_confidence(
    events: list[dict[str, Any]],
    innings_number: int,
) -> str:
    innings_events = [
        event
        for event in events
        if event.get("innings_number") == innings_number
    ]

    has_start = any(
        event.get("event_type") == "innings_start"
        and bool(event.get("event_time_local"))
        for event in innings_events
    )

    has_explicit_end = any(
        event.get("event_type") in INNINGS_END_EVENT_TYPES
        and bool(event.get("event_time_local"))
        for event in innings_events
    )

    has_extra_anchor = any(
        event.get("event_type") in EXTRA_TIMING_ANCHOR_TYPES
        and event.get("legal_balls") is not None
        and bool(event.get("event_time_local"))
        for event in innings_events
    )

    has_over_time_anchor = any(
        event.get("legal_balls") is not None
        and bool(event.get("event_time_local"))
        for event in innings_events
    )

    if has_start and has_explicit_end and has_extra_anchor:
        return "A"

    if has_start and has_explicit_end:
        return "B+"

    if has_start and has_over_time_anchor:
        return "B"

    return "C"


def calculate_match_timing_confidence(
    innings_confidences: dict[int, str],
) -> str:
    innings_1 = innings_confidences.get(1, "C")
    innings_2 = innings_confidences.get(2, "C")

    if innings_1 == "A" and confidence_rank(innings_2) >= confidence_rank("B+"):
        return "A"

    if confidence_rank(innings_1) >= confidence_rank("B+") and confidence_rank(innings_2) >= confidence_rank("B"):
        return "B+"

    if confidence_rank(innings_1) >= confidence_rank("B"):
        return "B"

    return "C"


def apply_timing_confidence(events: list[dict[str, Any]]) -> None:
    innings_confidences = {
        1: calculate_innings_timing_confidence(events, 1),
        2: calculate_innings_timing_confidence(events, 2),
    }
    match_confidence = calculate_match_timing_confidence(innings_confidences)

    for event in events:
        innings = event.get("innings_number")

        if innings in {1, 2}:
            event["innings_timing_confidence"] = innings_confidences[int(innings)]

        event["match_timing_confidence"] = match_confidence


def update_event_inclusion_flags(events: list[dict[str, Any]]) -> None:
    for event in events:
        event["is_synthetic_anchor"] = bool(event.get("is_synthetic_anchor")) or event.get("event_source") == "synthetic"
        event["include_in_visible_timeline"] = not bool(event.get("is_synthetic_anchor"))

        event["include_in_anchor_table"] = (
            bool(event.get("is_timing_anchor"))
            and event.get("innings_number") in {1, 2}
            and bool(event.get("event_time_local"))
        )



def process_match(
    match: dict[str, Any],
    match_meta: dict[str, Any],
    timezone_name: str,
) -> list[dict[str, Any]]:
    notes_joined = match.get("notes_joined") or ""
    notes = [x.strip() for x in notes_joined.splitlines() if x.strip()]

    events = [
        parse_note(match, raw_note, event_order)
        for event_order, raw_note in enumerate(notes, start=1)
    ]

    scheduled_utc = parse_start_datetime_utc(match_meta.get("start_datetime_utc"))
    scheduled_local = utc_to_local(scheduled_utc, timezone_name)

    assign_innings(events)
    apply_explicit_datetimes(events, scheduled_local)

    innings_starts, innings_start_sources, innings_start_sort_orders = find_innings_starts(
        events,
        scheduled_local,
    )

    synthetic_events = []

    if innings_starts.get(1):
        synthetic_events.append(
            make_synthetic_innings_start(
                match,
                1,
                innings_starts[1],
                innings_start_sources[1] or "scheduled_start",
                innings_start_sort_orders[1] or 0.0,
            )
        )

    if innings_starts.get(2):
        synthetic_events.append(
            make_synthetic_innings_start(
                match,
                2,
                innings_starts[2],
                innings_start_sources[2] or "unknown_innings_2_start",
                innings_start_sort_orders[2] or 999.0,
            )
        )

    events = synthetic_events + events

    apply_milestone_times(events, innings_starts)

    anchors = build_anchors(events)
    apply_powerplay_times(events, anchors, innings_starts)

    apply_timing_confidence(events)
    update_event_inclusion_flags(events)

    # Sort for human sanity.
    events = sorted(
        events,
        key=lambda e: (
            e.get("sort_order") if e.get("sort_order") is not None else 9999.0,
            e.get("event_type") or "",
        ),
    )

    return events


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_anchor_csv(path: Path, events: list[dict[str, Any]]) -> None:
    rows = []

    for event in events:
        if not event.get("include_in_anchor_table"):
            continue

        rows.append(
            {
                "dataset": event.get("dataset"),
                "match_gid": event.get("match_gid"),
                "match_gid_short": event.get("match_gid_short"),
                "innings_number": event.get("innings_number"),
                "event_type_raw": event.get("event_type_raw"),
                "event_type": event.get("event_type"),
                "event_time_local": event.get("event_time_local"),
                "event_time_source": event.get("event_time_source"),
                "team_context": event.get("team_context"),
                "score_runs": event.get("score_runs"),
                "score_wickets": event.get("score_wickets"),
                "over_ball": event.get("over_ball"),
                "legal_balls": event.get("legal_balls"),
                "is_synthetic_anchor": event.get("is_synthetic_anchor"),
                "include_in_visible_timeline": event.get("include_in_visible_timeline"),
                "include_in_anchor_table": event.get("include_in_anchor_table"),
                "innings_timing_confidence": event.get("innings_timing_confidence"),
                "match_timing_confidence": event.get("match_timing_confidence"),
                "raw_note": event.get("raw_note"),
            }
        )

    write_csv(path, rows)


def write_qa_csv(path: Path, events: list[dict[str, Any]]) -> None:
    by_match: dict[str, list[dict[str, Any]]] = {}

    for event in events:
        by_match.setdefault(event["match_gid"], []).append(event)

    rows = []

    for match_gid, match_events in by_match.items():
        innings_1_confidence = next(
            (
                e.get("innings_timing_confidence")
                for e in match_events
                if e.get("innings_number") == 1 and e.get("innings_timing_confidence")
            ),
            "C",
        )
        innings_2_confidence = next(
            (
                e.get("innings_timing_confidence")
                for e in match_events
                if e.get("innings_number") == 2 and e.get("innings_timing_confidence")
            ),
            "C",
        )
        match_confidence = next(
            (
                e.get("match_timing_confidence")
                for e in match_events
                if e.get("match_timing_confidence")
            ),
            calculate_match_timing_confidence({1: innings_1_confidence, 2: innings_2_confidence}),
        )

        review_reasons = sorted(
            {
                reason
                for e in match_events
                for reason in str(e.get("review_reason") or "").split("|")
                if reason
            }
        )

        rows.append(
            {
                "dataset": match_events[0].get("dataset"),
                "match_gid": match_gid,
                "match_gid_short": match_events[0].get("match_gid_short"),
                "events": len(match_events),
                "visible_timeline_rows": sum(1 for e in match_events if e.get("include_in_visible_timeline")),
                "anchor_table_rows": sum(1 for e in match_events if e.get("include_in_anchor_table")),
                "synthetic_anchor_rows": sum(1 for e in match_events if e.get("is_synthetic_anchor")),
                "timing_anchor_rows": sum(1 for e in match_events if e.get("is_timing_anchor")),
                "innings_1_events": sum(1 for e in match_events if e.get("innings_number") == 1),
                "innings_2_events": sum(1 for e in match_events if e.get("innings_number") == 2),
                "pre_match_events": sum(1 for e in match_events if e.get("match_phase") == "pre_match"),
                "generic_notes": sum(1 for e in match_events if e.get("event_type") == "generic_note"),
                "review_rows": sum(1 for e in match_events if e.get("needs_review")),
                "review_reasons": "|".join(review_reasons),
                "has_innings_1_start": any(
                    e.get("event_type") == "innings_start" and e.get("innings_number") == 1
                    for e in match_events
                ),
                "has_innings_2_start": any(
                    e.get("event_type") == "innings_start" and e.get("innings_number") == 2
                    for e in match_events
                ),
                "has_innings_break": any(e.get("event_type") == "innings_break" for e in match_events),
                "has_innings_1_end": any(
                    e.get("event_type") in INNINGS_END_EVENT_TYPES and e.get("innings_number") == 1
                    for e in match_events
                ),
                "has_innings_2_end": any(
                    e.get("event_type") in INNINGS_END_EVENT_TYPES and e.get("innings_number") == 2
                    for e in match_events
                ),
                "has_rain": any(e.get("event_type") == "rain" for e in match_events),
                "stumps_source_rows": sum(1 for e in match_events if e.get("event_type_raw") == "stumps"),
                "innings_end_marker_rows": sum(1 for e in match_events if e.get("event_type") == "innings_end_marker"),
                "innings_1_timing_confidence": innings_1_confidence,
                "innings_2_timing_confidence": innings_2_confidence,
                "match_timing_confidence": match_confidence,
            }
        )

    write_csv(path, rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--timezone", default=DEFAULT_TIMEZONE)
    parser.add_argument("--notes-json", default=None)
    parser.add_argument("--matches-csv", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    dataset = args.dataset

    notes_path = Path(args.notes_json) if args.notes_json else PROCESSED_DIR / f"{dataset}_match_notes.json"
    matches_path = Path(args.matches_csv) if args.matches_csv else PROCESSED_DIR / f"{dataset}_matches.csv"

    # Fallback for the naming difference we had earlier.
    if not matches_path.exists():
        alt = PROCESSED_DIR / "hbj_shield_2025_26_matches.csv"
        if alt.exists():
            matches_path = alt

    output_dir = Path(args.output_dir) if args.output_dir else PROCESSED_DIR

    output_csv = output_dir / f"{dataset}_match_note_events_v04.csv"
    output_json = output_dir / f"{dataset}_match_note_events_v04.json"
    anchors_csv = output_dir / f"{dataset}_innings_anchor_points_v04.csv"
    qa_csv = output_dir / f"{dataset}_note_events_qa_v04.csv"

    matches = load_json(notes_path)
    match_meta_by_gid = load_matches_csv(matches_path)

    all_events: list[dict[str, Any]] = []

    for match in matches:
        gid = match.get("match_gid")
        meta = match_meta_by_gid.get(gid, {})
        all_events.extend(process_match(match, meta, args.timezone))

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(all_events, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(output_csv, all_events)
    write_anchor_csv(anchors_csv, all_events)
    write_qa_csv(qa_csv, all_events)

    counts: dict[str, int] = {}
    raw_counts: dict[str, int] = {}
    time_counts: dict[str, int] = {}
    innings_counts: dict[str, int] = {}

    for event in all_events:
        counts[event["event_type"]] = counts.get(event["event_type"], 0) + 1
        raw_type = event.get("event_type_raw") or event.get("event_type") or "missing"
        raw_counts[raw_type] = raw_counts.get(raw_type, 0) + 1

        source = event.get("event_time_source") or "missing"
        time_counts[source] = time_counts.get(source, 0) + 1

        innings = str(event.get("innings_number"))
        innings_counts[innings] = innings_counts.get(innings, 0) + 1

    print(f"Notes file:   {notes_path}")
    print(f"Matches file: {matches_path}")
    print(f"Events parsed: {len(all_events)}")

    print("\nEvent type counts:")
    for key, value in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {key}: {value}")

    print("\nRaw event type counts:")
    for key, value in sorted(raw_counts.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {key}: {value}")

    print("\nTime source counts:")
    for key, value in sorted(time_counts.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {key}: {value}")

    print("\nInnings counts:")
    for key, value in sorted(innings_counts.items(), key=lambda x: str(x[0])):
        print(f"  {key}: {value}")

    print("\nSaved:")
    print(f"  {output_csv}")
    print(f"  {output_json}")
    print(f"  {anchors_csv}")
    print(f"  {qa_csv}")


if __name__ == "__main__":
    main()