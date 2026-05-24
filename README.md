# HBJ Shield Weather Analytics

A proof-of-concept project demonstrating the integration of cricket match data and historical weather data into a structured analytical model.

Using the 2025/26 Hallyburton Johnstone Shield as a test case, this project combines match metadata, parsed match notes, inferred innings timelines, venue coordinates, Open-Meteo historical weather data, and Power BI reporting to analyze the correlation between weather context, toss decisions, and match outcomes.

The objective is not to establish weather as a definitive causal factor for match results or to infer captaincy intent. Rather, it demonstrates that weather data can be mapped to cricket timelines to generate reviewable, match-level insights.

## Project purpose

Cricket analysis often talks about conditions: cloud cover, rain, damp pitches, dew, wet outfields, and changing conditions across a match. Those ideas are usually discussed qualitatively, but they are rarely connected to structured match data.

This project tests whether that connection can be made.

The proof of concept is built around three questions:

1. Can match notes be parsed into a useful timing framework?
2. Can venue-level historical weather be joined to that framework?
3. Can the combined data produce sensible cricket questions and findings?

The answer is yes, with important limitations.

## What the project does

The project creates a weather-aware match timeline by combining:

- NZC/NV Play match metadata
- Parsed match notes and timing events
- Toss decisions
- Innings starts, innings breaks, drinks breaks, rain delays, and other note events
- Venue coordinates
- Open-Meteo historical hourly weather data
- Antecedent rainfall and wetness-risk indicators
- Power BI reporting pages

The key technical idea is to avoid treating a cricket match as a single static event. Instead, match notes are converted into a timeline, then weather data is joined to that timeline.

## Dashboard pages

The Power BI report includes:

- **Summary** — dataset overview and headline weather indicators
- **Venues** — venue map and city-level weather signal summaries
- **Matches** — selected match detail, including timeline samples and note events
- **Toss** — toss decisions compared with weather evidence groups
- **Weather** — weather evidence, wetness risk, and timeline sample structure
- **Toss Winner Lost** — weather context in matches where the toss winner lost

## Screenshots

![Summary page](screenshots/Summary.png)

![Venues page](screenshots/Venues.png)

![Matches page](screenshots/Matches.png)

![Toss page](screenshots/Toss.png)

![Weather page](screenshots/Weather.png)

![Toss winner lost page](screenshots/TossWinnerLost.png)

## Example finding

A practical query applied to the model:

What was the weather context when a team won the toss but lost the match?

Across the dataset, toss winners lost 10 matches. Weather evidence was present in 5 of those matches, but no overwhelming pattern emerged across the aggregate group.

The more actionable insight was narrower: antecedent wetness is a critical modifier. While overcast conditions alone often prompt a decision to bowl first, those same conditions preceded by heavy rain significantly alter the risk profile of that decision.

This illustrates the type of finding the proof of concept is designed to surface: specific, reviewable match contexts rather than broad claims of causality.

## Key interpretation

The primary analytical insight is not that rain explains why toss winners lose. It is that antecedent wetness changes how overcast conditions should be interpreted.

Fielding first is a standard logical response to cloud cover. However, when antecedent rainfall indicates the ground is already moisture-loaded, batting first may represent the lower-uncertainty option, as the match environment is likely to become harder to control in later innings.

This dynamic is highly relevant when there is evidence of:

- heavy rain in the previous 24 to 72 hours
- very little drying time before play
- high humidity or dew risk
- further rain or interruption risk
- reduced-over or DLS risk
- wet ball, heavy outfield, or low-bounce surface conditions

## What this project does not claim

This project does not claim:

- ball-by-ball weather accuracy
- proof that weather caused a result
- knowledge of captain or team intent
- that a toss decision was objectively right or wrong
- that Open-Meteo rain signals are the same as official match interruptions

Weather data is hourly and venue-based. It is used to create evidence windows and match-level context.

## Data and modelling notes

Weather data is joined to cricket timeline samples rather than directly to individual balls.

Smooth weather variables, such as temperature, humidity, pressure, cloud cover, and wind speed, are interpolated between hourly observations where appropriate.

Rain and precipitation are treated more cautiously as hourly bucket indicators. They are used as evidence of rain windows, not as smooth continuous values.

Antecedent wetness is calculated from rainfall in the period before the match. It is a proxy for possible ground or outfield wetness, or an indirect measurement of the playing surface.

## Repository contents

```text
scripts/
  nzc_build_venue_master.py
  nzc_build_weather_analysis_flags.py
  nzc_get_open_meteo_weather.py
  nzc_join_weather_to_timeline.py
  nzc_parse_note_events_v04.py

screenshots/
  Matches.png
  Summary.png
  Toss.png
  TossWinnerLost.png
  Venues.png
  Weather.png
```

The repository focuses on the modelling and analysis layer. Raw website caches, debug files, and bulk extraction outputs are not included.

## Tools used

- Python
- pandas
- Open-Meteo historical weather
- Power BI

## Status

This is a completed proof-of-concept version.

Future iterations could introduce ball-by-ball granularity, advanced match outcome modelling, refined venue wetness parameters, or scale to include a wider set of competitions.
