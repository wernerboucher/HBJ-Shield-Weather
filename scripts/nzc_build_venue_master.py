from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\Docs\NZC extracts")
DATASET = "hbj_shield_202526"
INPUT_MATCHES = ROOT / "data" / "processed" / "nzc" / f"{DATASET}_matches.csv"
OUT_DIR = ROOT / "data" / "processed" / "nzc"

VENUE_SEED = [
    {"venue_id":"bay_oval_mount_maunganui","venue_name_source":"Bay Oval, Mount Maunganui","venue_name_canonical":"Bay Oval","venue_aliases":"Bay Oval, Mount Maunganui|Bay Oval|Bay Oval Blake Park","city":"Mount Maunganui","region":"Bay of Plenty","country":"New Zealand","latitude":-37.65278,"longitude":176.19083,"timezone":"Pacific/Auckland","coordinate_source_name":"Wikipedia / Wikidata","coordinate_source_url":"https://en.wikipedia.org/wiki/Bay_Oval","coordinate_quality":"venue_centroid","coordinate_needs_review":False,"weather_provider":"Open-Meteo","notes":"NZC ground_name includes city suffix."},
    {"venue_id":"basin_reserve_wellington","venue_name_source":"Cello Basin Reserve, Wellington","venue_name_canonical":"Basin Reserve","venue_aliases":"Cello Basin Reserve, Wellington|Cello Basin Reserve|Basin Reserve|The Basin","city":"Wellington","region":"Wellington","country":"New Zealand","latitude":-41.30028,"longitude":174.78028,"timezone":"Pacific/Auckland","coordinate_source_name":"Wikidata / Wikipedia","coordinate_source_url":"https://www.wikidata.org/wiki/Q4867501","coordinate_quality":"venue_centroid","coordinate_needs_review":False,"weather_provider":"Open-Meteo","notes":"Sponsor prefix normalised away for canonical venue name."},
    {"venue_id":"cobham_oval_whangarei","venue_name_source":"Cobham Oval, Whangarei","venue_name_canonical":"Cobham Oval","venue_aliases":"Cobham Oval, Whangarei|Cobham Oval","city":"Whangarei","region":"Northland","country":"New Zealand","latitude":-35.73510,"longitude":174.33140,"timezone":"Pacific/Auckland","coordinate_source_name":"Latitude.to","coordinate_source_url":"https://latitude.to/articles-by-country/nz/new-zealand/156773/cobham-oval","coordinate_quality":"venue_centroid","coordinate_needs_review":False,"weather_provider":"Open-Meteo","notes":""},
    {"venue_id":"fitzherbert_park_palmerston_north","venue_name_source":"Fitzherbert Park, Palmerston North","venue_name_canonical":"Fitzherbert Park","venue_aliases":"Fitzherbert Park, Palmerston North|Fitzherbert Park","city":"Palmerston North","region":"Manawatu-Wanganui","country":"New Zealand","latitude":-40.36963,"longitude":175.62006,"timezone":"Pacific/Auckland","coordinate_source_name":"Wikidata","coordinate_source_url":"https://www.wikidata.org/wiki/Q5455638","coordinate_quality":"venue_centroid","coordinate_needs_review":False,"weather_provider":"Open-Meteo","notes":""},
    {"venue_id":"hagley_oval_christchurch","venue_name_source":"Hagley Oval, Christchurch","venue_name_canonical":"Hagley Oval","venue_aliases":"Hagley Oval, Christchurch|Hagley Oval","city":"Christchurch","region":"Canterbury","country":"New Zealand","latitude":-43.53389,"longitude":172.61889,"timezone":"Pacific/Auckland","coordinate_source_name":"Wikidata / Wikipedia","coordinate_source_url":"https://www.wikidata.org/wiki/Q5638760","coordinate_quality":"venue_centroid","coordinate_needs_review":False,"weather_provider":"Open-Meteo","notes":""},
    {"venue_id":"eden_park_outer_oval_auckland","venue_name_source":"Kennards Hire Community Oval, Auckland","venue_name_canonical":"Eden Park Outer Oval","venue_aliases":"Kennards Hire Community Oval, Auckland|Kennards Hire Community Oval|Eden Park Outer Oval|Eden Park No.2","city":"Auckland","region":"Auckland","country":"New Zealand","latitude":-36.87500,"longitude":174.74472,"timezone":"Pacific/Auckland","coordinate_source_name":"Wikipedia / LatLong.net","coordinate_source_url":"https://en.wikipedia.org/wiki/Eden_Park","coordinate_quality":"venue_complex_centroid","coordinate_needs_review":True,"weather_provider":"Open-Meteo","notes":"NZC sponsor name maps to Eden Park Outer Oval. Coordinate uses Eden Park complex; fine for weather, but review if exact outer-oval centroid is later required."},
    {"venue_id":"rangiora_recreation_ground_rangiora","venue_name_source":"MainPower Oval, Rangiora","venue_name_canonical":"Rangiora Recreation Ground","venue_aliases":"MainPower Oval, Rangiora|MainPower Oval|Rangiora Recreation Ground","city":"Rangiora","region":"Canterbury","country":"New Zealand","latitude":-43.29217,"longitude":172.59936,"timezone":"Pacific/Auckland","coordinate_source_name":"Wikipedia","coordinate_source_url":"https://en.wikipedia.org/wiki/Rangiora_Recreation_Ground","coordinate_quality":"venue_centroid","coordinate_needs_review":False,"weather_provider":"Open-Meteo","notes":"Sponsor name normalised to underlying ground."},
    {"venue_id":"pukekura_park_new_plymouth","venue_name_source":"Pukekura Park, New Plymouth","venue_name_canonical":"Pukekura Park","venue_aliases":"Pukekura Park, New Plymouth|Pukekura Park","city":"New Plymouth","region":"Taranaki","country":"New Zealand","latitude":-39.05867,"longitude":174.07433,"timezone":"Pacific/Auckland","coordinate_source_name":"Latitude.to / Wikipedia","coordinate_source_url":"https://latitude.to/articles-by-country/nz/new-zealand/59151/pukekura-park","coordinate_quality":"venue_centroid","coordinate_needs_review":False,"weather_provider":"Open-Meteo","notes":""},
    {"venue_id":"university_oval_dunedin","venue_name_source":"University of Otago Oval, Dunedin","venue_name_canonical":"University Oval","venue_aliases":"University of Otago Oval, Dunedin|University of Otago Oval|University Oval, Dunedin|University Oval","city":"Dunedin","region":"Otago","country":"New Zealand","latitude":-45.85950,"longitude":170.52183,"timezone":"Pacific/Auckland","coordinate_source_name":"Latitude.to","coordinate_source_url":"https://latitude.to/articles-by-country/nz/new-zealand/15918/university-oval-dunedin","coordinate_quality":"venue_centroid","coordinate_needs_review":False,"weather_provider":"Open-Meteo","notes":"NZC source uses University of Otago Oval; common canonical name is University Oval."},
]

def main():
    matches = pd.read_csv(INPUT_MATCHES)
    venue_master = pd.DataFrame(VENUE_SEED)
    venue_master["weather_query_latitude"] = venue_master["latitude"]
    venue_master["weather_query_longitude"] = venue_master["longitude"]

    source_to_id = dict(zip(venue_master["venue_name_source"], venue_master["venue_id"]))

    bridge = matches[[
        "dataset", "competition_key", "match_gid", "match_gid_short", "start_date",
        "start_datetime_utc", "ground_name", "team1_name", "team2_name", "match_url"
    ]].copy()
    bridge["venue_id"] = bridge["ground_name"].map(source_to_id)
    bridge["venue_mapping_status"] = bridge["venue_id"].where(bridge["venue_id"].notna(), "UNMAPPED")
    bridge = bridge[[
        "dataset", "competition_key", "match_gid", "match_gid_short", "start_date",
        "start_datetime_utc", "ground_name", "venue_id", "venue_mapping_status",
        "team1_name", "team2_name", "match_url"
    ]]

    matches_with_venue = matches.merge(
        venue_master[["venue_id", "venue_name_source", "venue_name_canonical", "city", "region", "country", "latitude", "longitude", "timezone"]],
        left_on="ground_name",
        right_on="venue_name_source",
        how="left"
    ).drop(columns=["venue_name_source"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    venue_master.to_csv(OUT_DIR / f"{DATASET}_venue_master.csv", index=False)
    bridge.to_csv(OUT_DIR / f"{DATASET}_match_venue_bridge.csv", index=False)
    matches_with_venue.to_csv(OUT_DIR / f"{DATASET}_matches_with_venue.csv", index=False)

    unmapped = sorted(matches.loc[~matches["ground_name"].isin(source_to_id), "ground_name"].dropna().unique())
    if unmapped:
        raise SystemExit("Unmapped venues found: " + ", ".join(unmapped))

    print(f"Wrote {len(venue_master)} venues")
    print(f"Wrote {len(bridge)} match-venue rows")
    print("No unmapped venues")

if __name__ == "__main__":
    main()
