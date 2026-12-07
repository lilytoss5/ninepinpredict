
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests


BASE_URL = (
    "https://be-dot-turniiriveeb.appspot.com/"
    "api/competition/{}/results"
)

OUTPUT_FILE = Path("tournament_performances.csv")
RAW_DIR = Path("tournament_raw")

CATEGORIES = {"WOMEN", "MEN"}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; BowlingResearch/1.0)"
}


def fetch_tournament(session, tournament_id):

    url = BASE_URL.format(tournament_id)

    for attempt in range(3):
        try:
            response = session.get(
                url,
                headers=HEADERS,
                timeout=20
            )

            if response.status_code in (404, 410):
                return None

            if response.status_code == 429:
                time.sleep(3 * (attempt + 1))
                continue

            response.raise_for_status()

            data = response.json()

            if not isinstance(data, dict):
                return None

            return data

        except requests.RequestException as error:
            print(
                f"Tournament {tournament_id}: "
                f"attempt {attempt + 1}: {error}"
            )
            time.sleep(attempt + 1)

        except ValueError:
            print(f"Tournament {tournament_id}: invalid JSON")
            return None

    return None


def to_int(value):
    if value is None:
        return None

    try:
        return int(float(value))
    except (ValueError, TypeError):
        return None


def extract_tournament(tournament_id, data):

    tournament_name = data.get("name")
    tournament_date = data.get("startDate")
    location = data.get("location")
    season = data.get("seasonLabel")

    rows = []

    categories = data.get("categories") or []

    for category_data in categories:

        category = category_data.get("category")

        # Only collect women's and men's competitions.
        if category not in CATEGORIES:
            continue

        throws = to_int(
            category_data.get("throwTypeOverride")
            and category_data.get("throwType")
            or category_data.get("throwType")
        )

        for result in category_data.get("results") or []:

            player_id = to_int(
                result.get("keegliveebPlayerId")
            )

            # Preserve the original player gender where available.
            gender = result.get("playerGender")

            if gender not in ("MALE", "FEMALE"):
                gender = (
                    "MALE" if category == "MEN" else "FEMALE"
                )

            row = {
                "competition_type": "tournament",
                "competition_id": tournament_id,
                "competition_name": tournament_name,
                "date": tournament_date,
                "season": season,
                "location": location,

                "gender": gender,
                "category": category,

                "player_id": player_id,
                "player_name": result.get("playerName"),
                "club": result.get("club"),
                "club_id": to_int(
                    result.get("keegliveebClubId")
                ),

                "throws": throws,

                "total": to_int(result.get("total")),
                "classic": to_int(result.get("klassika")),
                "system": to_int(result.get("susteem")),
                "misses": to_int(result.get("mooda")),

                "rank": to_int(result.get("rank")),
                "rank_label": result.get("rankLabel"),

                "prelim_total": to_int(
                    result.get("prelimTotal")
                ),
                "combined_total": to_int(
                    result.get("combinedTotal")
                ),

                "slug": result.get("slug"),
                "flag": result.get("flag"),
                "comment": result.get("comment"),

                "phase": None,
                "game_no": None,
                "side": None,
                "team_id": None,
                "team_name": None,
                "set_points": None,

                "source": "keegliveeb_tournament"
            }

            # Preserve all series, including if there are
            # more than four in future competitions.
            series = result.get("series") or []

            for i, score in enumerate(series, start=1):
                row[f"series_{i}"] = to_int(score)

            rows.append(row)

    return rows


def save_raw(tournament_id, data):

    RAW_DIR.mkdir(exist_ok=True)

    path = RAW_DIR / f"{tournament_id}.json"

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


def save_results(rows):

    if not rows:
        return

    new_df = pd.DataFrame(rows)

    if OUTPUT_FILE.exists():

        old_df = pd.read_csv(OUTPUT_FILE)

        # Keep all columns from both old and new records.
        combined = pd.concat(
            [old_df, new_df],
            ignore_index=True,
            sort=False
        )

    else:
        combined = new_df

    # A player should appear only once per category
    # in a given tournament.
    combined = combined.drop_duplicates(
        subset=[
            "competition_id",
            "category",
            "player_id"
        ],
        keep="last"
    )

    combined = combined.sort_values(
        ["date", "competition_id", "category", "rank"],
        na_position="last"
    )

    combined.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )


def main():

    parser = argparse.ArgumentParser(
        description="Ninepin individual tournament scraper"
    )

    parser.add_argument(
        "--start-id",
        type=int,
        required=True
    )

    parser.add_argument(
        "--end-id",
        type=int,
        required=True
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.25
    )

    args = parser.parse_args()

    if args.end_id < args.start_id:
        parser.error("end-id must be >= start-id")

    session = requests.Session()

    total_tournaments = 0
    total_performances = 0
    missing = 0

    print(
        f"Scanning tournaments "
        f"{args.start_id} to {args.end_id}"
    )

    try:

        for tournament_id in range(
            args.start_id,
            args.end_id + 1
        ):

            data = fetch_tournament(
                session,
                tournament_id
            )

            if data is None:
                missing += 1
                continue

            rows = extract_tournament(
                tournament_id,
                data
            )

            if rows:

                save_raw(tournament_id, data)
                save_results(rows)

                total_tournaments += 1
                total_performances += len(rows)

                print(
                    f"Tournament {tournament_id}: "
                    f"{len(rows)} performances"
                )

            time.sleep(args.delay)

    except KeyboardInterrupt:
        print("\nScraping interrupted.")

    finally:
        session.close()

    print("\nSCRAPING FINISHED")
    print(f"Tournaments found: {total_tournaments}")
    print(f"Performances collected: {total_performances}")
    print(f"IDs not found: {missing}")
    print(f"Output: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
