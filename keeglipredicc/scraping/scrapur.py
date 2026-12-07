
import argparse
import csv
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import requests


BASE_URL = "https://be-dot-keegliveeb.appspot.com/api/match/"

DB_FILE = "bowling_data.db"
EXPORT_DIR = Path("exports")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; BowlingResearch/1.0)"
}


# --------------------------------------------------
# DATABASE
# --------------------------------------------------

def create_database(conn):
    conn.execute("PRAGMA foreign_keys = ON")

    conn.executescript("""
    CREATE TABLE IF NOT EXISTS matches (
        match_id INTEGER PRIMARY KEY,
        match_date TEXT,
        league_id INTEGER,
        league_name TEXT,
        season_id INTEGER,
        season_name TEXT,
        location TEXT,
        home_team_id INTEGER,
        home_team_name TEXT,
        away_team_id INTEGER,
        away_team_name TEXT,
        home_total INTEGER,
        away_total INTEGER,
        home_points REAL,
        away_points REAL,
        home_set_points REAL,
        away_set_points REAL,
        is_annulled INTEGER,
        is_forfeit INTEGER,
        forfeiting_side TEXT,
        match_day_no INTEGER,
        raw_json TEXT
    );

    CREATE TABLE IF NOT EXISTS players (
        player_id INTEGER PRIMARY KEY,
        first_name TEXT,
        last_name TEXT
    );

    CREATE TABLE IF NOT EXISTS performances (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id INTEGER NOT NULL,
        game_no INTEGER NOT NULL,
        side TEXT NOT NULL,
        player_id INTEGER,
        team_id INTEGER,
        team_name TEXT,
        gender TEXT,
        classic INTEGER,
        system INTEGER,
        misses INTEGER,
        set_points REAL,
        total INTEGER,

        FOREIGN KEY(match_id)
            REFERENCES matches(match_id)
            ON DELETE CASCADE,

        FOREIGN KEY(player_id)
            REFERENCES players(player_id),

        UNIQUE(match_id, game_no, side)
    );

    CREATE TABLE IF NOT EXISTS sets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id INTEGER NOT NULL,
        game_no INTEGER NOT NULL,
        side TEXT NOT NULL,
        player_id INTEGER,
        set_no INTEGER NOT NULL,
        classic INTEGER,
        system INTEGER,
        misses INTEGER,
        set_points REAL,
        total INTEGER,

        FOREIGN KEY(match_id)
            REFERENCES matches(match_id)
            ON DELETE CASCADE,

        UNIQUE(match_id, game_no, side, set_no)
    );

    CREATE TABLE IF NOT EXISTS substitutions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id INTEGER NOT NULL,
        team_id INTEGER,
        game_no INTEGER,
        player_id INTEGER,
        entered_at INTEGER,
        first_name TEXT,
        last_name TEXT,

        FOREIGN KEY(match_id)
            REFERENCES matches(match_id)
            ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_performance_player
        ON performances(player_id);

    CREATE INDEX IF NOT EXISTS idx_performance_match
        ON performances(match_id);

    CREATE INDEX IF NOT EXISTS idx_match_date
        ON matches(match_date);

    CREATE INDEX IF NOT EXISTS idx_sets_player
        ON sets(player_id);
    """)

    conn.commit()


# --------------------------------------------------
# DATA CONVERSION
# --------------------------------------------------

def number(value):
    """Convert numeric values safely."""

    if value is None:
        return None

    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def integer(value):
    value = number(value)
    return int(value) if value is not None else None


def match_date(value):
    """
    API example:
    [2025, 12, 12, 17, 0]

    Returns:
    2025-12-12 17:00:00
    """

    if isinstance(value, list) and len(value) >= 3:
        try:
            year, month, day = value[:3]
            hour = value[3] if len(value) > 3 else 0
            minute = value[4] if len(value) > 4 else 0

            return datetime(
                year, month, day, hour, minute
            ).isoformat(sep=" ")

        except (ValueError, TypeError):
            return None

    if isinstance(value, str):
        return value

    return None


def get_gender(league_name):
    """
    Infer gender only when the league name
    explicitly identifies it.
    """

    name = (league_name or "").lower()

    if any(x in name for x in ["naised", "women", "ladies"]):
        return "Female"

    if any(x in name for x in ["mehed", "men"]):
        return "Male"

    return None


# --------------------------------------------------
# FETCH MATCH
# --------------------------------------------------

def fetch_match(session, match_id):
    url = f"{BASE_URL}{match_id}/"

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

            # Handle a possible API response wrapper.
            if "matchDetails" not in data:
                wrapped = data.get("data")
                if isinstance(wrapped, dict):
                    data = wrapped

            if "matchDetails" not in data:
                return None

            return data

        except requests.RequestException as error:
            print(
                f"Match {match_id}: request error "
                f"(attempt {attempt + 1}/3): {error}"
            )
            time.sleep(attempt + 1)

        except ValueError:
            print(f"Match {match_id}: invalid JSON")
            return None

    return None


# --------------------------------------------------
# SAVE MATCH
# --------------------------------------------------

def save_match(conn, match_id, data):

    league_name = data.get("leagueName")
    gender = get_gender(league_name)

    # Convert match date.
    date = match_date(data.get("matchDateTime"))

    # Remove previous version when updating.
    # Foreign keys automatically remove associated
    # performances, sets and substitutions.
    conn.execute(
        "DELETE FROM matches WHERE match_id = ?",
        (match_id,)
    )

    conn.execute("""
        INSERT INTO matches (
            match_id,
            match_date,
            league_id,
            league_name,
            season_id,
            season_name,
            location,
            home_team_id,
            home_team_name,
            away_team_id,
            away_team_name,
            home_total,
            away_total,
            home_points,
            away_points,
            home_set_points,
            away_set_points,
            is_annulled,
            is_forfeit,
            forfeiting_side,
            match_day_no,
            raw_json
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
    """, (
        match_id,
        date,
        integer(data.get("leagueId")),
        league_name,
        integer(data.get("seasonId")),
        data.get("seasonName"),
        data.get("location"),
        integer(data.get("homeTeamId")),
        data.get("homeTeamName"),
        integer(data.get("awayTeamId")),
        data.get("awayTeamName"),
        integer(data.get("homeTotal")),
        integer(data.get("awayTotal")),
        number(data.get("homePoints")),
        number(data.get("awayPoints")),
        number(data.get("homeSetPoints")),
        number(data.get("awaySetPoints")),
        int(bool(data.get("isMatchAnnulled"))),
        int(bool(data.get("isForfeit"))),
        data.get("forfeitingSide"),
        integer(data.get("matchDayNo")),
        json.dumps(data, ensure_ascii=False)
    ))

    # Match details can contain different numbers
    # of players depending on the competition.
    details = data.get("matchDetails") or []

    if isinstance(details, dict):
        details = list(details.values())

    for game in details:

        game_no = integer(game.get("gameNo"))

        if game_no is None:
            continue

        for side in ("home", "away"):

            player = game.get(f"{side}Player")

            if not isinstance(player, dict):
                continue

            player_id = integer(player.get("playerId"))

            first_name = player.get("playerFirstName")
            last_name = player.get("playerLastName")

            # Save/update player identity.
            if player_id is not None:
                conn.execute("""
                    INSERT INTO players (
                        player_id, first_name, last_name
                    )
                    VALUES (?, ?, ?)
                    ON CONFLICT(player_id) DO UPDATE SET
                        first_name = excluded.first_name,
                        last_name = excluded.last_name
                """, (
                    player_id,
                    first_name,
                    last_name
                ))

            team_id = (
                integer(data.get("homeTeamId"))
                if side == "home"
                else integer(data.get("awayTeamId"))
            )

            team_name = (
                data.get("homeTeamName")
                if side == "home"
                else data.get("awayTeamName")
            )

            player_sets = player.get("sets") or []

            # The entry with setNo = null contains
            # the aggregate performance.
            summary = next(
                (
                    s for s in player_sets
                    if s.get("setNo") is None
                ),
                {}
            )

            conn.execute("""
                INSERT INTO performances (
                    match_id,
                    game_no,
                    side,
                    player_id,
                    team_id,
                    team_name,
                    gender,
                    classic,
                    system,
                    misses,
                    set_points,
                    total
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                match_id,
                game_no,
                side,
                player_id,
                team_id,
                team_name,
                gender,
                integer(summary.get("classic")),
                integer(summary.get("system")),
                integer(summary.get("miss")),
                number(summary.get("setPoint")),
                integer(summary.get("total"))
            ))

            # Save individual sets, excluding the
            # aggregate entry (setNo = null).
            for set_data in player_sets:

                set_no = integer(set_data.get("setNo"))

                if set_no is None:
                    continue

                conn.execute("""
                    INSERT INTO sets (
                        match_id,
                        game_no,
                        side,
                        player_id,
                        set_no,
                        classic,
                        system,
                        misses,
                        set_points,
                        total
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    match_id,
                    game_no,
                    side,
                    player_id,
                    set_no,
                    integer(set_data.get("classic")),
                    integer(set_data.get("system")),
                    integer(set_data.get("miss")),
                    number(set_data.get("setPoint")),
                    integer(set_data.get("total"))
                ))

    # Save substitutions.
    for sub in data.get("substitutions") or []:

        conn.execute("""
            INSERT INTO substitutions (
                match_id,
                team_id,
                game_no,
                player_id,
                entered_at,
                first_name,
                last_name
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            match_id,
            integer(sub.get("teamId")),
            integer(sub.get("substitutionGameNo")),
            integer(sub.get("substitutionPlayer")),
            integer(sub.get("substitutionEntered")),
            sub.get("playerFirstName"),
            sub.get("playerLastName")
        ))


# --------------------------------------------------
# CSV EXPORT
# --------------------------------------------------

def export_table(conn, table, filename):

    EXPORT_DIR.mkdir(exist_ok=True)

    cursor = conn.execute(f"SELECT * FROM {table}")

    headers = [column[0] for column in cursor.description]

    with open(
        EXPORT_DIR / filename,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(cursor.fetchall())


def export_data(conn):

    # Main machine-learning dataset:
    # one row per player per match.
    EXPORT_DIR.mkdir(exist_ok=True)

    query = """
        SELECT
            p.match_id,
            m.match_date,
            m.season_name,
            m.league_name,
            m.location,
            p.player_id,
            pl.first_name,
            pl.last_name,
            p.gender,
            p.team_id,
            p.team_name,
            p.side,
            p.game_no,
            120 AS throws,
            p.classic,
            p.system,
            p.misses,
            p.set_points,
            p.total

        FROM performances p

        JOIN matches m
            ON p.match_id = m.match_id

        LEFT JOIN players pl
            ON p.player_id = pl.player_id

        ORDER BY m.match_date, p.match_id, p.game_no
    """

    cursor = conn.execute(query)

    headers = [column[0] for column in cursor.description]

    with open(
        EXPORT_DIR / "performances.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(cursor.fetchall())

    # Additional raw tables.
    export_table(conn, "matches", "matches.csv")
    export_table(conn, "players", "players.csv")
    export_table(conn, "sets", "sets.csv")
    export_table(conn, "substitutions", "substitutions.csv")

    print(f"\nCSV exports saved in: {EXPORT_DIR.resolve()}")


# --------------------------------------------------
# MAIN SCRAPER
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Ninepin bowling match scraper"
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
        default=0.15
    )

    args = parser.parse_args()

    if args.end_id < args.start_id:
        parser.error("end-id must be >= start-id")

    conn = sqlite3.connect(DB_FILE)

    create_database(conn)

    session = requests.Session()

    found = 0
    missing = 0
    errors = 0

    print(
        f"Scanning match IDs "
        f"{args.start_id} to {args.end_id}"
    )

    try:
        for match_id in range(
            args.start_id,
            args.end_id + 1
        ):

            data = fetch_match(session, match_id)

            if data is None:
                missing += 1
                continue

            try:
                with conn:
                    save_match(conn, match_id, data)

                found += 1

                if found % 100 == 0:
                    print(
                        f"Found: {found} | "
                        f"Missing: {missing} | "
                        f"Current ID: {match_id}"
                    )

            except Exception as error:
                errors += 1
                print(
                    f"Error saving match {match_id}: {error}"
                )

            time.sleep(args.delay)

    except KeyboardInterrupt:
        print("\nScraping interrupted by user.")

    finally:
        export_data(conn)
        conn.close()
        session.close()

    print("\nSCRAPING FINISHED")
    print(f"Matches saved: {found}")
    print(f"IDs not found: {missing}")
    print(f"Errors saving: {errors}")


if __name__ == "__main__":
    main()
