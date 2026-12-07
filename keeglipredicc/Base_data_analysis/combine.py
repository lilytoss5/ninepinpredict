
import pandas as pd

# Load the two datasets
club = pd.read_csv("exports/performances.csv")
tournaments = pd.read_csv("tournament_performances.csv")


# --------------------------------------------------
# 1. PREPARE CLUB MATCH DATA
# --------------------------------------------------

club_clean = pd.DataFrame({
    "player_name": (
        club["first_name"].fillna("").astype(str) + " " +
        club["last_name"].fillna("").astype(str)
    ).str.strip(),

    "throws": pd.to_numeric(club["throws"], errors="coerce"),
    "gender": club["gender"],
    "date": pd.to_datetime(
        club["match_date"],
        errors="coerce",
        dayfirst=True
    ),
    "location": club["location"],
    "total_score": pd.to_numeric(club["total"], errors="coerce")
})


# --------------------------------------------------
# 2. PREPARE TOURNAMENT DATA
# --------------------------------------------------

tournament_clean = pd.DataFrame({
    "player_name": tournaments["player_name"],

    "throws": pd.to_numeric(tournaments["throws"], errors="coerce"),
    "gender": tournaments["gender"],

    # Tournament dates are in ISO format: YYYY-MM-DD
    "date": pd.to_datetime(
        tournaments["date"],
        format="%Y-%m-%d",
        errors="coerce"
    ),

    "location": tournaments["location"],
    "total_score": pd.to_numeric(tournaments["total"], errors="coerce")
})


# --------------------------------------------------
# 3. COMBINE DATASETS
# --------------------------------------------------

df = pd.concat(
    [club_clean, tournament_clean],
    ignore_index=True
)


# --------------------------------------------------
# 4. CLEAN DATA
# --------------------------------------------------

df["player_name"] = df["player_name"].astype("string").str.strip()
df["gender"] = df["gender"].astype("string").str.upper().str.strip()
df["location"] = df["location"].astype("string").str.strip()

# Remove rows missing essential information
df = df.dropna(subset=[
    "player_name",
    "throws",
    "gender",
    "date",
    "total_score"
])

# Remove invalid values
df = df[
    (df["player_name"] != "") &
    (df["throws"] > 0) &
    (df["total_score"] >= 230)
]

location_mapping = {
    "Tallinn": "Tallinn",
    "Mustamäe Keegel": "Tallinn",
    "Mustamäe keeglisaal": "Tallinn"
}
df["location"] = df["location"].replace(location_mapping)

# Remove exact duplicates
df = df.drop_duplicates()

# Sort chronologically
df = df.sort_values("date").reset_index(drop=True)


# --------------------------------------------------
# 5. SAVE DATASET
# --------------------------------------------------

df.to_csv(
    "all_bowling_performances.csv",
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 6. SUMMARY
# --------------------------------------------------

print("Dataset successfully created!")

print("Total performances:", len(df))
print("Unique players:", df["player_name"].nunique())

print("\nThrow counts:")
print(df["throws"].value_counts().sort_index())

print("\nDate range:")
print("From:", df["date"].min())
print("To:", df["date"].max())

print("\nMissing values:")
print(df.isna().sum())

print("\nFirst rows:")
print(df.head())

