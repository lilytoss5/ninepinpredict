import pandas as pd

df = pd.read_csv("all_bowling_performances.csv")

# Convert relevant columns to correct types
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["throws"] = pd.to_numeric(df["throws"], errors="coerce")
df["total_score"] = pd.to_numeric(df["total_score"], errors="coerce")

# Remove invalid values
df = df[
    (df["player_name"] != "") &
    (df["throws"] > 0) &
    (df["total_score"] >= 200)
]

# --------------------------------------------------
# NORMALIZE LOCATIONS
# --------------------------------------------------

location_mapping = {
    "Tallinn": "Tallinn",
    "Mustamäe keegel": "Tallinn",
    "Mustamäe keeglisaal": "Tallinn"
}

df["location"] = df["location"].replace(location_mapping)
df = df.sort_values("date").reset_index(drop=True)