
import pandas as pd

# Load the two datasets
club = pd.read_csv("exports/performances.csv")
tournaments = pd.read_csv("tournament_performances.csv")

# Prepare club match data
club_clean = pd.DataFrame({
    "player_name": (
        club["first_name"].fillna("").astype(str) + " " +
        club["last_name"].fillna("").astype(str)
    ).str.strip(),
    "throws": club["throws"],
    "gender": club["gender"],
    "date": club["match_date"],
    "location": club["location"],
    "total_score": club["total"]
})

# Prepare tournament data
tournament_clean = pd.DataFrame({
    "player_name": tournaments["player_name"],
    "throws": tournaments["throws"],
    "gender": tournaments["gender"],
    "date": tournaments["date"],
    "location": tournaments["location"],
    "total_score": tournaments["total"]
})

# Combine both datasets
df = pd.concat(
    [club_clean, tournament_clean],
    ignore_index=True
)

# Clean data types
df["player_name"] = df["player_name"].astype("string").str.strip()
df["gender"] = df["gender"].astype("string").str.upper().str.strip()
df["location"] = df["location"].astype("string").str.strip()

df["throws"] = pd.to_numeric(df["throws"], errors="coerce")
df["total_score"] = pd.to_numeric(df["total_score"], errors="coerce")
df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)

# Remove rows with missing essential information
df = df.dropna(subset=[
    "player_name",
    "throws",
    "gender",
    "date",
    "total_score"
])

# Remove rows with invalid values
df = df[
    (df["player_name"] != "") &
    (df["throws"] > 0) &
    (df["total_score"] >= 0)
]

# Remove duplicate performances
df = df.drop_duplicates()

# Sort by date
df = df.sort_values("date").reset_index(drop=True)

# Save the cleaned dataset
df.to_csv(
    "all_bowling_performances.csv",
    index=False,
    encoding="utf-8-sig"
)

# Display a summary
print("Dataset successfully created!")
print("Total performances:", len(df))
print("Unique players:", df["player_name"].nunique())
print("\nColumns:")
print(df.columns.tolist())
print("\nPerformances by gender:")
print(df["gender"].value_counts())
print("\nPerformances by number of throws:")
print(df["throws"].value_counts())
print("\nFirst rows:")
print(df.head())
