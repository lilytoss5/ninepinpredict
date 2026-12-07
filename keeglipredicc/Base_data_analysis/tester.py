import pandas as pd

tournaments = pd.read_csv("tournament_performances.csv")

print("Tournament throw counts:")
print(tournaments["throws"].value_counts(dropna=False).sort_index())

print("\nSample tournament performances:")
print(
    tournaments[
        ["player_name", "date", "throws", "total"]
    ].head(10)
)

df = pd.read_csv("all_bowling_performances.csv")

print("Combined dataset throw counts:")
print(df["throws"].value_counts(dropna=False).sort_index())

print("\nRows with throws != 120:")
print(df[df["throws"] != 120].head(20))

print("\nTotal rows:", len(df))

club = pd.read_csv("exports/performances.csv")
tournaments = pd.read_csv("tournament_performances.csv")
combined = pd.read_csv("all_bowling_performances.csv")

print("Club performances:", len(club))
print("Tournament performances:", len(tournaments))
print("Expected combined rows:", len(club) + len(tournaments))
print("Actual combined rows:", len(combined))

print("\nMissing values in tournament data:")

print(
    tournaments[
        ["player_name", "throws", "gender", "date", "location", "total"]
    ].isna().sum()
)