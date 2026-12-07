
import pandas as pd

# Load dataset
df = pd.read_csv("all_bowling_performances.csv")

# Convert relevant columns to correct types
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["throws"] = pd.to_numeric(df["throws"], errors="coerce")
df["total_score"] = pd.to_numeric(df["total_score"], errors="coerce")


# --------------------------------------------------
# 1. GENERAL DATASET INFORMATION
# --------------------------------------------------

print("\n========== DATASET INFO ==========")

print("Number of rows:", len(df))
print("Number of columns:", len(df.columns))
print("Unique players:", df["player_name"].nunique())
print("Unique locations:", df["location"].nunique())

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nFirst 10 rows:")
print(df.head(10))


# --------------------------------------------------
# 2. MISSING VALUES (NaN)
# --------------------------------------------------

print("\n========== MISSING VALUES ==========")

missing_values = df.isna().sum()

print(missing_values)

print("\nColumns with missing values:")
print(missing_values[missing_values > 0])


# --------------------------------------------------
# 3. NUMERIC COLUMN STATISTICS
# --------------------------------------------------

print("\n========== NUMERIC STATISTICS ==========")

print(df[["throws", "total_score"]].describe())


# --------------------------------------------------
# 4. MINIMUM AND MAXIMUM VALUES
# --------------------------------------------------

print("\n========== MIN / MAX VALUES ==========")

for column in ["throws", "total_score"]:
    print(f"\nColumn: {column}")
    print("Minimum:", df[column].min())
    print("Maximum:", df[column].max())


# --------------------------------------------------
# 5. UNIQUE VALUES OF CATEGORICAL COLUMNS
# --------------------------------------------------

print("\n========== UNIQUE VALUES ==========")

for column in ["gender", "location"]:
    print(f"\nColumn: {column}")
    print(df[column].value_counts(dropna=False))


# --------------------------------------------------
# 6. DUPLICATE ROWS
# --------------------------------------------------

print("\n========== DUPLICATE ROWS ==========")

print("Exact duplicate rows:", df.duplicated().sum())

# Show duplicate rows
duplicates = df[df.duplicated(keep=False)]

print("\nDuplicate rows:")
print(duplicates)


# --------------------------------------------------
# 7. DUPLICATE PLAYER NAMES
# --------------------------------------------------

print("\n========== PLAYER NAME COUNTS ==========")

player_counts = df["player_name"].value_counts()

print("\nPlayers with multiple performances:")
print(player_counts[player_counts >= 1])

print("\nTotal unique player names:", len(player_counts))


# --------------------------------------------------
# 8. POTENTIALLY WEIRD SCORES
# --------------------------------------------------

print("\n========== POTENTIALLY WEIRD SCORES ==========")

# Change these thresholds as needed
MIN_SCORE = 200
MAX_SCORE = 1100

weird_scores = df[
    (df["total_score"] < MIN_SCORE) |
    (df["total_score"] > MAX_SCORE)
]

print(weird_scores)


# --------------------------------------------------
# 9. POTENTIALLY WEIRD THROW COUNTS
# --------------------------------------------------

print("\n========== THROW COUNTS ==========")

print(df["throws"].value_counts(dropna=False).sort_index())


# --------------------------------------------------
# 10. LOWEST AND HIGHEST SCORES
# --------------------------------------------------

print("\n========== LOWEST SCORES ==========")

print(
    df.sort_values("total_score")
    [["player_name", "throws", "gender", "date", "location", "total_score"]]
    .head(20)
)

print("\n========== HIGHEST SCORES ==========")

print(
    df.sort_values("total_score", ascending=False)
    [["player_name", "throws", "gender", "date", "location", "total_score"]]
    .head(20)
)
