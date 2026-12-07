
import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

df = pd.read_csv("all_bowling_performances.csv")

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["total_score"] = pd.to_numeric(df["total_score"], errors="coerce")
df["throws"] = pd.to_numeric(df["throws"], errors="coerce")

df = df.dropna(subset=[
    "player_name",
    "date",
    "total_score",
    "throws"
])

df = df.sort_values("date").reset_index(drop=True)


# --------------------------------------------------
# 2. CHRONOLOGICAL TRAIN / TEST SPLIT
# --------------------------------------------------

split_index = int(len(df) * 0.8)

train = df.iloc[:split_index].copy()
test = df.iloc[split_index:].copy()

print("Training performances:", len(train))
print("Testing performances:", len(test))

print("Training period:",
      train["date"].min(), "to", train["date"].max())

print("Testing period:",
      test["date"].min(), "to", test["date"].max())


# --------------------------------------------------
# 3. BASELINE 1: OVERALL MEAN
# --------------------------------------------------

overall_mean = train["total_score"].mean()

test["prediction_overall"] = overall_mean


# --------------------------------------------------
# 4. BASELINE 2: AVERAGE SCORE FOR THROW COUNT
# --------------------------------------------------

# For example, calculate the average historical
# score for 100 throws, 120 throws, 200 throws, etc.

throw_averages = train.groupby("throws")["total_score"].mean()

test["prediction_throw_average"] = (
    test["throws"].map(throw_averages)
)

# Fallback for throw counts not present in training data
test["prediction_throw_average"] = (
    test["prediction_throw_average"].fillna(overall_mean)
)


# --------------------------------------------------
# 5. BASELINE 3: PLAYER'S HISTORICAL AVERAGE
# --------------------------------------------------

# Calculate each player's average score for the same
# number of throws, using TRAINING DATA ONLY.

player_averages = (
    train.groupby(["player_name", "throws"])["total_score"]
    .mean()
)

def predict_player_average(row):
    key = (row["player_name"], row["throws"])

    # Use player's historical average if available
    if key in player_averages.index:
        return player_averages.loc[key]

    # Otherwise fall back to average for throw count
    return throw_averages.get(row["throws"], overall_mean)

test["prediction_player_average"] = test.apply(
    predict_player_average,
    axis=1
)


# --------------------------------------------------
# 6. EVALUATE BASELINES
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)

    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


baselines = {
    "Overall mean": "prediction_overall",
    "Average by throw count": "prediction_throw_average",
    "Player historical average": "prediction_player_average"
}

results = []

for name, prediction_column in baselines.items():

    metrics = calculate_metrics(
        test["total_score"],
        test[prediction_column]
    )

    results.append({
        "Baseline": name,
        **metrics
    })


results_df = pd.DataFrame(results)

print("\n========== BASELINE RESULTS ==========")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 7. SAVE TEST PREDICTIONS
# --------------------------------------------------

test.to_csv("baseline_test_predictions.csv", index=False)

print("\nTest predictions saved!")
