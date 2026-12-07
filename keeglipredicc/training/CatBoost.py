
import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==================================================
# 1. LOAD AND PREPARE DATA
# ==================================================

df = pd.read_csv("all_bowling_performances.csv")

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["throws"] = pd.to_numeric(df["throws"], errors="coerce")
df["total_score"] = pd.to_numeric(df["total_score"], errors="coerce")

df = df.dropna(subset=[
    "player_name", "date", "throws", "total_score",
    "gender", "location"
])

df["player_name"] = df["player_name"].astype(str).str.strip()
df["gender"] = df["gender"].astype(str).str.strip()
df["location"] = df["location"].astype(str).str.strip()

df = df.sort_values("date").reset_index(drop=True)

df["score_per_throw"] = df["total_score"] / df["throws"]

# Date features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day_of_year"] = df["date"].dt.dayofyear


# ==================================================
# 2. CREATE HISTORICAL PLAYER FEATURES
# ==================================================

df["player_prior_avg_per_throw"] = np.nan
df["player_prior_count"] = 0
df["global_prior_avg_per_throw"] = np.nan

player_history = {}
global_total = 0.0
global_throws = 0.0

for date, day_data in df.groupby("date", sort=True):

    # Calculate historical features before today's
    # performances are added to the history.

    for idx, row in day_data.iterrows():

        player = row["player_name"]

        if player in player_history:
            total, throws, count = player_history[player]

            if throws > 0:
                df.loc[idx, "player_prior_avg_per_throw"] = (
                    total / throws
                )

            df.loc[idx, "player_prior_count"] = count

        if global_throws > 0:
            df.loc[idx, "global_prior_avg_per_throw"] = (
                global_total / global_throws
            )

    # Update history after processing the entire date

    for _, row in day_data.iterrows():

        player = row["player_name"]

        if player not in player_history:
            player_history[player] = [0.0, 0.0, 0]

        player_history[player][0] += row["total_score"]
        player_history[player][1] += row["throws"]
        player_history[player][2] += 1

        global_total += row["total_score"]
        global_throws += row["throws"]

# Make sure rows have a clean, sequential index
df = df.sort_values(["date", "player_name"]).reset_index(drop=True)

# Normalise scores so performances with different throw counts
# can be compared fairly.
df["score_per_throw"] = df["total_score"] / df["throws"]

recent_features = [
    "player_last_3_avg",
    "player_last_5_avg",
    "player_last_10_avg",
    "player_last_5_std",
    "player_last_10_std",
    "player_last_score_per_throw",
    "player_days_since_last",
]

# Initialise features as missing.
# CatBoost can handle missing numerical values.
for feature in recent_features:
    df[feature] = np.nan

# Process each player independently
for player_name, player_data in df.groupby("player_name", sort=False):

    history_scores = []
    history_dates = []

    # Process one date at a time.
    # This ensures performances on the same date cannot influence
    # predictions for other performances on that date.
    for current_date, day_data in player_data.groupby("date", sort=True):

        # Only use performances from earlier dates
        if history_scores:

            scores = np.array(history_scores)

            last_3 = scores[-3:]
            last_5 = scores[-5:]
            last_10 = scores[-10:]

            df.loc[day_data.index, "player_last_3_avg"] = np.mean(last_3)
            df.loc[day_data.index, "player_last_5_avg"] = np.mean(last_5)
            df.loc[day_data.index, "player_last_10_avg"] = np.mean(last_10)

            # Standard deviation measures consistency
            if len(last_5) >= 2:
                df.loc[day_data.index, "player_last_5_std"] = np.std(last_5)

            if len(last_10) >= 2:
                df.loc[day_data.index, "player_last_10_std"] = np.std(last_10)

            # Most recent performance
            df.loc[day_data.index, "player_last_score_per_throw"] = scores[-1]

            # Days since previous performance
            df.loc[day_data.index, "player_days_since_last"] = (
                current_date - history_dates[-1]
            ).days

        # Add all performances from this date to history
        # only AFTER calculating the features for this date.
        daily_scores = day_data["score_per_throw"].tolist()

        history_scores.extend(daily_scores)
        history_dates.extend([current_date] * len(daily_scores))


# ==================================================
# 3. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ==================================================

unique_dates = np.sort(df["date"].unique())

train_date_end = int(len(unique_dates) * 0.70)
validation_date_end = int(len(unique_dates) * 0.85)

train_end_date = unique_dates[train_date_end]
validation_end_date = unique_dates[validation_date_end]

train = df[df["date"] < train_end_date].copy()

validation = df[
    (df["date"] >= train_end_date) &
    (df["date"] < validation_end_date)
].copy()

test = df[df["date"] >= validation_end_date].copy()

print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Test rows:", len(test))


# ==================================================
# 4. DEFINE FEATURES AND TARGET
# ==================================================

features = [
    "player_name",
    "gender",
    "location",
    "throws",
    "year",
    "month",
    "day_of_year",

    # Long-term historical features
    "player_prior_avg_per_throw",
    "player_prior_count",
    "global_prior_avg_per_throw",

    # Recent-performance features
    "player_last_3_avg",
    "player_last_5_avg",
    "player_last_10_avg",
    "player_last_5_std",
    "player_last_10_std",
    "player_last_score_per_throw",
    "player_days_since_last",
]

categorical_features = [
    "player_name",
    "gender",
    "location"
]

target = "total_score"

X_train = train[features].copy()
y_train = train[target]

X_validation = validation[features].copy()
y_validation = validation[target]

# CatBoost expects categorical values as strings.
# Replace missing categorical values with a placeholder.

for column in categorical_features:
    X_train[column] = X_train[column].fillna("Unknown").astype(str)
    X_validation[column] = (
        X_validation[column].fillna("Unknown").astype(str)
    )


# ==================================================
# 5. CREATE CATBOOST MODEL
# ==================================================

model = CatBoostRegressor(
    iterations=1200,
    learning_rate=0.04,
    depth=7,
    loss_function="MAE",
    eval_metric="MAE",
    random_seed=42,
    verbose=100,
    early_stopping_rounds=100,
    allow_writing_files=False
)


# ==================================================
# 6. TRAIN MODEL
# ==================================================

print("\nTraining CatBoost...")

model.fit(
    X_train,
    y_train,
    cat_features=categorical_features,
    eval_set=(X_validation, y_validation),
    verbose=100,
    early_stopping_rounds=100
)

print("\nTraining complete!")

print("Best iteration:", model.get_best_iteration())


# ==================================================
# 7. VALIDATE MODEL
# ==================================================

predictions = model.predict(X_validation)


# ==================================================
# 8. CALCULATE METRICS
# ==================================================

def evaluate_model(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return mae, rmse, r2


model_mae, model_rmse, model_r2 = evaluate_model(
    y_validation,
    predictions
)


# ==================================================
# 9. HISTORICAL BASELINE
# ==================================================

baseline_predictions = (
    validation["player_prior_avg_per_throw"] *
    validation["throws"]
)

baseline_predictions = baseline_predictions.fillna(
    validation["global_prior_avg_per_throw"] *
    validation["throws"]
)

baseline_predictions = baseline_predictions.fillna(
    train["total_score"].sum() /
    train["throws"].sum() *
    validation["throws"]
)

baseline_mae, baseline_rmse, baseline_r2 = evaluate_model(
    y_validation,
    baseline_predictions
)


# ==================================================
# 10. DISPLAY RESULTS
# ==================================================

results = pd.DataFrame([
    {
        "Model": "Historical average baseline",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2": baseline_r2
    },
    {
        "Model": "CatBoost",
        "MAE": model_mae,
        "RMSE": model_rmse,
        "R2": model_r2
    }
])

print("\n========== CATBOOST RESULTS ==========")
print(results.to_string(index=False))

print(
    "\nMAE improvement:",
    round(baseline_mae - model_mae, 2),
    "points"
)


# ==================================================
# 11. FEATURE IMPORTANCE
# ==================================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.get_feature_importance()
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance.to_string(index=False))


# ==================================================
# 12. SAVE VALIDATION PREDICTIONS
# ==================================================

validation_results = validation[
    ["player_name", "date", "location", "gender",
     "throws", "total_score"]
].copy()

validation_results["predicted_score"] = predictions

validation_results["prediction_error"] = (
    validation_results["total_score"] -
    validation_results["predicted_score"]
)

validation_results.to_csv(
    "catboost_validation_predictions_recents_added.csv",
    index=False
)

# Save trained model
model.save_model("catboost_bowling_model.cbm")

print("\nValidation predictions saved!")
print("Model saved as catboost_bowling_model.cbm")
