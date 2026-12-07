
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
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

# Score per throw is useful for comparing different formats
df["score_per_throw"] = df["total_score"] / df["throws"]

# Date features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day_of_year"] = df["date"].dt.dayofyear


# ==================================================
# 2. CREATE HISTORICAL PLAYER FEATURES
# ==================================================

# These features only use performances from strictly
# earlier dates. Performances on the same date cannot
# influence one another.

df["player_prior_avg_per_throw"] = np.nan
df["player_prior_count"] = 0
df["global_prior_avg_per_throw"] = np.nan

player_history = {}
global_total = 0.0
global_throws = 0.0

for date, day_data in df.groupby("date", sort=True):

    # Calculate features BEFORE adding today's results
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

    # Add today's performances to history AFTER
    # calculating features for all players on that date

    for _, row in day_data.iterrows():

        player = row["player_name"]

        if player not in player_history:
            player_history[player] = [0.0, 0.0, 0]

        player_history[player][0] += row["total_score"]
        player_history[player][1] += row["throws"]
        player_history[player][2] += 1

        global_total += row["total_score"]
        global_throws += row["throws"]


# ==================================================
# 3. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ==================================================

# Split by unique dates, so performances on the same
# date cannot end up in different datasets.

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

print("\nTraining ends:", train["date"].max())
print("Validation ends:", validation["date"].max())
print("Test starts:", test["date"].min())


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
    "player_prior_avg_per_throw",
    "player_prior_count",
    "global_prior_avg_per_throw"
]

target = "total_score"

categorical_features = [
    "player_name",
    "gender",
    "location"
]

numerical_features = [
    "throws",
    "year",
    "month",
    "day_of_year",
    "player_prior_avg_per_throw",
    "player_prior_count",
    "global_prior_avg_per_throw"
]

X_train = train[features]
y_train = train[target]

X_validation = validation[features]
y_validation = validation[target]


# ==================================================
# 5. PREPROCESSING
# ==================================================

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


# ==================================================
# 6. CREATE AND TRAIN RANDOM FOREST
# ==================================================

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=400,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=13,
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining Random Forest...")

model.fit(X_train, y_train)

print("Training complete!")


# ==================================================
# 7. VALIDATE MODEL
# ==================================================

predictions = model.predict(X_validation)


def evaluate_model(actual, predicted):

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    return mae, rmse, r2


model_mae, model_rmse, model_r2 = evaluate_model(
    y_validation,
    predictions
)


# ==================================================
# 8. COMPARE WITH HISTORICAL BASELINE
# ==================================================

# Predict using the player's previous average score
# per throw, multiplied by the target throw count.

baseline_predictions = (
    validation["player_prior_avg_per_throw"] *
    validation["throws"]
)

# If a player has no historical performances,
# use the historical overall average per throw.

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
# 9. DISPLAY RESULTS
# ==================================================

results = pd.DataFrame([
    {
        "Model": "Historical average baseline",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2": baseline_r2
    },
    {
        "Model": "Random Forest",
        "MAE": model_mae,
        "RMSE": model_rmse,
        "R2": model_r2
    }
])

print("\n========== VALIDATION RESULTS ==========")
print(results.to_string(index=False))

print("\nMAE improvement:",
      round(baseline_mae - model_mae, 2), "points")


# ==================================================
# 10. SAVE VALIDATION PREDICTIONS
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
    "validation_results/random_forest_validation_predictions_leaf13.csv",
    index=False
)

print("\nValidation predictions saved!")
