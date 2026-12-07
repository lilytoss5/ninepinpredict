
import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. LOAD AND CLEAN DATA
# ============================================================

df = pd.read_csv("all_bowling_performances.csv")

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["throws"] = pd.to_numeric(df["throws"], errors="coerce")
df["total_score"] = pd.to_numeric(df["total_score"], errors="coerce")

df = df.dropna(
    subset=["player_name", "date", "throws", "total_score"]
).copy()

df["player_name"] = df["player_name"].astype(str).str.strip()
df["gender"] = df["gender"].fillna("Unknown").astype(str)
df["location"] = df["location"].fillna("Unknown").astype(str)

df = df[df["throws"] > 0].copy()

df = df.sort_values(
    ["date", "player_name"]
).reset_index(drop=True)

df["score_per_throw"] = df["total_score"] / df["throws"]

# Calendar features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day_of_year"] = df["date"].dt.dayofyear

print(f"Loaded {len(df)} performances.")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")


# ============================================================
# 2. CREATE HISTORICAL AND RECENT-PERFORMANCE FEATURES
# ============================================================

historical_features = [
    "player_prior_avg_per_throw",
    "player_prior_count",
    "global_prior_avg_per_throw",
]

recent_features = [
    "player_last_3_avg",
    "player_last_5_avg",
    "player_last_10_avg",
    "player_last_5_std",
    "player_last_10_std",
    "player_last_score_per_throw",
    "player_days_since_last",
]

for feature in historical_features + recent_features:
    df[feature] = np.nan

# Store previous performances separately for each player
player_history = {}

# Store all previous performances
global_history = []

# Process all performances chronologically
for current_date, day_data in df.groupby("date", sort=True):

    # Global historical average before this date
    if global_history:
        global_avg = np.mean(global_history)
    else:
        global_avg = np.nan

    for player_name, player_day_data in day_data.groupby("player_name"):

        history = player_history.get(player_name, [])

        if history:
            previous_scores = [item[0] for item in history]
            previous_dates = [item[1] for item in history]

            # Long-term historical features
            df.loc[
                player_day_data.index,
                "player_prior_avg_per_throw"
            ] = np.mean(previous_scores)

            df.loc[
                player_day_data.index,
                "player_prior_count"
            ] = len(previous_scores)

            # Recent-performance features
            last_3 = previous_scores[-3:]
            last_5 = previous_scores[-5:]
            last_10 = previous_scores[-10:]

            df.loc[
                player_day_data.index,
                "player_last_3_avg"
            ] = np.mean(last_3)

            df.loc[
                player_day_data.index,
                "player_last_5_avg"
            ] = np.mean(last_5)

            df.loc[
                player_day_data.index,
                "player_last_10_avg"
            ] = np.mean(last_10)

            if len(last_5) >= 2:
                df.loc[
                    player_day_data.index,
                    "player_last_5_std"
                ] = np.std(last_5)

            if len(last_10) >= 2:
                df.loc[
                    player_day_data.index,
                    "player_last_10_std"
                ] = np.std(last_10)

            df.loc[
                player_day_data.index,
                "player_last_score_per_throw"
            ] = previous_scores[-1]

            df.loc[
                player_day_data.index,
                "player_days_since_last"
            ] = (current_date - previous_dates[-1]).days

        # Global historical feature
        df.loc[
            player_day_data.index,
            "global_prior_avg_per_throw"
        ] = global_avg

    # IMPORTANT:
    # Add today's performances only after calculating today's features.
    # This prevents same-day information leakage.

    for _, row in day_data.iterrows():

        player_name = row["player_name"]
        score = row["score_per_throw"]

        if player_name not in player_history:
            player_history[player_name] = []

        player_history[player_name].append(
            (score, current_date)
        )

        global_history.append(score)


# ============================================================
# 3. DEFINE FEATURES
# ============================================================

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
    "location",
]

target = "total_score"


# ============================================================
# 4. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

unique_dates = np.sort(df["date"].unique())

train_date_end = int(len(unique_dates) * 0.70)
validation_date_end = int(len(unique_dates) * 0.85)

validation_start = unique_dates[train_date_end]
test_start = unique_dates[validation_date_end]

train = df[df["date"] < validation_start].copy()

validation = df[
    (df["date"] >= validation_start) &
    (df["date"] < test_start)
].copy()

test = df[df["date"] >= test_start].copy()

print("\n========== DATA SPLIT ==========")

print(f"Training:   {len(train)} performances")
print(f"Validation: {len(validation)} performances")
print(f"Test:       {len(test)} performances")

print(
    f"\nTraining dates:   {train['date'].min().date()} "
    f"to {train['date'].max().date()}"
)

print(
    f"Validation dates: {validation['date'].min().date()} "
    f"to {validation['date'].max().date()}"
)

print(
    f"Test dates:       {test['date'].min().date()} "
    f"to {test['date'].max().date()}"
)


# ============================================================
# 5. PREPARE CATBOOST DATA
# ============================================================

def prepare_features(data):

    X = data[features].copy()

    for column in categorical_features:
        X[column] = X[column].fillna("Unknown").astype(str)

    return X


X_train = prepare_features(train)
X_validation = prepare_features(validation)
X_test = prepare_features(test)

y_train = train[target]
y_validation = validation[target]
y_test = test[target]


# ============================================================
# 6. TRAIN MODEL AND SELECT ITERATIONS USING VALIDATION
# ============================================================

model = CatBoostRegressor(
    iterations=2000,
    learning_rate=0.04,
    depth=7,
    loss_function="MAE",
    eval_metric="MAE",
    random_seed=42,
    verbose=100,
    allow_writing_files=False
)

print("\n========== MODEL TRAINING ==========")

model.fit(
    X_train,
    y_train,
    cat_features=categorical_features,
    eval_set=(X_validation, y_validation),
    early_stopping_rounds=100,
    verbose=100
)

best_iteration = model.get_best_iteration()

if best_iteration is None or best_iteration < 0:
    best_iterations = 2000
else:
    best_iterations = best_iteration + 1

print(f"\nBest iteration: {best_iterations}")


# ============================================================
# 7. RETRAIN ON TRAINING + VALIDATION DATA
# ============================================================

train_validation = pd.concat(
    [train, validation],
    ignore_index=True
)

X_train_validation = prepare_features(train_validation)
y_train_validation = train_validation[target]

final_model = CatBoostRegressor(
    iterations=best_iterations,
    learning_rate=0.04,
    depth=7,
    loss_function="MAE",
    eval_metric="MAE",
    random_seed=42,
    verbose=100,
    allow_writing_files=False
)

print("\n========== FINAL MODEL TRAINING ==========")

final_model.fit(
    X_train_validation,
    y_train_validation,
    cat_features=categorical_features,
    verbose=100
)


# ============================================================
# 8. EVALUATE ON UNTOUCHED TEST SET
# ============================================================

test_predictions = final_model.predict(X_test)

# Historical average baseline
training_average_per_throw = (
    train_validation["total_score"].sum() /
    train_validation["throws"].sum()
)

baseline_per_throw = (
    test["player_prior_avg_per_throw"]
    .fillna(test["global_prior_avg_per_throw"])
    .fillna(training_average_per_throw)
)

baseline_predictions = (
    baseline_per_throw * test["throws"]
)

# Metrics
catboost_mae = mean_absolute_error(
    y_test, test_predictions
)

catboost_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

catboost_r2 = r2_score(
    y_test, test_predictions
)

baseline_mae = mean_absolute_error(
    y_test, baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

baseline_r2 = r2_score(
    y_test, baseline_predictions
)

print("\n========== FINAL TEST RESULTS ==========")

results = pd.DataFrame({
    "Model": [
        "Historical average baseline",
        "CatBoost"
    ],
    "MAE": [
        baseline_mae,
        catboost_mae
    ],
    "RMSE": [
        baseline_rmse,
        catboost_rmse
    ],
    "R2": [
        baseline_r2,
        catboost_r2
    ]
})

print(results.to_string(index=False))

improvement = baseline_mae - catboost_mae

print(f"\nMAE improvement: {improvement:.2f} points")


# ============================================================
# 9. SAVE FINAL MODEL
# ============================================================

final_model.save_model("final_catboost_bowling_model.cbm")

print("\nFinal model saved as:")
print("final_catboost_bowling_model.cbm")


# ============================================================
# 10. SAVE TEST PREDICTIONS
# ============================================================

test_results = test[
    [
        "date",
        "player_name",
        "gender",
        "location",
        "throws",
        "total_score"
    ]
].copy()

test_results = test_results.rename(
    columns={"total_score": "actual_score"}
)

test_results["catboost_prediction"] = test_predictions
test_results["baseline_prediction"] = baseline_predictions.values

test_results["catboost_absolute_error"] = (
    test_results["actual_score"] -
    test_results["catboost_prediction"]
).abs()

test_results["baseline_absolute_error"] = (
    test_results["actual_score"] -
    test_results["baseline_prediction"]
).abs()

test_results.to_csv(
    "catboost_untouched_test_predictions.csv",
    index=False
)

print("\nTest predictions saved as:")
print("catboost_untouched_test_predictions.csv")


# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "feature": features,
    "importance": final_model.get_feature_importance()
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance.to_string(index=False))

importance.to_csv(
    "catboost_test_feature_importance.csv",
    index=False
)

print("\nEvaluation completed!")
