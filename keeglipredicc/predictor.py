
import pandas as pd
import numpy as np
import uuid
from datetime import datetime
from catboost import CatBoostRegressor
import os


# ============================================================
# CONFIGURATION
# ============================================================

HISTORICAL_FILE = "all_bowling_performances.csv"
MODEL_FILE = "final_catboost_bowling_model.cbm"
PREDICTIONS_FILE = "future_predictions.csv"

# Keep these names and their order exactly as in model training.
FEATURES = [
    "player_name",
    "gender",
    "location",
    "throws",
    "year",
    "month",
    "day_of_year",
    "player_prior_avg_per_throw",
    "player_prior_count",
    "global_prior_avg_per_throw",
    "player_last_3_avg",
    "player_last_5_avg",
    "player_last_10_avg",
    "player_last_5_std",
    "player_last_10_std",
    "player_last_score_per_throw",
    "player_days_since_last",
]

CATEGORICAL_FEATURES = [
    "player_name",
    "gender",
    "location",
]


# ============================================================
# LOAD MODEL AND HISTORICAL DATA
# ============================================================

print("\nLoading bowling prediction model...")

model = CatBoostRegressor()
model.load_model(MODEL_FILE)

historical = pd.read_csv(HISTORICAL_FILE)

historical["date"] = pd.to_datetime(
    historical["date"], errors="coerce"
)

historical["throws"] = pd.to_numeric(
    historical["throws"], errors="coerce"
)

historical["total_score"] = pd.to_numeric(
    historical["total_score"], errors="coerce"
)

historical = historical.dropna(
    subset=["date", "player_name", "throws", "total_score"]
).copy()

historical["player_name"] = (
    historical["player_name"].astype(str).str.strip()
)

historical["gender"] = (
    historical["gender"].fillna("Unknown").astype(str)
)

historical["location"] = (
    historical["location"].fillna("Unknown").astype(str)
)

historical = historical[historical["throws"] > 0].copy()

historical["score_per_throw"] = (
    historical["total_score"] / historical["throws"]
)

print(f"Loaded {len(historical)} historical performances.")


# ============================================================
# LOCATION NORMALISATION
# ============================================================

def normalize_location(location):

    location = location.strip()

    location_mapping = {
        "Tallinn": "Mustamäe keeglisaal",
        "Mustamäe keegel": "Mustamäe keeglisaal",
        "Mustamäe keeglisaal": "Mustamäe keeglisaal",
    }

    return location_mapping.get(location, location)


# ============================================================
# LOAD SAVED PREDICTIONS
# ============================================================

PREDICTION_COLUMNS = [
    "prediction_id",
    "prediction_created_at",
    "date",
    "player_name",
    "gender",
    "location",
    "throws",
    "predicted_score",
    "actual_score",
]

if os.path.exists(PREDICTIONS_FILE):

    predictions = pd.read_csv(PREDICTIONS_FILE)

    # Ensure all expected columns exist
    for column in PREDICTION_COLUMNS:
        if column not in predictions.columns:
            predictions[column] = np.nan

else:

    predictions = pd.DataFrame(
        columns=PREDICTION_COLUMNS
    )


def save_predictions():

    predictions.to_csv(
        PREDICTIONS_FILE,
        index=False
    )


# ============================================================
# BUILD HISTORICAL DATA INCLUDING COMPLETED NEW GAMES
# ============================================================

def get_all_completed_performances():

    data = historical[
        [
            "date",
            "player_name",
            "gender",
            "location",
            "throws",
            "total_score",
        ]
    ].copy()

    completed = predictions.dropna(
        subset=["actual_score"]
    ).copy()

    if not completed.empty:

        completed["date"] = pd.to_datetime(
            completed["date"], errors="coerce"
        )

        completed["throws"] = pd.to_numeric(
            completed["throws"], errors="coerce"
        )

        completed["actual_score"] = pd.to_numeric(
            completed["actual_score"], errors="coerce"
        )

        completed = completed.dropna(
            subset=[
                "date",
                "player_name",
                "throws",
                "actual_score",
            ]
        )

        completed["total_score"] = completed["actual_score"]

        completed = completed[
            [
                "date",
                "player_name",
                "gender",
                "location",
                "throws",
                "total_score",
            ]
        ]

        data = pd.concat(
            [data, completed],
            ignore_index=True
        )

    data["date"] = pd.to_datetime(data["date"])

    data["player_name"] = (
        data["player_name"].astype(str).str.strip()
    )

    data["gender"] = (
        data["gender"].fillna("Unknown").astype(str)
    )

    data["location"] = (
        data["location"].fillna("Unknown").astype(str)
    )

    data["throws"] = pd.to_numeric(
        data["throws"], errors="coerce"
    )

    data["total_score"] = pd.to_numeric(
        data["total_score"], errors="coerce"
    )

    data = data.dropna(
        subset=["date", "throws", "total_score"]
    )

    data = data[data["throws"] > 0].copy()

    data["score_per_throw"] = (
        data["total_score"] / data["throws"]
    )

    return data


# ============================================================
# CALCULATE FEATURES FOR A NEW PREDICTION
# ============================================================

def calculate_player_features(
    player_name,
    gender,
    location,
    throws,
    competition_date
):

    data = get_all_completed_performances()

    # Only use performances before the prediction date.
    # Same-day results are deliberately excluded.
    previous = data[
        data["date"] < competition_date
    ].copy()

    player_history = previous[
        previous["player_name"] == player_name
    ].sort_values("date")

    # Global historical average
    if len(previous) > 0:
        global_avg = previous["score_per_throw"].mean()
    else:
        global_avg = np.nan

    # Player historical average
    if len(player_history) > 0:

        player_scores = (
            player_history["score_per_throw"].tolist()
        )

        prior_avg = np.mean(player_scores)
        prior_count = len(player_scores)

        last_3 = player_scores[-3:]
        last_5 = player_scores[-5:]
        last_10 = player_scores[-10:]

        last_3_avg = np.mean(last_3)
        last_5_avg = np.mean(last_5)
        last_10_avg = np.mean(last_10)

        last_5_std = (
            np.std(last_5) if len(last_5) >= 2 else np.nan
        )

        last_10_std = (
            np.std(last_10) if len(last_10) >= 2 else np.nan
        )

        last_score = player_scores[-1]

        last_date = player_history["date"].max()

        days_since_last = (
            competition_date - last_date
        ).days

    else:

        prior_avg = np.nan
        prior_count = 0

        last_3_avg = np.nan
        last_5_avg = np.nan
        last_10_avg = np.nan

        last_5_std = np.nan
        last_10_std = np.nan

        last_score = np.nan
        days_since_last = np.nan

    features = {
        "player_name": player_name,
        "gender": gender,
        "location": location,
        "throws": throws,

        "year": competition_date.year,
        "month": competition_date.month,
        "day_of_year": competition_date.dayofyear,

        "player_prior_avg_per_throw": prior_avg,
        "player_prior_count": prior_count,
        "global_prior_avg_per_throw": global_avg,

        "player_last_3_avg": last_3_avg,
        "player_last_5_avg": last_5_avg,
        "player_last_10_avg": last_10_avg,

        "player_last_5_std": last_5_std,
        "player_last_10_std": last_10_std,

        "player_last_score_per_throw": last_score,
        "player_days_since_last": days_since_last,
    }

    return features


# ============================================================
# MAKE A PREDICTION
# ============================================================

def make_prediction():
    global predictions

    print("\n========== NEW PREDICTION ==========")

    player_name = input("Player name: ").strip()

    if not player_name:
        print("Player name cannot be empty.")
        return

    gender = input(
        "Gender (use the same values as your CSV, e.g. FEMALE/Male): "
    ).strip()

    location = input("Competition location: ").strip()

    try:
        throws = int(input("Number of throws: "))

        if throws <= 0:
            print("Number of throws must be positive.")
            return

    except ValueError:
        print("Invalid number of throws.")
        return

    date_input = input(
        "Competition date (YYYY-MM-DD): "
    ).strip()

    try:
        competition_date = pd.to_datetime(
            date_input, format="%Y-%m-%d"
        )

    except ValueError:
        print("Invalid date. Use YYYY-MM-DD.")
        return

    if not gender or not location:
        print("Gender and location cannot be empty.")
        return

    location = normalize_location(location)

    player_name = player_name.strip()

    # Calculate model features
    feature_values = calculate_player_features(
        player_name,
        gender,
        location,
        throws,
        competition_date
    )

    X = pd.DataFrame(
        [feature_values],
        columns=FEATURES
    )

    for column in CATEGORICAL_FEATURES:
        X[column] = X[column].fillna("Unknown").astype(str)

    # Predict score
    predicted_score = float(model.predict(X)[0])

    print("\n========== PREDICTION RESULT ==========")

    print(f"Player: {player_name}")
    print(f"Date: {competition_date.date()}")
    print(f"Throws: {throws}")
    print(f"Location: {location}")

    print("--------------------------------------")

    print(f"Predicted score: {predicted_score:.1f}")

    # Generate unique ID
    prediction_id = str(uuid.uuid4())[:8]

    # Save prediction
    new_prediction = {
        "prediction_id": prediction_id,
        "prediction_created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "date": competition_date.strftime("%Y-%m-%d"),
        "player_name": player_name,
        "gender": gender,
        "location": location,
        "throws": throws,
        "predicted_score": round(predicted_score, 2),
        "actual_score": np.nan,
    }

    predictions = pd.concat(
        [
            predictions,
            pd.DataFrame([new_prediction])
        ],
        ignore_index=True
    )

    save_predictions()

    print("--------------------------------------")
    print(f"Prediction ID: {prediction_id}")
    print("Prediction saved successfully!")


# ============================================================
# RECORD ACTUAL RESULT
# ============================================================

def record_actual_score():
    global predictions

    print("\n========== RECORD ACTUAL SCORE ==========")

    pending = predictions[
        predictions["actual_score"].isna()
    ].copy()

    if pending.empty:
        print("There are no predictions awaiting actual scores.")
        return

    print("\nPredictions awaiting results:\n")

    for _, row in pending.iterrows():

        print(
            f"ID: {row['prediction_id']} | "
            f"{row['player_name']} | "
            f"{row['date']} | "
            f"Predicted: {row['predicted_score']}"
        )

    prediction_id = input(
        "\nEnter prediction ID: "
    ).strip()

    matching = predictions[
        predictions["prediction_id"].astype(str)
        == prediction_id
    ]

    if matching.empty:
        print("Prediction ID not found.")
        return

    if matching.iloc[0]["actual_score"] is not None:
        if pd.notna(matching.iloc[0]["actual_score"]):
            print("An actual score has already been recorded.")
            return

    try:
        actual_score = float(
            input("Enter actual score: ")
        )

    except ValueError:
        print("Invalid score.")
        return

    if actual_score <= 0:
        print("Score must be positive.")
        return

    predictions.loc[
        predictions["prediction_id"].astype(str) == prediction_id,
        "actual_score"
    ] = actual_score

    save_predictions()

    predicted = float(
        matching.iloc[0]["predicted_score"]
    )

    error = abs(actual_score - predicted)

    print("\nResult saved successfully!")

    print(f"Predicted score: {predicted:.2f}")
    print(f"Actual score: {actual_score:.2f}")
    print(f"Absolute error: {error:.2f}")

    print(
        "\nThis completed game will be available "
        "as historical data for future predictions."
    )


# ============================================================
# SHOW HISTORICAL PREDICTION ACCURACY
# ============================================================

def show_prediction_accuracy():

    completed = predictions.dropna(
        subset=["actual_score"]
    ).copy()

    if completed.empty:
        print("\nNo completed predictions yet.")
        return

    completed["absolute_error"] = (
        completed["predicted_score"] -
        completed["actual_score"]
    ).abs()

    print("\n========== REAL-WORLD ACCURACY ==========")

    print(f"Completed predictions: {len(completed)}")

    print(
        f"MAE: {completed['absolute_error'].mean():.2f}"
    )

    print(
        f"RMSE: {np.sqrt(np.mean(completed['absolute_error'] ** 2)):.2f}"
    )

    print("\nIndividual results:")

    print(
        completed[
            [
                "player_name",
                "date",
                "predicted_score",
                "actual_score",
                "absolute_error",
            ]
        ].to_string(index=False)
    )


# ============================================================
# MAIN MENU
# ============================================================

def main():

    while True:

        print("\n========================================")
        print("       BOWLING SCORE PREDICTOR")
        print("========================================")

        print("1. Make a new prediction")
        print("2. Record an actual score")
        print("3. View real-world prediction accuracy")
        print("4. Exit")

        choice = input("\nChoose an option: ").strip()

        if choice == "1":
            make_prediction()

        elif choice == "2":
            record_actual_score()

        elif choice == "3":
            show_prediction_accuracy()

        elif choice == "4":
            save_predictions()
            print("\nAll data saved. Goodbye!")
            break

        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
