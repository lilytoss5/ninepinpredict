
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.backends.backend_pdf import PdfPages


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "catboost_untouched_test_predictions.csv"

OUTPUT_FOLDER = "catboost_error_analysis"

# Only show locations with at least this many test performances.
# Increase this to 15 or 20 if there are many locations.
MIN_LOCATION_SAMPLES = 10

# Number of locations to show in the location chart
MAX_LOCATIONS_TO_PLOT = 20

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# LOAD AND PREPARE DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "actual_score",
    "catboost_prediction",
    "gender",
    "location",
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Required column '{column}' is missing from {INPUT_FILE}"
        )

df["actual_score"] = pd.to_numeric(
    df["actual_score"], errors="coerce"
)

df["catboost_prediction"] = pd.to_numeric(
    df["catboost_prediction"], errors="coerce"
)

df = df.dropna(
    subset=["actual_score", "catboost_prediction"]
).copy()

df["gender"] = (
    df["gender"].fillna("Unknown").astype(str).str.strip()
)

df["location"] = (
    df["location"].fillna("Unknown").astype(str).str.strip()
)

# Signed error:
# Positive = model overpredicted
# Negative = model underpredicted
df["signed_error"] = (
    df["catboost_prediction"] - df["actual_score"]
)

# Absolute error
df["absolute_error"] = df["signed_error"].abs()

# Squared error
df["squared_error"] = df["signed_error"] ** 2

print("\n========== DATASET ==========")
print(f"Number of test predictions: {len(df)}")

overall_mae = df["absolute_error"].mean()
overall_rmse = np.sqrt(df["squared_error"].mean())
overall_bias = df["signed_error"].mean()

print(f"MAE:  {overall_mae:.2f}")
print(f"RMSE: {overall_rmse:.2f}")
print(f"Bias: {overall_bias:.2f}")


# ============================================================
# 1. ERROR DISTRIBUTION AND ACCURACY BINS
# ============================================================

# Absolute-error bins
error_bins = [
    0, 5, 10, 15, 20, 25, 30, 40, 50, np.inf
]

error_labels = [
    "0–5",
    "5–10",
    "10–15",
    "15–20",
    "20–25",
    "25–30",
    "30–40",
    "40–50",
    "50+",
]

df["error_bin"] = pd.cut(
    df["absolute_error"],
    bins=error_bins,
    labels=error_labels,
    right=False,
    include_lowest=True
)

error_distribution = (
    df["error_bin"]
    .value_counts(sort=False)
    .reindex(error_labels, fill_value=0)
    .rename("count")
    .reset_index()
)

error_distribution.columns = [
    "error_bin",
    "count"
]

error_distribution["percentage"] = (
    error_distribution["count"] / len(df) * 100
)

error_distribution.to_csv(
    os.path.join(OUTPUT_FOLDER, "error_distribution.csv"),
    index=False
)

print("\n========== ABSOLUTE ERROR DISTRIBUTION ==========")

print(error_distribution.to_string(index=False))

# Cumulative accuracy thresholds
thresholds = [5, 10, 15, 20, 25, 30, 40, 50]

print("\n========== ACCURACY WITHIN THRESHOLDS ==========")

for threshold in thresholds:

    count = (df["absolute_error"] <= threshold).sum()

    percentage = count / len(df) * 100

    print(
        f"Within {threshold:2d} points: "
        f"{count:4d} / {len(df)} "
        f"({percentage:.1f}%)"
    )


# ============================================================
# 2. OUTLIER INFLUENCE ON MAE
# ============================================================

sorted_errors = df["absolute_error"].sort_values(
    ascending=False
).reset_index(drop=True)

total_absolute_error = sorted_errors.sum()

print("\n========== OUTLIER INFLUENCE ==========")

outlier_summary = []

for percentage in [1, 5, 10, 20]:

    n_outliers = max(
        1,
        int(np.ceil(len(sorted_errors) * percentage / 100))
    )

    worst_errors = sorted_errors.iloc[:n_outliers]

    error_contribution = worst_errors.sum()

    contribution_percentage = (
        error_contribution / total_absolute_error * 100
    )

    outlier_mae = worst_errors.mean()

    outlier_summary.append({
        "worst_percent": percentage,
        "number_of_predictions": n_outliers,
        "mean_absolute_error": outlier_mae,
        "share_of_total_absolute_error": contribution_percentage,
    })

    print(
        f"Worst {percentage:2d}% "
        f"({n_outliers} predictions): "
        f"MAE = {outlier_mae:.2f}, "
        f"contribute {contribution_percentage:.1f}% "
        f"of total absolute error"
    )

outlier_summary = pd.DataFrame(outlier_summary)

outlier_summary.to_csv(
    os.path.join(OUTPUT_FOLDER, "outlier_influence.csv"),
    index=False
)

# MAE after removing worst 5% and worst 10%
for percentage in [5, 10]:

    n_remove = max(
        1,
        int(np.ceil(len(df) * percentage / 100))
    )

    remaining_errors = sorted_errors.iloc[n_remove:]

    print(
        f"MAE after removing worst {percentage}%: "
        f"{remaining_errors.mean():.2f}"
    )


# ============================================================
# 3. GENDER ANALYSIS
# ============================================================

gender_summary = (
    df.groupby("gender", observed=True)
    .agg(
        n=("absolute_error", "size"),
        MAE=("absolute_error", "mean"),
        RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
        mean_signed_error=("signed_error", "mean"),
        median_absolute_error=("absolute_error", "median"),
        p90_absolute_error=("absolute_error", lambda x: x.quantile(0.90)),
    )
    .reset_index()
    .sort_values("MAE")
)

gender_summary.to_csv(
    os.path.join(OUTPUT_FOLDER, "gender_error_summary.csv"),
    index=False
)

print("\n========== ERROR BY GENDER ==========")

print(gender_summary.to_string(index=False))


# ============================================================
# 4. LOCATION ANALYSIS
# ============================================================

location_summary = (
    df.groupby("location", observed=True)
    .agg(
        n=("absolute_error", "size"),
        MAE=("absolute_error", "mean"),
        RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
        mean_signed_error=("signed_error", "mean"),
        median_absolute_error=("absolute_error", "median"),
        p90_absolute_error=("absolute_error", lambda x: x.quantile(0.90)),
    )
    .reset_index()
)

# Filter locations with enough observations
location_summary_filtered = location_summary[
    location_summary["n"] >= MIN_LOCATION_SAMPLES
].copy()

# Sort most accurate first
location_summary_filtered = location_summary_filtered.sort_values(
    "MAE"
)

location_summary_filtered.to_csv(
    os.path.join(OUTPUT_FOLDER, "location_error_summary.csv"),
    index=False
)

print("\n========== ERROR BY LOCATION ==========")

print(
    location_summary_filtered.to_string(index=False)
)

print(
    f"\nLocations with at least {MIN_LOCATION_SAMPLES} observations: "
    f"{len(location_summary_filtered)}"
)


# ============================================================
# PLOTTING HELPERS
# ============================================================

def save_png(fig, filename):

    fig.savefig(
        os.path.join(OUTPUT_FOLDER, filename),
        dpi=200,
        bbox_inches="tight"
    )


# ============================================================
# CREATE PDF REPORT AND PNG FIGURES
# ============================================================

pdf_path = os.path.join(
    OUTPUT_FOLDER,
    "catboost_error_analysis.pdf"
)

with PdfPages(pdf_path) as pdf:


    # --------------------------------------------------------
    # FIGURE 1: ABSOLUTE ERROR DISTRIBUTION
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    counts = error_distribution["count"].values

    bars = ax.bar(
        error_labels,
        counts
    )

    ax.set_title(
        "CatBoost Test Set: Absolute Error Distribution"
    )

    ax.set_xlabel("Absolute prediction error (points)")
    ax.set_ylabel("Number of predictions")

    ax.grid(
        axis="y",
        alpha=0.3
    )

    # Add count labels above bars
    for bar, count in zip(bars, counts):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(count),
            ha="center",
            va="bottom"
        )

    fig.tight_layout()

    pdf.savefig(fig)
    save_png(fig, "01_absolute_error_distribution.png")

    plt.close(fig)


    # --------------------------------------------------------
    # FIGURE 2: ABSOLUTE ERROR HISTOGRAM
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        df["absolute_error"],
        bins=30
    )

    ax.axvline(
        overall_mae,
        linestyle="--",
        label=f"MAE = {overall_mae:.2f}"
    )

    ax.axvline(
        df["absolute_error"].median(),
        linestyle=":",
        label=f"Median = {df['absolute_error'].median():.2f}"
    )

    ax.set_title(
        "CatBoost Test Set: Absolute Error Histogram"
    )

    ax.set_xlabel("Absolute prediction error (points)")
    ax.set_ylabel("Number of predictions")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    pdf.savefig(fig)
    save_png(fig, "02_absolute_error_histogram.png")

    plt.close(fig)


    # --------------------------------------------------------
    # FIGURE 3: SIGNED ERROR DISTRIBUTION
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        df["signed_error"],
        bins=30,
        color="orange"
    )

    ax.axvline(
        0,
        linestyle="--",
        label="Perfect prediction"
    )

    ax.axvline(
        overall_bias,
        linestyle=":",
        label=f"Mean signed error = {overall_bias:.2f}"
    )

    ax.set_title(
        "CatBoost Test Set: Signed Error Distribution"
    )

    ax.set_xlabel("Prediction - Actual score (points)")
    ax.set_ylabel("Number of predictions")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    pdf.savefig(fig)
    save_png(fig, "03_signed_error_distribution.png")

    plt.close(fig)


    # --------------------------------------------------------
    # FIGURE 4: ERROR BY GENDER
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    gender_plot = gender_summary.sort_values("MAE")

    bars = ax.bar(
        gender_plot["gender"],
        gender_plot["MAE"]
    )

    ax.set_title(
        "CatBoost Test Set: MAE by Gender"
    )

    ax.set_xlabel("Gender")
    ax.set_ylabel("Mean absolute error (points)")

    ax.grid(
        axis="y",
        alpha=0.3
    )

    for bar, n in zip(
        bars,
        gender_plot["n"]
    ):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"n={n}",
            ha="center",
            va="bottom"
        )

    fig.tight_layout()

    pdf.savefig(fig)
    save_png(fig, "04_mae_by_gender.png")

    plt.close(fig)


    # --------------------------------------------------------
    # FIGURE 5: ERROR DISTRIBUTION BY GENDER
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    gender_values = [
        group["absolute_error"].values
        for _, group in df.groupby("gender", observed=True)
    ]

    gender_names = [
        name
        for name, _ in df.groupby("gender", observed=True)
    ]

    ax.boxplot(
        gender_values,
        tick_labels=gender_names,
        showfliers=True
    )

    ax.set_title(
        "CatBoost Test Set: Absolute Error by Gender"
    )

    ax.set_xlabel("Gender")
    ax.set_ylabel("Absolute error (points)")

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    pdf.savefig(fig)
    save_png(fig, "05_error_boxplot_by_gender.png")

    plt.close(fig)


    # --------------------------------------------------------
    # FIGURE 6: LOCATION MAE
    # --------------------------------------------------------

    if not location_summary_filtered.empty:

        location_plot = (
            location_summary_filtered
            .sort_values("MAE", ascending=False)
            .head(MAX_LOCATIONS_TO_PLOT)
            .copy()
        )

        fig_height = max(
            6,
            len(location_plot) * 0.4
        )

        fig, ax = plt.subplots(
            figsize=(12, fig_height)
        )

        bars = ax.barh(
            location_plot["location"],
            location_plot["MAE"]
        )

        ax.set_title(
            f"CatBoost Test Set: MAE by Location "
            f"(n >= {MIN_LOCATION_SAMPLES})"
        )

        ax.set_xlabel("Mean absolute error (points)")
        ax.set_ylabel("Location")

        ax.grid(
            axis="x",
            alpha=0.3
        )

        # Label bars with sample size
        for bar, n in zip(
            bars,
            location_plot["n"]
        ):

            ax.text(
                bar.get_width(),
                bar.get_y() + bar.get_height() / 2,
                f"  n={n}",
                va="center"
            )

        fig.tight_layout()

        pdf.savefig(fig)
        save_png(fig, "06_mae_by_location.png")

        plt.close(fig)


    # --------------------------------------------------------
    # FIGURE 7: LOCATION ERROR BOXPLOTS
    # --------------------------------------------------------

    if not location_summary_filtered.empty:

        selected_locations = (
            location_summary_filtered
            .sort_values("n", ascending=False)
            .head(MAX_LOCATIONS_TO_PLOT)["location"]
            .tolist()
        )

        location_data = [
            df.loc[
                df["location"] == location,
                "absolute_error"
            ].values
            for location in selected_locations
        ]

        fig_height = max(
            6,
            len(selected_locations) * 0.4
        )

        fig, ax = plt.subplots(
            figsize=(12, fig_height)
        )

        ax.boxplot(
            location_data,
            tick_labels=selected_locations,
            showfliers=True,
            vert=False
        )

        ax.set_title(
            "CatBoost Test Set: Absolute Error Distribution by Location"
        )

        ax.set_xlabel("Absolute error (points)")
        ax.set_ylabel("Location")

        ax.grid(
            axis="x",
            alpha=0.3
        )

        fig.tight_layout()

        pdf.savefig(fig)
        save_png(fig, "07_error_boxplot_by_location.png")

        plt.close(fig)


print("\n========== ANALYSIS COMPLETED ==========")

print(f"PDF report saved to: {pdf_path}")

print(f"All figures and summary CSV files saved in: {OUTPUT_FOLDER}")
