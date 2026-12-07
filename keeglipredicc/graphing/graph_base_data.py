
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "all_bowling_performances.csv"
OUTPUT_PDF = "bowling_data_analysis.pdf"

# Minimum number of performances for a location to be shown
MIN_LOCATION_PERFORMANCES = 30

# Minimum number of different players for adjusted location analysis
MIN_LOCATION_PLAYERS = 10

# ============================================================
# PRESENTATION STYLE
# ============================================================

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Trebuchet MS",
        "Arial Rounded MT Bold",
        "DejaVu Sans",
    ],
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

# ============================================================
# LOAD AND CLEAN DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["throws"] = pd.to_numeric(df["throws"], errors="coerce")
df["total_score"] = pd.to_numeric(df["total_score"], errors="coerce")

df = df.dropna(
    subset=["date", "player_name", "location", "throws", "total_score"]
).copy()

df["player_name"] = df["player_name"].astype(str).str.strip()
df["location"] = df["location"].astype(str).str.strip()

df = df[df["throws"] > 0].copy()

# Normalise locations
location_mapping = {
    "Tallinn": "Tallinn",
    "Mustamäe keegel": "Tallinn",
    "Mustamäe keeglisaal": "Tallinn",
}

df["location"] = df["location"].replace(location_mapping)

# Score per throw allows different throw formats to be compared
df["score_per_throw"] = df["total_score"] / df["throws"]

df["year"] = df["date"].dt.year

print(f"Loaded {len(df)} performances.")
print(f"Date range: {df['date'].min().date()} - {df['date'].max().date()}")
print(f"Locations: {df['location'].nunique()}")
print(f"Players: {df['player_name'].nunique()}")


# ============================================================
# PREPARE SUMMARY DATA
# ============================================================

# Yearly average points per throw
yearly_summary = (
    df.groupby("year")
    .agg(
        mean_points_per_throw=("score_per_throw", "mean"),
        performance_count=("score_per_throw", "count"),
        player_count=("player_name", "nunique"),
    )
    .reset_index()
)

# Location-level summaries
location_summary = (
    df.groupby("location")
    .agg(
        mean_points_per_throw=("score_per_throw", "mean"),
        mean_total_score=("total_score", "mean"),
        performance_count=("total_score", "count"),
        player_count=("player_name", "nunique"),
    )
    .reset_index()
)

# Keep locations with sufficient data
location_summary = location_summary[
    location_summary["performance_count"]
    >= MIN_LOCATION_PERFORMANCES
].copy()

location_summary = location_summary.sort_values(
    "mean_points_per_throw",
    ascending=False
)

# Save summary tables
yearly_summary.to_csv("yearly_bowling_summary.csv", index=False)

location_summary.to_csv(
    "location_bowling_summary.csv",
    index=False
)


# ============================================================
# GRAPH 1: EVOLUTION OF AVERAGE POINTS PER THROW
# ============================================================

fig1, ax1 = plt.subplots(figsize=(12, 6))

# Main yearly trend line
ax1.plot(
    yearly_summary["year"],
    yearly_summary["mean_points_per_throw"],
    color="darkorange",
    marker="o",
    markersize=6,
    linewidth=3.5,
    label="Yearly average",
)

# Highlight the important change in 2007
ax1.axvline(
    x=2007,
    color="dimgray",
    linestyle=":",
    linewidth=2.5,
    alpha=0.9,
    label="Format change in 2007",
)

# Annotation
ax1.annotate(
    "Format change",
    xy=(2007, yearly_summary["mean_points_per_throw"].max()),
    xytext=(2009, yearly_summary["mean_points_per_throw"].max()),
    fontsize=12,
    fontweight="bold",
    color="dimgray",
    arrowprops=dict(
        arrowstyle="->",
        color="dimgray",
        linewidth=1.5,
    ),
)

ax1.set_xlabel(
    "Year",
    fontsize=15,
    fontweight="bold",
)

ax1.set_ylabel(
    "Average points per throw",
    fontsize=15,
    fontweight="bold",
)

ax1.set_title(
    "Evolution of Ninepin Performance Over Time",
    fontsize=18,
    fontweight="bold",
    pad=15,
)

ax1.grid(True, alpha=0.25)

ax1.legend(
    fontsize=11,
    frameon=False,
)

fig1.tight_layout()


# ============================================================
# GRAPH 2: MEAN POINTS PER THROW BY LOCATION
# ============================================================

location_plot = location_summary.sort_values(
    "mean_points_per_throw"
)

fig2, ax2 = plt.subplots(figsize=(12, 7))

bars = ax2.barh(
    location_plot["location"],
    location_plot["mean_points_per_throw"],
)

ax2.set_xlabel("Mean points per throw")
ax2.set_ylabel("Location")
ax2.set_title("Average Points per Throw by Bowling Location")

ax2.grid(axis="x", alpha=0.3)

# Add performance counts beside bars
for bar, count in zip(
    bars,
    location_plot["performance_count"]
):
    ax2.text(
        bar.get_width(),
        bar.get_y() + bar.get_height() / 2,
        f"  n={count}",
        va="center",
        fontsize=8,
    )

fig2.tight_layout()


# ============================================================
# GRAPH 3: MEAN TOTAL SCORE BY LOCATION AND THROW FORMAT
# ============================================================

location_format_summary = (
    df.groupby(["location", "throws"])
    .agg(
        mean_total_score=("total_score", "mean"),
        performance_count=("total_score", "count"),
    )
    .reset_index()
)

location_format_summary = location_format_summary[
    location_format_summary["performance_count"]
    >= MIN_LOCATION_PERFORMANCES
].copy()

# Only use locations present in the filtered location summary
eligible_locations = location_summary["location"].tolist()

location_format_summary = location_format_summary[
    location_format_summary["location"].isin(eligible_locations)
]

fig3, ax3 = plt.subplots(figsize=(12, 7))

for throw_format in sorted(location_format_summary["throws"].unique()):

    format_data = location_format_summary[
        location_format_summary["throws"] == throw_format
    ].sort_values("mean_total_score")

    ax3.scatter(
        format_data["location"],
        format_data["mean_total_score"],
        label=f"{int(throw_format)} throws",
        s=70,
    )

ax3.set_xlabel("Location")
ax3.set_ylabel("Mean total score")
ax3.set_title("Mean Total Score by Location and Throw Format")

ax3.tick_params(axis="x", rotation=45)
ax3.grid(axis="y", alpha=0.3)
ax3.legend()

fig3.tight_layout()


# ============================================================
# GRAPH 4: PLAYER-ADJUSTED LOCATION EFFECT
# ============================================================

# For each player:
# Compare their average score per throw at each location
# against their own overall average score per throw.
#
# This helps control for differences in player ability.

player_overall = (
    df.groupby("player_name")
    .agg(
        player_overall_avg=("score_per_throw", "mean"),
        total_player_performances=("score_per_throw", "count"),
    )
    .reset_index()
)

player_location = (
    df.groupby(["player_name", "location"])
    .agg(
        player_location_avg=("score_per_throw", "mean"),
        location_performances=("score_per_throw", "count"),
    )
    .reset_index()
)

player_location = player_location.merge(
    player_overall,
    on="player_name",
    how="left",
)

# Calculate difference from player's own overall average
player_location["location_difference"] = (
    player_location["player_location_avg"]
    - player_location["player_overall_avg"]
)

# Require enough performances by a player at a specific location
player_location = player_location[
    player_location["location_performances"] >= 3
].copy()

# Aggregate adjusted differences by location
adjusted_location_summary = (
    player_location.groupby("location")
    .agg(
        mean_adjusted_difference=("location_difference", "mean"),
        median_adjusted_difference=("location_difference", "median"),
        player_count=("player_name", "nunique"),
    )
    .reset_index()
)

adjusted_location_summary = adjusted_location_summary[
    adjusted_location_summary["player_count"]
    >= MIN_LOCATION_PLAYERS
].copy()

adjusted_location_summary = adjusted_location_summary.sort_values(
    "mean_adjusted_difference"
)

adjusted_location_summary.to_csv(
    "player_adjusted_location_summary.csv",
    index=False
)

# ============================================================
# GRAPH 4: COLORFUL PLAYER-ADJUSTED LOCATION EFFECT
# ============================================================

fig4, ax4 = plt.subplots(figsize=(13, 8))

# ------------------------------------------------------------
# Color classification
# ------------------------------------------------------------

def get_location_color(value):

    if value >= 0.1:
        return "#006400"       # Dark green

    elif value >= 0.01:
        return "#66BB6A"       # Light green

    elif value >= -0.01:
        return "#FFD54F"       # Yellow

    elif value >= -0.02:
        return "#FF9800"       # Orange

    else:
        return "#C62828"       # Dark red


adjusted_location_summary["color"] = (
    adjusted_location_summary["mean_adjusted_difference"]
    .apply(get_location_color)
)

# ------------------------------------------------------------
# Draw bars
# ------------------------------------------------------------

bars = ax4.barh(
    adjusted_location_summary["location"],
    adjusted_location_summary["mean_adjusted_difference"],
    color=adjusted_location_summary["color"],
    edgecolor="white",
    linewidth=1.2,
    height=0.75,
)

# Zero reference line
ax4.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=1.5,
    alpha=0.7,
)

# ------------------------------------------------------------
# Axis labels and title
# ------------------------------------------------------------

ax4.set_xlabel(
    "Difference from player's overall average (points per throw)",
    fontsize=15,
    fontweight="bold",
)

ax4.set_ylabel(
    "Location",
    fontsize=15,
    fontweight="bold",
)

ax4.set_title(
    "How Locations Affect Player Performance",
    fontsize=18,
    fontweight="bold",
    pad=15,
)

ax4.grid(
    axis="x",
    alpha=0.25,
)

# ------------------------------------------------------------
# Sample size labels
# ------------------------------------------------------------

# Add a little extra space to both sides of the plot
xmin, xmax = ax4.get_xlim()

max_abs_value = max(
    abs(adjusted_location_summary["mean_adjusted_difference"].min()),
    abs(adjusted_location_summary["mean_adjusted_difference"].max()),
)

ax4.set_xlim(
    min(xmin, -max_abs_value * 1.25),
    max(xmax, max_abs_value * 1.25),
)

# Use the updated limits
xmin, xmax = ax4.get_xlim()

for bar, count in zip(
    bars,
    adjusted_location_summary["player_count"],
):

    width = bar.get_width()

    label = f"{count} players"

    # Determine if label should be placed inside the bar
    # to avoid crossing the plot boundary.
    if width > 0:

        if width > xmax * 0.80:

            ax4.text(
                width - 0.02 * (xmax - xmin),
                bar.get_y() + bar.get_height() / 2,
                label,
                ha="right",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white",
            )

        else:

            ax4.text(
                width + 0.015 * (xmax - xmin),
                bar.get_y() + bar.get_height() / 2,
                label,
                ha="left",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="black",
            )

    else:

        if width < xmin * 0.80:

            ax4.text(
                width + 0.02 * (xmax - xmin),
                bar.get_y() + bar.get_height() / 2,
                label,
                ha="left",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white",
            )

        else:

            ax4.text(
                width - 0.015 * (xmax - xmin),
                bar.get_y() + bar.get_height() / 2,
                label,
                ha="right",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="black",
            )

fig4.tight_layout()


# ============================================================
# EXPORT GRAPHS
# ============================================================

# Combined PDF
with PdfPages("bowling_data_analysis.pdf") as pdf:

    pdf.savefig(fig1, bbox_inches="tight")
    pdf.savefig(fig2, bbox_inches="tight")
    pdf.savefig(fig3, bbox_inches="tight")
    pdf.savefig(fig4, bbox_inches="tight")


# Separate PDF exports
fig1.savefig(
    "yearly_performance_graph.pdf",
    format="pdf",
    bbox_inches="tight",
)

fig4.savefig(
    "player_adjusted_location_graph.pdf",
    format="pdf",
    bbox_inches="tight",
)


# High-resolution PNG exports (300 DPI)
fig1.savefig(
    "yearly_performance_graph.png",
    dpi=300,
    bbox_inches="tight",
)

fig4.savefig(
    "player_adjusted_location_graph.png",
    dpi=300,
    bbox_inches="tight",
)


plt.close("all")

print("\n========== EXPORT COMPLETED ==========")

print("Combined PDF:")
print("  bowling_data_analysis.pdf")

print("\nSeparate PDF figures:")
print("  yearly_performance_graph.pdf")
print("  player_adjusted_location_graph.pdf")

print("\nHigh-resolution PNG figures:")
print("  yearly_performance_graph.png")
print("  player_adjusted_location_graph.png")

