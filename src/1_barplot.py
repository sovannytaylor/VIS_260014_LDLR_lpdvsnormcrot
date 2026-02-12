import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# -----------------------------
# Paths
# -----------------------------
output_dir = "barplots_png"
os.makedirs(output_dir, exist_ok=True)

# -----------------------------
# Read in
# -----------------------------
df = pd.read_csv("26014_CONCAT_CSV.csv")
df.columns = df.columns.str.strip()

# -----------------------------
# Identify numeric parameter columns (helper)
# -----------------------------
META = {"concentration", "media", "round", "minutes", "well", "rep"}

numeric_cols = []
for c in df.columns:
    if c in META:
        continue
    s = pd.to_numeric(df[c], errors="coerce")
    if s.notna().sum() > 0:
        numeric_cols.append(c)

print("Numeric parameter columns found:")
for c in numeric_cols:
    print(" -", c)

# -----------------------------
# Choose what to plot (ONLY these)
# -----------------------------
PARAMS_TO_PLOT = [
    "uptake_percent",
    "mean_ssc_gate",
    "median_ssc_gate",
    "90thpercentile_ssc_gate",
]

# Safety check
missing = [p for p in PARAMS_TO_PLOT if p not in df.columns]
if missing:
    raise ValueError(f"These PARAMS_TO_PLOT are not in the CSV columns: {missing}")

print("\nWill plot ONLY:")
for c in PARAMS_TO_PLOT:
    print(" -", c)

# -----------------------------
# Clean types
# -----------------------------
df["concentration"] = df["concentration"].astype(str).str.strip()
df["media"] = df["media"].astype(str).str.strip()
df["round"] = df["round"].astype(str).str.strip()
df["rep"] = df["rep"].astype(str).str.strip()
df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")

# Force exact "unstained"
df["concentration"] = df["concentration"].apply(
    lambda x: "unstained" if x.lower() == "unstained" else x
)

# Rep color mapping
REP_COLOR_MAP = {
    "1.0": "black",
    "2.0": "gray"
}

# -----------------------------
# Order minutes and concentrations
# -----------------------------
minutes_order = sorted(df["minutes"].dropna().unique().tolist())

conc_unique = df["concentration"].dropna().unique().tolist()
conc_unique = (
    ["unstained"] + [c for c in conc_unique if c != "unstained"]
    if "unstained" in conc_unique
    else conc_unique
)

def _is_float(x):
    try:
        float(x)
        return True
    except:
        return False

numeric_concs = [c for c in conc_unique if c != "unstained" and _is_float(c)]
other_concs = [c for c in conc_unique if c not in (["unstained"] + numeric_concs)]
numeric_concs = sorted(numeric_concs, key=lambda x: float(x))

conc_order = (
    (["unstained"] if "unstained" in conc_unique else [])
    + numeric_concs
    + other_concs
)

# -----------------------------
# Media + layout
# -----------------------------
media_levels = df["media"].dropna().unique().tolist()

n_conc = len(conc_order)
n_media = len(media_levels)

gap_between_minutes = 1.8
bar_group_width = 0.8
bar_width = bar_group_width / max(n_media, 1)

def base_x(minute, conc):
    mi = minutes_order.index(minute)
    ci = conc_order.index(conc)
    return mi * (n_conc + gap_between_minutes) + ci

def media_offset(media):
    j = media_levels.index(media)
    return (j - (n_media - 1) / 2) * bar_width

# -----------------------------
# Plotting
# -----------------------------
for rnd in df["round"].dropna().unique().tolist():
    dfr = df[df["round"] == rnd].copy()

    for param in PARAMS_TO_PLOT:
        dfr[param] = pd.to_numeric(dfr[param], errors="coerce")

        # Summary stats
        g = (
            dfr.dropna(subset=["minutes", "concentration", "media", param])
            .groupby(["minutes", "concentration", "media"])[param]
            .agg(mean="mean", std="std", n="count")
            .reset_index()
        )
        g["sem"] = g["std"] / np.sqrt(g["n"].clip(lower=1))

        plt.figure(figsize=(13, 5))

        # Bars
        for media in media_levels:
            gm = g[g["media"] == media]
            xs, means, sems = [], [], []

            for m in minutes_order:
                for c in conc_order:
                    row = gm[
                        (gm["minutes"] == m)
                        & (gm["concentration"] == c)
                    ]
                    if row.empty:
                        continue
                    xs.append(base_x(m, c) + media_offset(media))
                    means.append(row["mean"].iloc[0])
                    sems.append(row["sem"].iloc[0])

            if xs:
                plt.bar(
                    xs,
                    means,
                    width=bar_width,
                    yerr=sems,
                    capsize=2,
                    alpha=0.7,
                    label=str(media),
                )

        # Rep dots (black = rep1, gray = rep2)
        rng = np.random.default_rng(0)

        for media in media_levels:
            dm = dfr[dfr["media"] == media].dropna(
                subset=["minutes", "concentration", param, "rep"]
            )

            for _, row in dm.iterrows():
                m = row["minutes"]
                c = row["concentration"]
                rep = row["rep"]

                if (
                    pd.isna(m)
                    or m not in minutes_order
                    or c not in conc_order
                ):
                    continue

                x0 = base_x(m, c) + media_offset(media)
                jitter = rng.uniform(-bar_width * 0.25, bar_width * 0.25)

                color = REP_COLOR_MAP.get(rep, "gray")

                plt.scatter(
                    x0 + jitter,
                    row[param],
                    s=30,
                    color=color,
                    edgecolor="black",
                    linewidth=0.5,
                    zorder=3,
                )

        # X axis formatting
        minute_centers = [
            mi * (n_conc + gap_between_minutes) + (n_conc - 1) / 2
            for mi in range(len(minutes_order))
        ]

        plt.xticks(
            minute_centers,
            [f"{int(m)} min" for m in minutes_order],
        )
        plt.xlabel("Minutes (concentrations grouped within each minute)")
        plt.ylabel(param)
        plt.title(f"{param} | Round {rnd}")

        # Vertical separators
        for mi in range(1, len(minutes_order)):
            boundary = mi * (n_conc + gap_between_minutes) - (
                gap_between_minutes / 2
            )
            plt.axvline(boundary, linewidth=1)

        # Concentration labels under each block
        ymin, ymax = plt.ylim()
        ytext = ymin - 0.10 * (ymax - ymin)

        for mi, m in enumerate(minutes_order):
            base = mi * (n_conc + gap_between_minutes)
            for ci, c in enumerate(conc_order):
                plt.text(
                    base + ci,
                    ytext,
                    str(c),
                    rotation=90,
                    va="top",
                    ha="center",
                    fontsize=8,
                )

        plt.tight_layout()
        plt.legend(
            title="media",
            frameon=False,
            ncol=min(4, len(media_levels)),
        )

        # Save
        safe_param = param.replace(" ", "_").replace("/", "_")
        filename = f"{safe_param}_Round_{rnd}.png"

        plt.savefig(
            os.path.join(output_dir, filename),
            dpi=300,
            bbox_inches="tight",
        )
 
