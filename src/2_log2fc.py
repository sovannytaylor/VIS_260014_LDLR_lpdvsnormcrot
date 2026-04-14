import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests

# -----------------------------
# Paths
# -----------------------------
output_dir = "log2fc_plots"
per_round_dir = os.path.join(output_dir, "per_round")
avg_round_dir = os.path.join(output_dir, "round_averaged")
table_dir = os.path.join(output_dir, "tables")

os.makedirs(per_round_dir, exist_ok=True)
os.makedirs(avg_round_dir, exist_ok=True)
os.makedirs(table_dir, exist_ok=True)

# -----------------------------
# Read in
# -----------------------------
df = pd.read_csv("26014_CONCAT_CSV.csv")
df.columns = df.columns.str.strip()

# -----------------------------
# Parameters to use
# -----------------------------
PARAMS_TO_PLOT = [
    "mean_ssc_gate",
    "median_ssc_gate",
]

missing = [p for p in PARAMS_TO_PLOT if p not in df.columns]
if missing:
    raise ValueError(f"These PARAMS_TO_PLOT are not in the CSV columns: {missing}")

print("Will calculate log2FC vs NORM for:")
for p in PARAMS_TO_PLOT:
    print(" -", p)

# -----------------------------
# Clean types
# -----------------------------
df["concentration"] = df["concentration"].astype(str).str.strip()
df["media"] = df["media"].astype(str).str.strip()
df["round"] = df["round"].astype(str).str.strip()
df["rep"] = df["rep"].astype(str).str.strip().str.replace(".0", "", regex=False)
df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")

# Force exact "unstained"
df["concentration"] = df["concentration"].apply(
    lambda x: "unstained" if str(x).lower() == "unstained" else x
)

# Force parameter columns numeric
for p in PARAMS_TO_PLOT:
    df[p] = pd.to_numeric(df[p], errors="coerce")

# -----------------------------
# Ordering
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
    except Exception:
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
# Media
# -----------------------------
media_levels = df["media"].dropna().unique().tolist()
media_lookup = {str(m).strip().upper(): m for m in media_levels}

if "NORM" not in media_lookup:
    raise ValueError("Could not find a media level called 'NORM'.")

norm_label = media_lookup["NORM"]
comparison_media = [m for m in media_levels if str(m).strip().upper() != "NORM"]

if len(comparison_media) == 0:
    raise ValueError("No comparison media found besides NORM.")

print("\nComparison media against NORM:")
for m in comparison_media:
    print(" -", m)

# -----------------------------
# Layout
# -----------------------------
n_conc = len(conc_order)
n_media = len(comparison_media)

gap_between_minutes = 1.8
bar_group_width = 0.8
bar_width = bar_group_width / max(n_media, 1)

def base_x(minute, conc):
    mi = minutes_order.index(minute)
    ci = conc_order.index(conc)
    return mi * (n_conc + gap_between_minutes) + ci

def media_offset(media):
    j = comparison_media.index(media)
    return (j - (n_media - 1) / 2) * bar_width

def format_x_axis():
    minute_centers = [
        mi * (n_conc + gap_between_minutes) + (n_conc - 1) / 2
        for mi in range(len(minutes_order))
    ]

    plt.xticks(minute_centers, [f"{int(m)} min" for m in minutes_order])
    plt.xlabel("Minutes (concentrations grouped within each minute)")

    for mi in range(1, len(minutes_order)):
        boundary = mi * (n_conc + gap_between_minutes) - (gap_between_minutes / 2)
        plt.axvline(boundary, linewidth=1)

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

def get_star(p):
    if pd.isna(p):
        return ""
    elif p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return ""

# -----------------------------
# Colors
# -----------------------------
REP_COLOR_MAP = {
    "1": "black",
    "2": "gray",
    "3": "darkgray",
}

round_levels_all = sorted([str(r) for r in df["round"].dropna().unique().tolist()])
ROUND_COLOR_CYCLE = [
    "black", "dimgray", "gray", "darkgray",
    "tab:blue", "tab:orange", "tab:green", "tab:red",
    "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan"
]
ROUND_COLOR_MAP = {
    rnd: ROUND_COLOR_CYCLE[i % len(ROUND_COLOR_CYCLE)]
    for i, rnd in enumerate(round_levels_all)
}

# -----------------------------
# Helper: compute rep-level log2FC vs NORM
# -----------------------------
def compute_rep_level_log2fc(df_in, param):
    """
    Returns rep-level log2FC values:
    log2(comparison_media / NORM)
    matched within round, minutes, concentration, rep
    """
    d0 = df_in.dropna(subset=["round", "minutes", "concentration", "media", "rep", param]).copy()

    # average raw values within each rep first
    rep_means = (
        d0.groupby(["round", "minutes", "concentration", "media", "rep"])[param]
          .mean()
          .reset_index(name="value")
    )

    # pivot media wide
    wide = (
        rep_means.pivot_table(
            index=["round", "minutes", "concentration", "rep"],
            columns="media",
            values="value",
            aggfunc="mean"
        )
        .reset_index()
    )

    # Find actual NORM column
    norm_cols = [c for c in wide.columns if str(c).strip().upper() == "NORM"]
    if len(norm_cols) != 1:
        raise ValueError(f"Expected exactly one NORM column after pivot, got: {norm_cols}")
    norm_col = norm_cols[0]

    out = []
    for media in comparison_media:
        if media not in wide.columns:
            print(f"Warning: media '{media}' not present after pivot for param '{param}'. Skipping.")
            continue

        tmp = wide[["round", "minutes", "concentration", "rep", norm_col, media]].copy()
        tmp = tmp.rename(columns={norm_col: "norm_value", media: "media_value"})

        tmp["log2fc"] = np.where(
            (tmp["norm_value"] > 0) & (tmp["media_value"] > 0),
            np.log2(tmp["media_value"] / tmp["norm_value"]),
            np.nan
        )

        tmp["comparison_media"] = media
        tmp["parameter"] = param
        out.append(tmp)

    if len(out) == 0:
        return pd.DataFrame(columns=[
            "round", "minutes", "concentration", "rep",
            "norm_value", "media_value", "log2fc",
            "comparison_media", "parameter"
        ])

    return pd.concat(out, ignore_index=True)

# -----------------------------
# Main loop
# -----------------------------
for param in PARAMS_TO_PLOT:
    print(f"\nProcessing {param}...")

    rep_fc = compute_rep_level_log2fc(df, param)

    safe_param = param.replace(" ", "_").replace("/", "_")

    # Save rep-level table
    rep_fc.to_csv(
        os.path.join(table_dir, f"{safe_param}_rep_level_log2fc.csv"),
        index=False
    )

    # =========================================================
    # 1) PER-ROUND PLOTS
    # =========================================================
    for rnd in sorted(rep_fc["round"].dropna().unique().tolist()):
        dfr = rep_fc[rep_fc["round"] == rnd].copy()

        # summarize across reps within round
        g_round = (
            dfr.groupby(["minutes", "concentration", "comparison_media"])["log2fc"]
               .agg(mean="mean", std="std", n="count")
               .reset_index()
        )
        g_round["sem"] = g_round["std"] / np.sqrt(g_round["n"].clip(lower=1))

        plt.figure(figsize=(13, 5))

        # Bars
        for media in comparison_media:
            gm = g_round[g_round["comparison_media"] == media]
            xs, means, sems = [], [], []

            for m in minutes_order:
                for c in conc_order:
                    row = gm[(gm["minutes"] == m) & (gm["concentration"] == c)]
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
                    label=f"{media} vs NORM",
                )

        # Rep dots
        rng = np.random.default_rng(0)

        for media in comparison_media:
            dm = dfr[dfr["comparison_media"] == media].copy()

            for _, row in dm.iterrows():
                m = row["minutes"]
                c = row["concentration"]
                rep = row["rep"]

                if pd.isna(m) or m not in minutes_order or c not in conc_order:
                    continue
                if pd.isna(row["log2fc"]):
                    continue

                x0 = base_x(m, c) + media_offset(media)
                jitter = rng.uniform(-bar_width * 0.25, bar_width * 0.25)
                color = REP_COLOR_MAP.get(rep, "gray")

                plt.scatter(
                    x0 + jitter,
                    row["log2fc"],
                    s=35,
                    color=color,
                    edgecolor="black",
                    linewidth=0.5,
                    zorder=3,
                )

        plt.axhline(0, linestyle="--", linewidth=1)
        format_x_axis()
        plt.ylabel(f"log2FC vs NORM ({param})")
        plt.title(f"{param} | log2FC vs NORM | Round {rnd}")
        plt.tight_layout()
        plt.legend(title="comparison", frameon=False, ncol=min(4, len(comparison_media)))

        filename = f"{safe_param}_log2FC_vs_NORM_Round_{rnd}.png"
        plt.savefig(
            os.path.join(per_round_dir, filename),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    # =========================================================
    # 2) ROUND-AVERAGED PLOTS
    # =========================================================
    # round mean of rep-level log2FC
    round_g = (
        rep_fc.groupby(["minutes", "concentration", "comparison_media", "round"])["log2fc"]
              .mean()
              .reset_index(name="round_mean")
    )

    # summary across rounds
    g = (
        round_g.groupby(["minutes", "concentration", "comparison_media"])["round_mean"]
               .agg(mean="mean", std="std", n="count")
               .reset_index()
    )
    g["sem"] = g["std"] / np.sqrt(g["n"].clip(lower=1))

    # save tables
    round_g.to_csv(
        os.path.join(table_dir, f"{safe_param}_round_means_log2fc.csv"),
        index=False
    )
    g.to_csv(
        os.path.join(table_dir, f"{safe_param}_summary_log2fc.csv"),
        index=False
    )

    # -----------------------------
    # Stats: one-sample t-test vs 0 on round means
    # -----------------------------
    stats_rows = []

    for (m, c, media), subdf in round_g.groupby(["minutes", "concentration", "comparison_media"]):
        values = subdf["round_mean"].dropna().values

        if len(values) < 2:
            stats_rows.append({
                "minutes": m,
                "concentration": c,
                "comparison_media": media,
                "n_rounds": len(values),
                "mean_log2fc": np.mean(values) if len(values) > 0 else np.nan,
                "pval": np.nan,
            })
            continue

        tstat, pval = ttest_1samp(values, 0)

        stats_rows.append({
            "minutes": m,
            "concentration": c,
            "comparison_media": media,
            "n_rounds": len(values),
            "mean_log2fc": np.mean(values),
            "pval": pval,
        })

    stats_df = pd.DataFrame(stats_rows)
    stats_df["padj"] = np.nan
    stats_df["significant"] = False

    valid_mask = stats_df["pval"].notna()
    if valid_mask.sum() > 0:
        reject, pvals_corrected, _, _ = multipletests(
            stats_df.loc[valid_mask, "pval"],
            method="fdr_bh"
        )
        stats_df.loc[valid_mask, "padj"] = pvals_corrected
        stats_df.loc[valid_mask, "significant"] = reject

    stats_df.to_csv(
        os.path.join(table_dir, f"{safe_param}_log2fc_stats.csv"),
        index=False
    )

    # -----------------------------
    # Plot round-averaged bars
    # -----------------------------
    plt.figure(figsize=(13, 5))

    # Bars
    for media in comparison_media:
        gm = g[g["comparison_media"] == media]
        xs, means, sems = [], [], []

        for m in minutes_order:
            for c in conc_order:
                row = gm[(gm["minutes"] == m) & (gm["concentration"] == c)]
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
                label=f"{media} vs NORM",
            )

    # Round dots
    rng = np.random.default_rng(0)

    for media in comparison_media:
        dm = round_g[round_g["comparison_media"] == media].copy()

        for _, row in dm.iterrows():
            m = row["minutes"]
            c = row["concentration"]
            rnd = str(row["round"])

            if pd.isna(m) or m not in minutes_order or c not in conc_order:
                continue
            if pd.isna(row["round_mean"]):
                continue

            x0 = base_x(m, c) + media_offset(media)
            jitter = rng.uniform(-bar_width * 0.25, bar_width * 0.25)
            color = ROUND_COLOR_MAP.get(rnd, "gray")

            plt.scatter(
                x0 + jitter,
                row["round_mean"],
                s=40,
                color=color,
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )

    plt.axhline(0, linestyle="--", linewidth=1)

    # -----------------------------
    # Add significance stars
    # -----------------------------
    ymin, ymax = plt.ylim()
    yrange = ymax - ymin if ymax > ymin else 1

    for _, row in stats_df.iterrows():
        m = row["minutes"]
        c = row["concentration"]
        media = row["comparison_media"]
        padj = row["padj"]

        if pd.isna(m) or m not in minutes_order or c not in conc_order:
            continue

        star = get_star(padj)
        if star == "":
            continue

        bar_row = g[
            (g["minutes"] == m) &
            (g["concentration"] == c) &
            (g["comparison_media"] == media)
        ]

        if bar_row.empty:
            continue

        mean_val = bar_row["mean"].iloc[0]
        sem_val = bar_row["sem"].iloc[0]
        if pd.isna(sem_val):
            sem_val = 0

        x = base_x(m, c) + media_offset(media)

        if mean_val >= 0:
            y = mean_val + sem_val + 0.04 * yrange
            va = "bottom"
        else:
            y = mean_val - sem_val - 0.04 * yrange
            va = "top"

        plt.text(
            x,
            y,
            star,
            ha="center",
            va=va,
            fontsize=12,
            fontweight="bold",
        )

    format_x_axis()
    plt.ylabel(f"log2FC vs NORM ({param})")
    plt.title(f"{param} | log2FC vs NORM | Averaged Across Rounds")
    plt.tight_layout()
    plt.legend(title="comparison", frameon=False, ncol=min(4, len(comparison_media)))

    filename = f"{safe_param}_log2FC_vs_NORM_Averaged_Across_Rounds.png"
    plt.savefig(
        os.path.join(avg_round_dir, filename),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

print("\nDone.")
print(f"Per-round plots saved to: {per_round_dir}")
print(f"Round-averaged plots saved to: {avg_round_dir}")
print(f"Tables saved to: {table_dir}")