#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Peptide-length distribution across selected libraries.

Default:
  - Input: Excel workbook
  - Libraries: Read_fraction in R0 and Read_fraction in R1-Jurkat T
  - Metric: read_fraction (sum read fractions for each peptide length, then normalize)
  - Outputs: PNG / SVG / PDF + per-library summary CSV + combined summary CSV

Requirements:
    pip install pandas numpy matplotlib openpyxl
"""

from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# =============================================================================
# 1. USER SETTINGS
# =============================================================================

# ---- Input / output ----
INPUT_EXCEL = r"G:\software\OneDrive\Postdoc_GIBH\primer and gene and sequencing\HTseq\AAVpeplib\AAV_peplib_analysis\family_distribution.xlsx"
SHEET_NAME = "fraction"                 # 0 = first sheet; or use a sheet name, e.g. "Sheet1"
OUTPUT_DIR = r"G:\software\OneDrive\Postdoc_GIBH\primer and gene and sequencing\HTseq\AAVpeplib\AAV_peplib_analysis\peptide_length_distribution"

# ---- Column names ----
LENGTH_COLUMN = "Pep_Length"

# Use the exact Excel column names here.
# Example: plot only R0 and R1-Jurkat T:
SELECTED_LIBRARIES = [
    "Read_fraction in Peptide plasmid",
    "Read_fraction in R0",
    "Read_fraction in R1-Jurkat T",
    "Read_fraction in R2-CD4",
#    "Read_fraction in R2-CD8",
#    "Read_fraction in R1-Raji B",
#    "Read_fraction in R2-B"
]

# To plot all libraries automatically, set:
# SELECTED_LIBRARIES = "ALL"

# ---- Distribution definition ----
# "read_fraction": sum read fraction of all variants at each length, normalized
#                  within each library. Recommended for abundance distribution.
# "variant_count": number of variants at each length / total number of variants.
DISTRIBUTION_MODE = "read_fraction"

# For read_fraction mode:
# False = remove rows with zero abundance in a given library before calculating.
# True  = retain them (they do not change weighted distribution, but are counted
#         in the raw variant-count column of the summary).
INCLUDE_ZERO_ABUNDANCE_ROWS = True

# ---- Plot appearance ----
FIGURE_SIZE = (8.2, 5.6)
FIGURE_DPI = 600

# CNS/Nature-inspired, colorblind-conscious palette.
# Colors are assigned in the order of SELECTED_LIBRARIES.
PALETTE = [
    "#3C5488",  # muted navy blue
    "#E64B35",  # vermilion
    "#00A087",  # teal green
    "#4DBBD5",  # cyan
    "#F39B7F",  # salmon
    "#8491B4",  # slate
    "#91D1C2",  # pale teal
    "#DC0000",  # red
    "#7E6148",  # brown
    "#B09C85",  # taupe
]

LINE_WIDTH = 2.5
MARKER_SIZE = 6.0
MARKER_EDGE_WIDTH = 0.8
LINE_ALPHA = 0.95

# Optional smoothing is deliberately disabled by default.
# Peptide length is discrete; the default plot connects observed integer lengths.
SHOW_UNOBSERVED_LENGTHS = True
Y_AXIS_AS_PERCENT = True
Y_AXIS_MINIMUM = 0.0

PLOT_TITLE = "Peptide length distribution"
X_AXIS_LABEL = "Peptide length (aa)"
Y_AXIS_LABEL = "Fraction of library"

# Set to None for automatic limits, or e.g. (8, 35).
X_AXIS_LIMITS = None

# ---- Export ----
SAVE_PNG = True
SAVE_SVG = True
SAVE_PDF = True
SAVE_SUMMARY_CSV = True

PNG_FILENAME = "peptide_length_distribution.png"
SVG_FILENAME = "peptide_length_distribution.svg"
PDF_FILENAME = "peptide_length_distribution.pdf"
SUMMARY_FILENAME = "peptide_length_distribution_summary.csv"


# =============================================================================
# 2. HELPERS
# =============================================================================

def log(message):
    print(f"[INFO] {message}", flush=True)


def warn(message):
    print(f"[WARNING] {message}", flush=True)


def safe_filename(text):
    """Convert a library column name to a filesystem-safe filename."""
    text = str(text).strip()
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    return text.strip("_") or "library"


def load_excel(path, sheet_name):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input Excel file does not exist: {path}")

    log(f"Reading Excel: {path}")
    log(f"Worksheet: {sheet_name!r}")
    df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")

    # Remove accidental whitespace around column headers.
    original_columns = list(df.columns)
    df.columns = [str(c).strip() for c in df.columns]

    if original_columns != list(df.columns):
        log("Trimmed leading/trailing whitespace from column headers.")

    log(f"Loaded {len(df):,} rows and {len(df.columns):,} columns.")
    log("Available columns:")
    for col in df.columns:
        print(f"    - {col}", flush=True)

    return df


def resolve_libraries(df, selected_libraries):
    """Resolve user-selected library columns, allowing 'ALL'."""
    if isinstance(selected_libraries, str) and selected_libraries.upper() == "ALL":
        candidates = [
            c for c in df.columns
            if c.lower().startswith("read_fraction in".lower())
        ]
        if not candidates:
            raise ValueError(
                "SELECTED_LIBRARIES='ALL', but no columns beginning with "
                "'Read_fraction in' were found."
            )
        return candidates

    if not isinstance(selected_libraries, (list, tuple)) or not selected_libraries:
        raise ValueError("SELECTED_LIBRARIES must be a non-empty list or 'ALL'.")

    # Match exact names first; if only capitalization differs, accept that too.
    lower_to_actual = {str(c).lower(): c for c in df.columns}
    resolved = []
    missing = []

    for requested in selected_libraries:
        requested = str(requested).strip()
        if requested in df.columns:
            actual = requested
        elif requested.lower() in lower_to_actual:
            actual = lower_to_actual[requested.lower()]
            log(f"Resolved column capitalization: {requested!r} -> {actual!r}")
        else:
            missing.append(requested)
            continue

        if actual not in resolved:
            resolved.append(actual)

    if missing:
        raise KeyError(
            "The following selected library columns were not found:\n  - "
            + "\n  - ".join(missing)
            + "\nPlease copy the exact column names from the Excel header."
        )

    return resolved


def prepare_numeric_data(df, length_column, library_columns):
    """Convert length and abundance columns to numeric values."""
    if length_column not in df.columns:
        raise KeyError(
            f"Length column {length_column!r} was not found. "
            f"Available columns: {list(df.columns)}"
        )

    work = df[[length_column] + library_columns].copy()
    work[length_column] = pd.to_numeric(work[length_column], errors="coerce")

    invalid_length = work[length_column].isna().sum()
    if invalid_length:
        warn(f"Removing {invalid_length:,} rows with missing/non-numeric peptide length.")
        work = work.dropna(subset=[length_column])

    # Peptide length should be integer-valued.
    non_integer = ~np.isclose(work[length_column] % 1, 0)
    if non_integer.any():
        warn(
            f"Found {int(non_integer.sum()):,} non-integer peptide lengths; "
            "these rows will be removed."
        )
        work = work.loc[~non_integer].copy()

    work[length_column] = work[length_column].astype(int)

    for col in library_columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")
        n_missing = int(work[col].isna().sum())
        if n_missing:
            warn(f"{col}: {n_missing:,} missing/non-numeric values set to zero.")
            work[col] = work[col].fillna(0.0)

        # Tiny negative values are not valid read fractions.
        n_negative = int((work[col] < 0).sum())
        if n_negative:
            warn(f"{col}: found {n_negative:,} negative values; setting them to zero.")
            work.loc[work[col] < 0, col] = 0.0

    return work


def calculate_distribution(df, length_column, library_column, mode):
    """
    Return one row per peptide length.

    In read_fraction mode, the sum of the selected library's read fractions
    across variants at a given length is normalized by the total read fraction.
    """
    values = df[library_column].astype(float)
    positive_mask = values > 0

    if mode == "read_fraction":
        if INCLUDE_ZERO_ABUNDANCE_ROWS:
            data = df
        else:
            data = df.loc[positive_mask]

        total = float(data[library_column].sum())
        if total <= 0:
            raise ValueError(
                f"{library_column}: total read fraction is zero; "
                "cannot calculate a read-weighted distribution."
            )

        grouped = (
            data.groupby(length_column, as_index=False)[library_column]
            .sum()
            .rename(columns={library_column: "Raw_Read_Fraction_Sum"})
        )
        grouped["Distribution_Fraction"] = grouped["Raw_Read_Fraction_Sum"] / total
        grouped["Total_Read_Fraction"] = total
        grouped["Variant_Count"] = (
            data.groupby(length_column)[library_column].size().reindex(
                grouped[length_column]
            ).to_numpy()
        )
        grouped["Positive_Abundance_Variant_Count"] = (
            data.loc[data[library_column] > 0]
            .groupby(length_column)
            .size()
            .reindex(grouped[length_column], fill_value=0)
            .to_numpy()
        )

    elif mode == "variant_count":
        data = df.loc[positive_mask].copy()
        if data.empty:
            raise ValueError(
                f"{library_column}: no rows with positive abundance. "
                "Cannot calculate variant-count distribution using positive variants."
            )

        grouped = (
            data.groupby(length_column, as_index=False)
            .size()
            .rename(columns={"size": "Variant_Count"})
        )
        total = int(grouped["Variant_Count"].sum())
        grouped["Distribution_Fraction"] = grouped["Variant_Count"] / total
        grouped["Raw_Read_Fraction_Sum"] = (
            data.groupby(length_column)[library_column]
            .sum()
            .reindex(grouped[length_column])
            .to_numpy()
        )
        grouped["Total_Read_Fraction"] = float(data[library_column].sum())
        grouped["Positive_Abundance_Variant_Count"] = grouped["Variant_Count"]

    else:
        raise ValueError(
            "DISTRIBUTION_MODE must be either 'read_fraction' or 'variant_count'."
        )

    grouped.insert(0, "Library", library_column)
    if length_column != "Pep_Length":
        grouped = grouped.rename(columns={length_column: "Pep_Length"})

    return grouped.sort_values("Pep_Length").reset_index(drop=True)


def build_plot_table(distributions, selected_libraries):
    """Build a common length grid so all curves use the same x coordinates."""
    all_lengths = sorted({
        int(length)
        for table in distributions.values()
        for length in table["Pep_Length"].tolist()
    })

    if not all_lengths:
        raise ValueError("No valid peptide lengths were available for plotting.")

    if SHOW_UNOBSERVED_LENGTHS:
        length_grid = list(range(min(all_lengths), max(all_lengths) + 1))
    else:
        length_grid = all_lengths

    plot_df = pd.DataFrame({"Pep_Length": length_grid})

    for library in selected_libraries:
        table = distributions[library][["Pep_Length", "Distribution_Fraction"]]
        plot_df = plot_df.merge(
            table.rename(columns={"Distribution_Fraction": library}),
            on="Pep_Length",
            how="left",
        )
        plot_df[library] = plot_df[library].fillna(0.0)

    return plot_df


def configure_matplotlib():
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 11,
        "axes.labelsize": 13,
        "axes.titlesize": 15,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "axes.linewidth": 1.1,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def plot_distributions(plot_df, selected_libraries, output_dir):
    configure_matplotlib()

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, constrained_layout=False)

    for i, library in enumerate(selected_libraries):
        color = PALETTE[i % len(PALETTE)]
        y = plot_df[library].to_numpy(dtype=float)

        ax.plot(
            plot_df["Pep_Length"],
            y,
            color=color,
            linewidth=LINE_WIDTH,
            alpha=LINE_ALPHA,
            marker="o",
            markersize=MARKER_SIZE,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=MARKER_EDGE_WIDTH,
            label=library,
            zorder=3 + i,
        )

    ax.set_title(PLOT_TITLE, pad=14, fontweight="semibold")
    ax.set_xlabel(X_AXIS_LABEL, labelpad=9)
    ax.set_ylabel(Y_AXIS_LABEL, labelpad=9)

    if Y_AXIS_AS_PERCENT:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=1))

    ax.set_ylim(bottom=Y_AXIS_MINIMUM)
    if X_AXIS_LIMITS is not None:
        ax.set_xlim(*X_AXIS_LIMITS)
    else:
        xmin = int(plot_df["Pep_Length"].min())
        xmax = int(plot_df["Pep_Length"].max())
        ax.set_xlim(xmin - 0.5, xmax + 0.5)

    ax.set_xticks(sorted(plot_df["Pep_Length"].unique()))
    ax.tick_params(axis="x", rotation=0)

    # Light horizontal guides; no vertical grid to keep the plot uncluttered.
    ax.grid(axis="y", color="#D9DDE3", linewidth=0.8, alpha=0.75)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)

    # Remove top/right spines for a clean journal-style appearance.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Keep the legend outside the data region when there are many libraries.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=min(3, len(selected_libraries)),
        frameon=False,
        handlelength=2.6,
        columnspacing=1.6,
        handletextpad=0.6,
    )

    fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.27)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if SAVE_PNG:
        path = output_dir / PNG_FILENAME
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", pad_inches=0.12)
        log(f"Saved PNG: {path}")

    if SAVE_SVG:
        path = output_dir / SVG_FILENAME
        fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
        log(f"Saved SVG: {path}")

    if SAVE_PDF:
        path = output_dir / PDF_FILENAME
        fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
        log(f"Saved PDF: {path}")

    plt.show()
    plt.close(fig)


# =============================================================================
# 3. MAIN
# =============================================================================

def main():
    log("=" * 72)
    log("Peptide length distribution analysis started")
    log(f"Distribution mode: {DISTRIBUTION_MODE}")
    log("=" * 72)

    df = load_excel(INPUT_EXCEL, SHEET_NAME)
    libraries = resolve_libraries(df, SELECTED_LIBRARIES)

    log("Selected libraries:")
    for library in libraries:
        log(f"  - {library}")

    work = prepare_numeric_data(df, LENGTH_COLUMN, libraries)

    distributions = {}
    summary_parts = []

    for i, library in enumerate(libraries, start=1):
        log("-" * 64)
        log(f"[{i}/{len(libraries)}] Calculating distribution: {library}")

        result = calculate_distribution(
            work,
            length_column=LENGTH_COLUMN,
            library_column=library,
            mode=DISTRIBUTION_MODE,
        )
        distributions[library] = result
        summary_parts.append(result)

        fraction_sum = result["Distribution_Fraction"].sum()
        log(
            f"  Unique peptide lengths: {result['Pep_Length'].nunique()}\n"
            f"  Distribution fraction sum: {fraction_sum:.8f}"
        )

        if not np.isclose(fraction_sum, 1.0, atol=1e-6):
            warn(
                f"{library}: distribution fractions sum to {fraction_sum:.8f}, "
                "rather than 1. Check the input values."
            )

    summary = pd.concat(summary_parts, ignore_index=True)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    if SAVE_SUMMARY_CSV:
        summary_path = output_dir / SUMMARY_FILENAME
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
        log(f"Saved combined summary CSV: {summary_path}")

        # Also save an individual CSV for each selected library.
        for library, table in distributions.items():
            one_path = output_dir / (
                f"length_distribution_{safe_filename(library)}.csv"
            )
            table.to_csv(one_path, index=False, encoding="utf-8-sig")
            log(f"Saved library summary: {one_path}")

    plot_df = build_plot_table(distributions, libraries)
    log(f"Plotting {len(libraries)} library curve(s).")
    log(
        f"Peptide length range: "
        f"{plot_df['Pep_Length'].min()}–{plot_df['Pep_Length'].max()} aa"
    )

    plot_distributions(plot_df, libraries, output_dir)

    log("=" * 72)
    log("Analysis completed successfully.")
    log(f"Output directory: {output_dir.resolve()}")
    log("=" * 72)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n[FATAL ERROR]", str(exc), file=sys.stderr, flush=True)
        raise
