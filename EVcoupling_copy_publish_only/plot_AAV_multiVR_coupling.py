# -*- coding: utf-8 -*-
"""
AAV multi-VR evolutionary coupling heatmap
Windows / PyCharm compatible.

Creates one combined lower-triangular matrix in this order:
VR-IV -> VR-V -> VR-VIII.

Input:
  1) Preferred: output/all_reference_coordinate_couplings.csv
     Required columns: ref_i, ref_j, score
     Optional columns: aa_i_ref, aa_j_ref
  2) Alternative: output/all_VR_intra_inter_couplings.csv
     Required columns: ref_i, ref_j, score
  3) AAV2 full-length VP1 reference FASTA
  4) Three exact AAV2 VR motifs below (or edit them to match your reference)

Outputs:
  combined_VR_coupling_heatmap.png / .pdf
  combined_VR_coupling_matrix.csv
  combined_VR_top_pairs.csv
  combined_VR_region_summary.csv

Interpretation:
  The score is a family-level statistical evolutionary coupling score
  (e.g. APC-corrected Frobenius norm), NOT a per-sequence score, H-bond energy,
  or direct proof of physical contact.
"""

from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle
from Bio import SeqIO


# ========================= USER SETTINGS =========================



# Use absolute Windows paths, or paths relative to this .py file.
PROJECT_DIR = Path(__file__).resolve().parent

REGION_COORDINATES_CSV = (PROJECT_DIR / "output" / "VR_region_reference_coordinates.csv")

# Must point to the output_dir configured in run_vr_coupling_ultimate.py
COUPLING_CSV = PROJECT_DIR / "output" / "all_reference_coordinate_couplings.csv"

# Fallback: only contains pairs within the selected VRs
ALTERNATIVE_COUPLING_CSV = (
    PROJECT_DIR / "output" / "all_VR_intra_inter_couplings.csv"
)
#reference FASTA 的 ID，不是 MSA 中 AAV2 那一行的 ID。
REFERENCE_FASTA = PROJECT_DIR / "input" / "AAV2_VP1_reference.fa"

# Must match the first token in the FASTA header:
# >AAV2_VP1_reference1 (735 aa)
REFERENCE_ID = "AAV2_VP1_reference"

# Exact motifs supplied for AAV2. They must occur exactly once in the reference.
VR_MOTIFS = {
    "VR-IV": "GSVSTNLQRGNRQAATADV",
    "VR-V": "KTSADNNNSEYSWTGATKY",
    "VR-VIII": "YLSRTNTPSGTTTQSRLQFSQ",
}

# Optional fallback: validated 1-based inclusive coordinates in the AAV2 VP1
# reference. Keep values as None to use exact motif matching. Only fill these
# after independently checking the reference sequence / annotation.
# Example format (DO NOT copy these example numbers):
# VR_COORDS = {"VR-IV": (start, end), "VR-V": (start, end),
#              "VR-VIII": (start, end)}
VR_COORDS = {
    "VR-IV": None,
    "VR-V": None,
    "VR-VIII": None,
}

# Desired concatenation order. Do not change unless intentionally changing figure order.
REGION_ORDER = ["VR-IV", "VR-V", "VR-VIII"]

OUTPUT_DIR = PROJECT_DIR / "coupling_heatmap_output"

# Annotate and outline the strongest X% of residue pairs.
# 5 means annotate approximately the top 5% of all displayed pairs.
ANNOTATE_TOP_PERCENT = 5.0

# Set to a number (e.g. 1.5) to annotate every pair >= this raw score instead.
# Leave as None to use percentile threshold.
ANNOTATE_ABOVE_SCORE = None

# Robust upper color limit. 99.5 means clip color scale at the 99.5th percentile.
COLOR_VMAX_PERCENTILE = 99.5

# Figure appearance
FIGURE_WIDTH = 15.5
FIGURE_HEIGHT = 14.5
FIGURE_DPI = 400
SHOW_AA_AND_POSITION = True
SHOW_REGION_BANDS = True

# A restrained CNS / Cell-style green palette:
# near-white -> pale sage -> medium olive -> deep forest green.
PALETTE = ["#FBFCF8", "#E8EEDC", "#C9D8AE", "#91AD70", "#557A43", "#294D32"]

# Region colors for annotation bars and labels.
REGION_COLORS = {
    "VR-IV": "#168C8C",   # teal
    "VR-V": "#D99A27",    # amber
    "VR-VIII": "#8064A2", # muted purple
}


# ========================= HELPER FUNCTIONS =========================

def log(message):
    print(f"[VR-HEATMAP] {message}", flush=True)


def read_reference_fasta(path, record_id):
    if not path.exists():
        raise FileNotFoundError(
            f"Reference FASTA not found: {path}\n"
            "Edit REFERENCE_FASTA at the top of this script."
        )
    records = list(SeqIO.parse(str(path), "fasta"))
    if not records:
        raise ValueError(f"No FASTA records in {path}")

    selected = None
    for rec in records:
        if rec.id == record_id:
            selected = rec
            break

    if selected is None:
        available = [r.id for r in records]
        if len(records) == 1:
            log(f"REFERENCE_ID '{record_id}' not found; using the only FASTA record: {available[0]}")
            selected = records[0]
        else:
            raise ValueError(
                f"REFERENCE_ID '{record_id}' not found. Available IDs: {available}"
            )

    seq = str(selected.seq).upper().replace("-", "").replace(".", "")
    if any(x not in "ACDEFGHIKLMNPQRSTVWY" for x in seq):
        bad = sorted(set(seq) - set("ACDEFGHIKLMNPQRSTVWY"))
        raise ValueError(f"Reference contains ambiguous/nonstandard symbols: {bad}")
    return selected.id, seq


def find_motif(reference, motif, region):
    starts = [m.start() for m in re.finditer(f"(?={re.escape(motif)})", reference)]
    if len(starts) != 1:
        raise ValueError(
            f"{region}: motif '{motif}' found {len(starts)} times in reference. "
            "Check that this is the correct full-length AAV2 VP1 reference and motif."
        )
    start0 = starts[0]
    # 1-based inclusive reference coordinates
    return start0 + 1, start0 + len(motif)



def load_couplings(reference):
    """
    Load coupling scores exported by run_vr_coupling_ultimate.py.

    Preferred input:
        all_reference_coordinate_couplings.csv

    Alternative:
        all_VR_intra_inter_couplings.csv

    Coordinates used for plotting:
        AAV2_VP1_i / AAV2_VP1_j

    Coupling score:
        plmc_score

    Amino-acid validation:
        reference_AA_i / reference_AA_j
    """

    path = (
        COUPLING_CSV
        if COUPLING_CSV.exists()
        else ALTERNATIVE_COUPLING_CSV
    )

    if not path.exists():
        raise FileNotFoundError(
            "Could not find coupling output files:\n"
            f"  {COUPLING_CSV}\n"
            f"  {ALTERNATIVE_COUPLING_CSV}\n"
            "Check output_dir in the upstream configuration."
        )

    log(f"Reading coupling table: {path}")

    df = pd.read_csv(path)

    required = [
        "AAV2_VP1_i",
        "AAV2_VP1_j",
        "plmc_score",
        "reference_AA_i",
        "reference_AA_j",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    # Rename to a unified internal format used by the plotting code.
    df = df.rename(columns={
        "AAV2_VP1_i": "ref_i",
        "AAV2_VP1_j": "ref_j",
        "plmc_score": "score",
        "reference_AA_i": "aa_i_ref",
        "reference_AA_j": "aa_j_ref",
    })

    # Numeric validation.
    for col in ["ref_i", "ref_j", "score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n_before = len(df)

    df = df.dropna(
        subset=["ref_i", "ref_j", "score"]
    ).copy()

    if len(df) != n_before:
        log(
            f"WARNING: removed {n_before - len(df)} rows "
            "with missing/non-numeric coordinates or scores."
        )

    # Reference coordinates must be integer, 1-based VP1 positions.
    for col in ["ref_i", "ref_j"]:
        values = df[col].to_numpy()

        if not np.all(np.isclose(values, np.round(values))):
            raise ValueError(
                f"Non-integer reference coordinates found in {col}."
            )

        df[col] = np.round(df[col]).astype(int)

    # Remove diagonal pairs.
    df = df[df["ref_i"] != df["ref_j"]].copy()

    # Strict coordinate range validation.
    invalid = (
        (df["ref_i"] < 1)
        | (df["ref_j"] < 1)
        | (df["ref_i"] > len(reference))
        | (df["ref_j"] > len(reference))
    )

    if invalid.any():
        examples = df.loc[
            invalid,
            ["ref_i", "ref_j", "score"]
        ].head(10)

        raise ValueError(
            "Coupling coordinates are outside the AAV2 VP1 reference "
            f"range 1-{len(reference)}.\n"
            f"{examples.to_string(index=False)}\n"
            "Do not plot until coordinate mapping is resolved."
        )

    # Validate reference amino-acid identities.
    for pos_col, aa_col in [
        ("ref_i", "aa_i_ref"),
        ("ref_j", "aa_j_ref"),
    ]:

        observed = (
            df[aa_col]
            .astype(str)
            .str.upper()
            .str.strip()
        )

        expected = df[pos_col].map(
            lambda p: reference[int(p) - 1]
        )

        mismatch = observed != expected

        if mismatch.any():
            examples = df.loc[
                mismatch,
                [pos_col, aa_col]
            ].head(10).copy()

            examples["expected_AAV2_AA"] = (
                expected.loc[mismatch].head(10).values
            )

            raise ValueError(
                f"Reference amino-acid mismatch in {aa_col}.\n"
                f"{examples.to_string(index=False)}"
            )

    # Normalize pair orientation and average duplicated records.
    df["p1"] = np.minimum(df["ref_i"], df["ref_j"])
    df["p2"] = np.maximum(df["ref_i"], df["ref_j"])

    df = (
        df.groupby(["p1", "p2"], as_index=False)["score"]
        .mean()
        .rename(columns={
            "p1": "ref_i",
            "p2": "ref_j"
        })
    )

    if df.empty:
        raise ValueError(
            "No valid non-diagonal coupling pairs remain."
        )

    log(f"Loaded {len(df):,} unique residue pairs.")
    log("AAV2 VP1 coordinate validation passed.")
    log("Reference amino-acid validation passed.")

    return df, path



def build_region_positions(reference):

    if not REGION_COORDINATES_CSV.exists():
        raise FileNotFoundError(
            f"Missing upstream VR coordinate file: "
            f"{REGION_COORDINATES_CSV}"
        )

    df = pd.read_csv(REGION_COORDINATES_CSV)

    required = [
        "region",
        "AAV2_VP1_position_1based",
        "reference_AA",
    ]

    missing = [x for x in required if x not in df.columns]

    if missing:
        raise ValueError(
            f"Missing columns in VR coordinate file: {missing}"
        )

    region_info = {}

    for region in REGION_ORDER:

        sub = df[df["region"] == region].copy()

        if sub.empty:
            raise ValueError(
                f"No coordinates found for {region}"
            )

        sub = sub.sort_values("AAV2_VP1_position_1based")

        positions = (
            sub["AAV2_VP1_position_1based"]
            .astype(int)
            .tolist()
        )

        aas = (
            sub["reference_AA"]
            .astype(str)
            .str.upper()
            .tolist()
        )

        # Check that the upstream coordinate table matches this FASTA.
        expected_aas = [
            reference[p - 1] for p in positions
        ]

        if aas != expected_aas:
            raise ValueError(
                f"{region}: amino-acid mismatch between "
                "VR_region_reference_coordinates.csv "
                "and the supplied reference FASTA."
            )

        # Ensure positions form a continuous interval.
        if positions != list(
            range(positions[0], positions[-1] + 1)
        ):
            raise ValueError(
                f"{region}: non-contiguous VP1 coordinates."
            )

        region_info[region] = {
            "start": positions[0],
            "end": positions[-1],
            "positions": positions,
            "aas": aas,
            "motif": "".join(aas),
        }

        log(
            f"{region}: VP1 {positions[0]}-{positions[-1]}; "
            f"{len(positions)} residues; "
            f"sequence={''.join(aas)}"
        )

    return region_info


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log("1/6 Reading AAV2 VP1 reference")
    ref_id, reference = read_reference_fasta(REFERENCE_FASTA, REFERENCE_ID)
    log(f"Reference: {ref_id}; length = {len(reference)} aa")

    log("2/6 Mapping VR motifs to AAV2 VP1 coordinates")
    region_info = build_region_positions(reference)

    # Concatenate residues in requested order, retaining reference coordinates.
    ordered_positions = []
    position_to_region = {}
    position_to_aa = {}
    for region in REGION_ORDER:
        info = region_info[region]
        for pos, aa in zip(info["positions"], info["aas"]):
            ordered_positions.append(pos)
            position_to_region[pos] = region
            position_to_aa[pos] = aa

    if len(ordered_positions) != len(set(ordered_positions)):
        raise ValueError("VR motifs overlap in the reference; inspect motif definitions.")

    log("3/6 Loading EVcouplings/plmc scores")
    coupling_df, source_path = load_couplings(reference)

    # Keep only pairs for which both positions are in the three selected VRs.
    selected = set(ordered_positions)
    coupling_df = coupling_df[
        coupling_df["ref_i"].isin(selected) &
        coupling_df["ref_j"].isin(selected)
    ].copy()

    if coupling_df.empty:
        raise ValueError(
            "No coupling pairs were found within VR-IV, VR-V and VR-VIII. "
            "Check that run_vr_coupling.py exported 1-based AAV2 VP1 "
            "reference coordinates and that both scripts use the same motifs."
        )

    # Reorder rows by the concatenated IV -> V -> VIII order, not numeric VP1 position.
    order_index = {pos: i for i, pos in enumerate(ordered_positions)}
    coupling_df["ord_i"] = coupling_df["ref_i"].map(order_index)
    coupling_df["ord_j"] = coupling_df["ref_j"].map(order_index)
    swap = coupling_df["ord_i"] < coupling_df["ord_j"]
    tmp = coupling_df.loc[swap, "ref_i"].copy()
    coupling_df.loc[swap, "ref_i"] = coupling_df.loc[swap, "ref_j"].values
    coupling_df.loc[swap, "ref_j"] = tmp.values
    tmp = coupling_df.loc[swap, "ord_i"].copy()
    coupling_df.loc[swap, "ord_i"] = coupling_df.loc[swap, "ord_j"].values
    coupling_df.loc[swap, "ord_j"] = tmp.values

    # Use a full symmetric matrix internally; display only lower triangle.
    n = len(ordered_positions)
    matrix = np.full((n, n), np.nan, dtype=float)
    pair_rows = []

    for row in coupling_df.itertuples(index=False):
        i = order_index[int(row.ref_i)]
        j = order_index[int(row.ref_j)]
        if i == j:
            continue
        matrix[i, j] = float(row.score)
        matrix[j, i] = float(row.score)

        r1 = position_to_region[int(row.ref_i)]
        r2 = position_to_region[int(row.ref_j)]
        pair_rows.append({
            "region_1": r1,
            "reference_position_1": int(row.ref_i),
            "amino_acid_1": position_to_aa[int(row.ref_i)],
            "region_2": r2,
            "reference_position_2": int(row.ref_j),
            "amino_acid_2": position_to_aa[int(row.ref_j)],
            "coupling_score": float(row.score),
        })

    pair_table = pd.DataFrame(pair_rows)
    if pair_table.empty:
        raise ValueError(
            "No coupling pairs overlap the selected VR coordinates. "
            "Check that the coupling CSV uses AAV2 VP1 reference numbering."
        )

    # Add global percentile rank for downstream structural line drawing.
    pair_table["global_percentile"] = pair_table["coupling_score"].rank(pct=True) * 100
    pair_table = pair_table.sort_values("coupling_score", ascending=False)
    pair_table.to_csv(OUTPUT_DIR / "combined_VR_all_pairs.csv", index=False)

    # Export full matrix with informative labels.
    labels = [
        f"{position_to_aa[p]}{p}"
        for p in ordered_positions
    ]
    matrix_df = pd.DataFrame(matrix, index=labels, columns=labels)
    matrix_df.to_csv(OUTPUT_DIR / "combined_VR_coupling_matrix.csv")

    coordinate_map = []
    for region in REGION_ORDER:
        for pos, aa in zip(region_info[region]["positions"], region_info[region]["aas"]):
            coordinate_map.append({
                "plot_order_index_1based": len(coordinate_map) + 1,
                "region": region,
                "AAV2_VP1_position_1based": pos,
                "reference_amino_acid": aa,
            })
    pd.DataFrame(coordinate_map).to_csv(
        OUTPUT_DIR / "combined_VR_plot_coordinate_map.csv", index=False
    )

    # Determine display/annotation thresholds.
    scores = pair_table["coupling_score"].to_numpy()
    vmax = float(np.nanpercentile(scores, COLOR_VMAX_PERCENTILE))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = float(np.nanmax(scores))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    if ANNOTATE_ABOVE_SCORE is not None:
        annotate_cut = float(ANNOTATE_ABOVE_SCORE)
    else:
        annotate_cut = float(np.nanpercentile(scores, 100 - ANNOTATE_TOP_PERCENT))
    log(f"Selected VR pairs: {len(pair_table):,}")
    log(f"Color vmax (P{COLOR_VMAX_PERCENTILE}): {vmax:.4f}")
    log(f"Annotation/outline threshold: {annotate_cut:.4f}")

    log("4/6 Drawing combined triangular heatmap")
    cmap = LinearSegmentedColormap.from_list("CNS_sage_green", PALETTE, N=256)
    cmap.set_bad("#FFFFFF")

    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Lower triangle only; rows and columns follow IV -> V -> VIII.
    display = matrix.copy()
    display[np.triu_indices(n, k=0)] = np.nan

    # Use subtle white cell boundaries, with no annotation clutter.
    im = ax.imshow(
        np.ma.masked_invalid(display),
        cmap=cmap,
        norm=PowerNorm(gamma=0.72, vmin=0, vmax=vmax),
        interpolation="none",
        aspect="equal",
        origin="upper",
    )

    # Fine white cell grid.
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Axis labels: amino acid + AAV2 VP1 position.
    if SHOW_AA_AND_POSITION:
        tick_labels = [f"{position_to_aa[p]}{p}" for p in ordered_positions]
    else:
        tick_labels = [str(p) for p in ordered_positions]

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=7.1)
    ax.set_yticklabels(tick_labels, fontsize=7.1)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", length=0, pad=3)

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)

    # Highlight strong pairs with a thin dark outline and numeric label.
    for row in pair_table.itertuples(index=False):
        p1 = int(row.reference_position_1)
        p2 = int(row.reference_position_2)
        i = order_index[p1]
        j = order_index[p2]
        if i < j:
            i, j = j, i
        score = float(row.coupling_score)
        if score >= annotate_cut and i > j:
            ax.add_patch(Rectangle(
                (j - 0.47, i - 0.47), 0.94, 0.94,
                fill=False, edgecolor="#17251B", linewidth=1.05,
                zorder=4
            ))
            # Keep labels concise and legible, as in the supplied reference panel.
            text_color = "#102016" if score < 0.68 * vmax else "#FFFFFF"
            ax.text(
                j, i, f"{score:.1f}",
                ha="center", va="center",
                fontsize=6.3, fontweight="semibold",
                color=text_color, zorder=5
            )

    # Region boundaries and labels. These separators make the three blocks readable.
    start = 0
    boundaries = []
    for region in REGION_ORDER:
        length = len(region_info[region]["positions"])
        end = start + length
        boundaries.append((region, start, end))
        start = end

    for region, start, end in boundaries[:-1]:
        boundary = end - 0.5
        ax.axvline(boundary, color="#4E6847", linewidth=1.45, zorder=6)
        ax.axhline(boundary, color="#4E6847", linewidth=1.45, zorder=6)

    # Colored region bands along the top and left edges.
    if SHOW_REGION_BANDS:
        for region, start, end in boundaries:
            color = REGION_COLORS[region]
            ax.add_patch(Rectangle(
                (start - 0.5, -1.55), end - start, 0.42,
                facecolor=color, edgecolor="none",
                clip_on=False, zorder=7
            ))
            ax.text(
                (start + end - 1) / 2, -1.34, region,
                ha="center", va="center", color="white",
                fontsize=9, fontweight="bold",
                clip_on=False, zorder=8
            )
            ax.add_patch(Rectangle(
                (-1.55, start - 0.5), 0.42, end - start,
                facecolor=color, edgecolor="none",
                clip_on=False, zorder=7
            ))
            ax.text(
                -1.34, (start + end - 1) / 2, region.replace("VR-", ""),
                ha="center", va="center", rotation=90,
                color="white", fontsize=9, fontweight="bold",
                clip_on=False, zorder=8
            )

    # Clean frame and labels.
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("AAV2 VP1 residues (VR-IV → VR-V → VR-VIII)",
                  fontsize=11, labelpad=12, fontweight="medium")
    ax.set_ylabel("AAV2 VP1 residues (VR-IV → VR-V → VR-VIII)",
                  fontsize=11, labelpad=12, fontweight="medium")
    ax.set_title(
        "Evolutionary coupling across AAV variable regions",
        fontsize=15, fontweight="bold", pad=30, color="#1E2B22"
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025, shrink=0.78)
    cbar.set_label("APC-corrected coupling score", fontsize=10, labelpad=10)
    cbar.ax.tick_params(labelsize=8, length=2)
    cbar.outline.set_linewidth(0.7)
    cbar.outline.set_edgecolor("#657263")

    annotation_note = (
        f"Outlined cells: top {ANNOTATE_TOP_PERCENT:g}% of selected VR pairs."
        if ANNOTATE_ABOVE_SCORE is None
        else f"Outlined cells: coupling score >= {ANNOTATE_ABOVE_SCORE:g}."
    )
    fig.text(
        0.5, 0.015,
        "Only the lower triangle is shown; " + annotation_note,
        ha="center", va="bottom", fontsize=8, color="#566257"
    )

    fig.tight_layout(rect=[0.035, 0.045, 0.96, 0.96])
    png_path = OUTPUT_DIR / "combined_VR_coupling_heatmap.png"
    pdf_path = OUTPUT_DIR / "combined_VR_coupling_heatmap.pdf"
    svg_path = OUTPUT_DIR / "combined_VR_coupling_heatmap.svg"
    fig.savefig(png_path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    log("5/6 Exporting strongest residue pairs for structural visualization")
    top = pair_table[pair_table["coupling_score"] >= annotate_cut].copy()
    top.to_csv(OUTPUT_DIR / "combined_VR_top_pairs.csv", index=False)

    # Region-pair summary, useful for a supplementary table.
    pair_table["region_pair"] = pair_table.apply(
        lambda r: " × ".join(sorted(
            [r["region_1"], r["region_2"]],
            key=lambda x: REGION_ORDER.index(x)
        )), axis=1
    )
    summary = (
        pair_table.groupby("region_pair")["coupling_score"]
        .agg(n_pairs="count", mean="mean", median="median", maximum="max")
        .reset_index()
    )
    summary.to_csv(OUTPUT_DIR / "combined_VR_region_pair_summary.csv", index=False)

    log("Region-pair coupling summary:")

    for row in summary.itertuples(index=False):
        log(
            f"{row.region_pair}: "
            f"n={row.n_pairs}, "
            f"mean={row.mean:.4f}, "
            f"median={row.median:.4f}, "
            f"max={row.maximum:.4f}"
        )

    log("6/6 Finished")
    log(f"Source coupling table: {source_path}")
    log(f"Reference FASTA: {REFERENCE_FASTA}")
    log(f"Reference ID selected: {ref_id}")
    log(f"Region display order: {' -> '.join(REGION_ORDER)}")
    log(f"Figure PNG: {png_path}")
    log(f"Figure PDF: {pdf_path}")
    log(f"Top-pair table: {OUTPUT_DIR / 'combined_VR_top_pairs.csv'}")
    log("Check that reference numbering and coupling-table coordinates are both AAV2 VP1 1-based positions.")


if __name__ == "__main__":
    main()
