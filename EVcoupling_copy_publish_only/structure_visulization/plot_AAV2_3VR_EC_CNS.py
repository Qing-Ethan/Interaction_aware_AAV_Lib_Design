# -*- coding: utf-8 -*-
"""
AAV2 three-VR evolutionary coupling structure visualization.

Verified input files:
    AAV2_3VR.pdb
    AAV2_3VR_residue_mapping.csv
    all_reference_coordinate_couplings.csv

The score CSV is filtered to pairs where BOTH residues belong to the
three mapped VRs. The default selection is the top 5% of these 1,711 pairs,
using the same percentile rule as the heatmap workflow.

Run in PyMOL:
    cd <folder containing these files>
    run plot_AAV2_3VR_EC.py

Outputs:
    pymol_output/AAV2_3VR_EVcoupling.png
    pymol_output/AAV2_3VR_EVcoupling.pse
    pymol_output/AAV2_3VR_EC_pairs_with_CA_distances.csv
"""

import os
import csv
import math
from collections import defaultdict

from pymol import cmd
from pymol.cgo import CYLINDER


# =========================== USER SETTINGS ===========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PDB_FILE = os.path.join(BASE_DIR, "AAV2_3VR.pdb")
MAPPING_FILE = os.path.join(BASE_DIR, "AAV2_3VR_residue_mapping.csv")
SCORE_FILE = os.path.join(BASE_DIR, "all_reference_coordinate_couplings.csv")

OUTPUT_DIR = os.path.join(BASE_DIR, "pymol_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

OBJECT_NAME = "AAV2_3VR"

# Match the heatmap's Top 5% selection.
# Set to 99.0 for Top 1%; set to 90.0 for Top 10%.
TOP_PERCENTILE = 95.0

# None means show every pair passing the percentile threshold.
# Set an integer (e.g. 40) to limit the number of displayed pairs.
MAX_PAIRS = None

# Structural display
# Connections are drawn strictly between CA coordinates.
# Do not display side-chain sticks: they can visually imply side-chain contacts.
SHOW_CONNECTED_RESIDUE_STICKS = False
SHOW_CONNECTED_CA_SPHERES = True
CA_SPHERE_SCALE = 0.19
STICK_RADIUS = 0.10

# Score-dependent connection-line radius (PyMOL distance units, Angstrom).
# The radius is interpolated continuously across the selected score range.
# Lower values keep dense networks readable; increase only for a sparse figure.
LINE_RADIUS_MIN = 0.015
LINE_RADIUS_MAX = 0.3

# Desaturated gold gradient: lower selected scores -> pale gold;
# highest selected scores -> deeper antique gold.
EC_COLOR_LOW = [0.78, 0.70, 0.49]   # pale antique gold
EC_COLOR_HIGH = [0.43, 0.31, 0.15]  # dark bronze; distinct from VR colors

# Optional nonlinear scaling: 1.0 = linear; >1 emphasizes only the very top scores.
SCORE_WIDTH_GAMMA = 3

IMAGE_WIDTH = 2400
IMAGE_HEIGHT = 1800
IMAGE_DPI = 300

# Muted, publication-style colors.
COLORS = {
    "background": [0.82, 0.84, 0.83],  # neutral cool grey
    "VR-IV":      [0.43, 0.65, 0.69],  # dusty cyan / blue-green
    "VR-V":       [0.53, 0.65, 0.45],  # muted leaf green
    "VR-VIII":    [0.61, 0.56, 0.72],  # muted lavender
    "EC_residue": [0.88, 0.76, 0.48],  # pale antique gold CA marker
}

REGIONS = ["VR-IV", "VR-V", "VR-VIII"]

# Three-letter to one-letter amino-acid conversion for PDB validation.
RES3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


# =============================== HELPERS ===============================

def log(message):
    print("[AAV2-EC] " + str(message), flush=True)


def read_csv(path):
    if not os.path.isfile(path):
        raise FileNotFoundError("File not found: " + path)

    with open(path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = reader.fieldnames or []

    if not rows:
        raise ValueError("CSV has no data rows: " + path)

    return columns, rows


def require_columns(columns, required, filename):
    missing = [x for x in required if x not in columns]
    if missing:
        raise ValueError(
            filename + " is missing columns: " + str(missing)
            + "\nAvailable columns: " + str(columns)
        )


def load_mapping(path):
    columns, rows = read_csv(path)

    required = [
        "vp1_position", "region", "chain", "pdb_resi",
        "reference_AA", "pdb_AA"
    ]
    require_columns(columns, required, os.path.basename(path))

    mapping = {}

    for row in rows:
        pos = int(row["vp1_position"])
        region = row["region"].strip()
        chain = row["chain"].strip()
        resi = str(row["pdb_resi"]).strip()
        ref_aa = row["reference_AA"].strip().upper()
        pdb_aa = row["pdb_AA"].strip().upper()

        if region not in REGIONS:
            raise ValueError("Unexpected region in mapping: " + region)

        if pos in mapping:
            raise ValueError("Duplicate VP1 position in mapping: " + str(pos))

        if ref_aa != pdb_aa:
            raise ValueError(
                "Mapping file itself contains a reference/PDB AA mismatch "
                "at VP1 " + str(pos)
            )

        mapping[pos] = {
            "region": region,
            "chain": chain,
            "resi": resi,
            "reference_AA": ref_aa,
            "pdb_AA": pdb_aa,
        }

    log("Loaded mapping for %d VR residues." % len(mapping))

    for region in REGIONS:
        positions = sorted(
            p for p, item in mapping.items()
            if item["region"] == region
        )
        if not positions:
            raise ValueError("No residues found for " + region)
        log("%s: VP1 %d-%d (%d residues)" %
            (region, positions[0], positions[-1], len(positions)))

    return mapping


def validate_mapping_against_loaded_pdb(mapping):
    """Validate actual loaded PDB residue identities against mapping CSV."""
    failures = []

    for pos, item in mapping.items():
        selection = (
            OBJECT_NAME
            + " and chain " + item["chain"]
            + " and resi " + item["resi"]
            + " and name CA"
        )

        model = cmd.get_model(selection)

        if not model.atom:
            failures.append(
                "Missing CA: VP1 %d -> chain %s resi %s" %
                (pos, item["chain"], item["resi"])
            )
            continue

        resn = model.atom[0].resn.upper()
        observed = RES3_TO_1.get(resn, "X")

        if observed != item["reference_AA"]:
            failures.append(
                "AA mismatch at VP1 %d: PDB=%s, mapping/reference=%s" %
                (pos, observed, item["reference_AA"])
            )

    if failures:
        raise ValueError(
            "PDB-to-reference validation failed:\n"
            + "\n".join(failures[:30])
        )

    log("PDB residue identity validation passed for all %d mapped residues."
        % len(mapping))


def percentile_linear(values, percentile):
    """NumPy-style linear percentile without requiring NumPy explicitly."""
    vals = sorted(float(x) for x in values)
    if not vals:
        raise ValueError("Cannot calculate percentile of an empty list.")

    if percentile < 0 or percentile > 100:
        raise ValueError("TOP_PERCENTILE must be between 0 and 100.")

    if len(vals) == 1:
        return vals[0]

    rank = (len(vals) - 1) * percentile / 100.0
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))

    if lo == hi:
        return vals[lo]

    fraction = rank - lo
    return vals[lo] * (1.0 - fraction) + vals[hi] * fraction


def load_and_select_couplings(path, mapping):
    """
    Read all_reference_coordinate_couplings.csv.
    Validate endpoint AAs against the mapping for all pairs inside the 3 VRs.
    Average duplicate undirected pairs, then select Top percentile.
    """
    columns, rows = read_csv(path)

    required = [
        "AAV2_VP1_i", "AAV2_VP1_j", "plmc_score",
        "reference_AA_i", "reference_AA_j"
    ]
    require_columns(columns, required, os.path.basename(path))

    vr_positions = set(mapping.keys())
    pair_scores = defaultdict(list)
    n_vr_rows = 0
    aa_errors = []

    for row in rows:
        try:
            i_float = float(row["AAV2_VP1_i"])
            j_float = float(row["AAV2_VP1_j"])
            score = float(row["plmc_score"])
        except (TypeError, ValueError):
            continue

        if not (i_float.is_integer() and j_float.is_integer()):
            raise ValueError("Non-integer AAV2 VP1 coordinate in score file.")

        i = int(i_float)
        j = int(j_float)

        if i == j or i not in vr_positions or j not in vr_positions:
            continue

        n_vr_rows += 1

        aa_i = row["reference_AA_i"].strip().upper()
        aa_j = row["reference_AA_j"].strip().upper()

        expected_i = mapping[i]["reference_AA"]
        expected_j = mapping[j]["reference_AA"]

        if aa_i != expected_i:
            aa_errors.append(
                "VP1 %d: score CSV AA=%s, expected=%s" %
                (i, aa_i, expected_i)
            )
        if aa_j != expected_j:
            aa_errors.append(
                "VP1 %d: score CSV AA=%s, expected=%s" %
                (j, aa_j, expected_j)
            )

        if not math.isfinite(score):
            continue

        # Undirected pair orientation.
        if i > j:
            i, j = j, i

        pair_scores[(i, j)].append(score)

    if aa_errors:
        raise ValueError(
            "Score/reference amino-acid validation failed:\n"
            + "\n".join(aa_errors[:30])
        )

    if not pair_scores:
        raise ValueError("No score pairs found within the three VRs.")

    # Average duplicates in the same way as the heatmap script.
    pairs = []
    for (i, j), values in pair_scores.items():
        pairs.append({
            "i": i,
            "j": j,
            "score": sum(values) / float(len(values))
        })

    pairs.sort(key=lambda x: x["score"], reverse=True)

    threshold = percentile_linear(
        [p["score"] for p in pairs],
        TOP_PERCENTILE
    )

    selected = [
        p for p in pairs
        if p["score"] >= threshold
    ]

    if MAX_PAIRS is not None:
        selected = selected[:int(MAX_PAIRS)]

    log("Score rows read: %d" % len(rows))
    log("Rows with both endpoints in the three VRs: %d" % n_vr_rows)
    log("Unique undirected VR pairs: %d" % len(pairs))
    log("Top %.1f percentile threshold: %.8f" %
        (TOP_PERCENTILE, threshold))
    log("Selected pairs: %d" % len(selected))
    log("Score/reference amino-acid validation passed.")

    return selected, threshold


def get_ca_coord(pos, mapping):
    item = mapping[pos]
    selection = (
        OBJECT_NAME
        + " and chain " + item["chain"]
        + " and resi " + item["resi"]
        + " and name CA"
    )
    model = cmd.get_model(selection)

    if not model.atom:
        return None

    return tuple(float(x) for x in model.atom[0].coord)


def ca_distance(a, b):
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))


def score_to_style(score, score_min, score_max):
    """
    Convert a coupling score to a continuous line radius and muted-gold color.
    Normalization is performed within the displayed (e.g. Top 5%) pairs,
    so line width encodes relative strength among the plotted connections.
    """
    if score_max <= score_min:
        strength = 1.0
    else:
        strength = (float(score) - score_min) / (score_max - score_min)

    strength = max(0.0, min(1.0, strength))
    strength = strength ** SCORE_WIDTH_GAMMA

    radius = LINE_RADIUS_MIN + strength * (LINE_RADIUS_MAX - LINE_RADIUS_MIN)

    rgb = [
        EC_COLOR_LOW[k] + strength * (EC_COLOR_HIGH[k] - EC_COLOR_LOW[k])
        for k in range(3)
    ]
    return radius, rgb, strength


def draw_cylinder(name, coord1, coord2, radius, rgb):
    cgo_obj = [
        CYLINDER,
        coord1[0], coord1[1], coord1[2],
        coord2[0], coord2[1], coord2[2],
        radius,
        rgb[0], rgb[1], rgb[2],
        rgb[0], rgb[1], rgb[2],
    ]
    cmd.load_cgo(cgo_obj, name)


def region_selection(mapping, region):
    selections = []
    for pos, item in mapping.items():
        if item["region"] != region:
            continue
        selections.append(
            "(chain %s and resi %s)" %
            (item["chain"], item["resi"])
        )
    return OBJECT_NAME + " and (" + " or ".join(selections) + ")"


# ================================ MAIN ================================

def main():
    for path in [PDB_FILE, MAPPING_FILE, SCORE_FILE]:
        if not os.path.isfile(path):
            raise FileNotFoundError("Required input not found: " + path)

    log("Starting AAV2 three-VR EVcoupling visualization.")

    # Clear current PyMOL session and load structure.
    cmd.reinitialize()
    cmd.load(PDB_FILE, OBJECT_NAME)

    # Define custom colors.
    for name, rgb in COLORS.items():
        cmd.set_color("aav_" + name, rgb)

    # Load and validate mapping against the actual PDB.
    mapping = load_mapping(MAPPING_FILE)
    validate_mapping_against_loaded_pdb(mapping)

    # Basic structure representation.
    cmd.hide("everything", OBJECT_NAME)
    cmd.show("cartoon", OBJECT_NAME)
    cmd.color("aav_background", OBJECT_NAME)

    # Color each VR region.
    for region in REGIONS:
        sel = region_selection(mapping, region)
        cmd.color("aav_" + region, sel)

    # Muted publication-style rendering.
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("orthoscopic", 1)
    cmd.set("antialias", 2)
    cmd.set("depth_cue", 0)
    cmd.set("ray_shadows", 0)
    cmd.set("specular", 0.22)
    cmd.set("shininess", 18)
    cmd.set("ambient", 0.38)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_flat_sheets", 1)
    cmd.set("cartoon_transparency", 0.0)
    cmd.set("stick_radius", STICK_RADIUS)
    cmd.set("sphere_quality", 2)

    # Load scores and select the same Top 5% population as the heatmap.
    selected, threshold = load_and_select_couplings(
        SCORE_FILE, mapping
    )

    # Continuously scale both line width and a restrained bronze hue by score.
    # Line endpoints are the two residues' CA coordinates, never side-chain atoms.
    # The selected list is sorted from highest to lowest score.
    selected_scores = [float(p["score"]) for p in selected]
    score_min = min(selected_scores)
    score_max = max(selected_scores)

    log("Score-to-width range: %.6f-%.6f -> radius %.3f-%.3f A" %
        (score_min, score_max, LINE_RADIUS_MIN, LINE_RADIUS_MAX))

    highlighted_positions = set()
    distance_rows = []
    drawn = 0

    for rank, pair in enumerate(selected, start=1):
        i = pair["i"]
        j = pair["j"]

        coord_i = get_ca_coord(i, mapping)
        coord_j = get_ca_coord(j, mapping)

        if coord_i is None or coord_j is None:
            log("WARNING: missing CA for pair %d-%d; skipped." % (i, j))
            continue

        dist = ca_distance(coord_i, coord_j)

        radius, rgb, normalized_strength = score_to_style(
            pair["score"], score_min, score_max
        )

        line_name = "EC_link_%03d_%d_%d" % (rank, i, j)
        draw_cylinder(line_name, coord_i, coord_j, radius, rgb)

        highlighted_positions.add(i)
        highlighted_positions.add(j)
        drawn += 1

        distance_rows.append({
            "VP1_position_i": i,
            "AA_i": mapping[i]["reference_AA"],
            "region_i": mapping[i]["region"],
            "VP1_position_j": j,
            "AA_j": mapping[j]["reference_AA"],
            "region_j": mapping[j]["region"],
            "plmc_score": "%.8f" % pair["score"],
            "normalized_strength_in_displayed_set": "%.4f" % normalized_strength,
            "line_radius_A": "%.4f" % radius,
            "line_color_RGB": ";".join("%.3f" % x for x in rgb),
            "CA_distance_A": "%.3f" % dist,
            "rank_within_selected_pairs": rank,
        })

    # Highlight only residues participating in selected links.
    for pos in sorted(highlighted_positions):
        item = mapping[pos]
        residue_sel = (
            OBJECT_NAME
            + " and chain " + item["chain"]
            + " and resi " + item["resi"]
        )

        # Only the CA atom is emphasized. The CGO connector endpoints above
        # are also taken from these exact CA coordinates.
        if SHOW_CONNECTED_CA_SPHERES:
            ca_sel = residue_sel + " and name CA"
            cmd.show("spheres", ca_sel)
            cmd.set("sphere_scale", CA_SPHERE_SCALE, ca_sel)
            cmd.color("aav_EC_residue", ca_sel)

        # Explicitly hide side-chain sticks to avoid suggesting atom-level
        # side-chain contacts; the coupling connector is CA-to-CA only.
        cmd.hide("sticks", residue_sel)

    # Keep cartoon visible and orient the complete three-loop model.
    cmd.orient(OBJECT_NAME)
    cmd.zoom(OBJECT_NAME, buffer=5)

    # Save distance/pair table.
    distance_csv = os.path.join(
        OUTPUT_DIR,
        "AAV2_3VR_EC_pairs_with_CA_distances.csv"
    )

    fieldnames = [
        "VP1_position_i", "AA_i", "region_i",
        "VP1_position_j", "AA_j", "region_j",
        "plmc_score", "normalized_strength_in_displayed_set",
        "line_radius_A", "line_color_RGB", "CA_distance_A",
        "rank_within_selected_pairs"
    ]

    with open(distance_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(distance_rows)

    # Save PyMOL session and high-resolution raster image.
    session_file = os.path.join(
        OUTPUT_DIR, "AAV2_3VR_EVcoupling.pse"
    )
    image_file = os.path.join(
        OUTPUT_DIR, "AAV2_3VR_EVcoupling.png"
    )

    cmd.save(session_file)
    cmd.png(
        image_file,
        width=IMAGE_WIDTH,
        height=IMAGE_HEIGHT,
        dpi=IMAGE_DPI,
        ray=1
    )

    log("Completed.")
    log("Connections drawn: %d" % drawn)
    log("Selected score threshold: %.8f" % threshold)
    log("Highlighted residues: %d" % len(highlighted_positions))
    log("PNG: " + image_file)
    log("PSE: " + session_file)
    log("Pair/distance CSV: " + distance_csv)


main()
