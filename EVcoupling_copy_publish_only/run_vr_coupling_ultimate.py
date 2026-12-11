#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robust AAV VP1 evolutionary-coupling workflow for VR-IV, VR-V and VR-VIII.

Supports:
  input_mode: raw         Unaligned homologs -> MAFFT
  input_mode: prealigned  Existing MSA -> preserve its columns

Coordinate systems are kept separate:
  1) AAV2 VP1 residue number (1-based, ungapped reference)
  2) MSA alignment column (1-based)
  3) plmc output position (version/input dependent; inferred and validated)

The script never clips or silently shifts an invalid plmc coordinate.
If plmc coordinates cannot be mapped uniquely by both range and focus-AA
identity checks, it writes diagnostics and stops.

Dependencies:
  Python >=3.9, biopython, pandas, numpy, pyyaml, matplotlib, seaborn
External programs:
  MAFFT (raw mode only), plmc

Example:
  python run_vr_coupling_ultimate.py --config config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


AA = set("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS = set("XBZJUO")
GAPS = {"-", "."}
DEFAULT_REGION_ORDER = ["VR-IV", "VR-V", "VR-VIII"]
REGION_COLORS = {
    "VR-IV": "#007C91",
    "VR-V": "#E69F00",
    "VR-VIII": "#7A5195",
}


def log(message: str) -> None:
    print(f"[AAV-VR-COUPLING] {message}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_id(raw_id: str) -> str:
    """Keep FASTA IDs predictable for MAFFT/plmc; preserve common punctuation."""
    sid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw_id).strip())
    sid = sid.strip("._-")
    return sid or "sequence"


def read_fasta(path: Path, *, reject_internal_stop: bool = True) -> OrderedDict:
    """Read FASTA, normalize case/dot gaps, preserve ambiguity for QC."""
    records = list(SeqIO.parse(str(path), "fasta"))
    if not records:
        raise ValueError(f"No FASTA records found: {path}")

    result = OrderedDict()
    original_ids = {}
    for record in records:
        original_id = record.id
        sid = safe_id(original_id)
        seq = str(record.seq).upper().replace(".", "-").replace(" ", "")
        if "*" in seq:
            if reject_internal_stop:
                raise ValueError(
                    f"{original_id}: '*' found in sequence. Resolve stop codon/"
                    "translation issues before evolutionary analysis."
                )
            seq = seq.replace("*", "X")

        invalid = set(seq) - AA - {"-", *AMBIGUOUS}
        if invalid:
            raise ValueError(
                f"{original_id}: unsupported FASTA symbols {sorted(invalid)}. "
                "Only canonical amino acids, X/B/Z/J/U/O and gaps are accepted."
            )

        base = sid
        n = 2
        while sid in result:
            sid = f"{base}_{n}"
            n += 1
        result[sid] = seq
        original_ids[sid] = original_id

    return result, original_ids


def write_fasta(records: OrderedDict, path: Path, width: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    seq_records = [
        SeqRecord(Seq(str(seq)), id=str(sid), description="")
        for sid, seq in records.items()
    ]
    SeqIO.write(seq_records, str(path), "fasta")


def resolve_executable(value: str, label: str) -> str:
    expanded = os.path.expanduser(str(value))
    candidate = Path(expanded)
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(str(value))
    if found:
        return str(Path(found).resolve())
    raise FileNotFoundError(
        f"{label} executable not found: {value}. Set its full path in config.yaml "
        "or add it to PATH."
    )


def run_logged(command: List[str], log_path: Path, *, stdout_path: Optional[Path] = None):
    """Run external command, save combined stdout/stderr and report failures."""
    log("$ " + " ".join(map(str, command)))
    with log_path.open("w", encoding="utf-8", errors="replace") as log_handle:
        if stdout_path is None:
            proc = subprocess.run(
                command, stdout=log_handle, stderr=subprocess.STDOUT,
                text=True, check=False
            )
        else:
            with stdout_path.open("w", encoding="utf-8") as out_handle:
                proc = subprocess.run(
                    command, stdout=out_handle, stderr=log_handle,
                    text=True, check=False
                )
    if proc.returncode != 0:
        tail = ""
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = "\n".join(lines[-40:])
        except Exception:
            pass
        raise RuntimeError(
            f"Command failed (exit={proc.returncode}): {' '.join(command)}\n"
            f"Log: {log_path}\n{tail}"
        )
    return proc.returncode


def locate_motif(reference: str, motif: str, name: str) -> Tuple[int, int]:
    motif = str(motif).upper().replace(" ", "")
    invalid = set(motif) - AA
    if not motif or invalid:
        raise ValueError(f"{name}: invalid/empty motif; invalid={sorted(invalid)}")
    hits = [m.start() for m in re.finditer(f"(?={re.escape(motif)})", reference)]
    if len(hits) != 1:
        raise ValueError(
            f"{name}: motif occurs {len(hits)} times in AAV2 reference; "
            f"expected exactly one. Motif={motif}"
        )
    start0 = hits[0]
    return start0 + 1, start0 + len(motif)


def normalize_plmc_copy(alignment: OrderedDict, focus_id: str) -> Tuple[OrderedDict, Dict]:
    """Convert ambiguous homolog residues to gaps in plmc-only copy."""
    cleaned = OrderedDict()
    stats = {}
    for sid, seq in alignment.items():
        chars = []
        n_amb = 0
        for aa in seq:
            if aa in AA or aa == "-":
                chars.append(aa)
            elif aa in AMBIGUOUS:
                chars.append("-")
                n_amb += 1
            else:
                raise ValueError(f"{sid}: unexpected character {aa!r}")
        cleaned[sid] = "".join(chars)
        stats[sid] = n_amb
    if any(aa not in AA and aa != "-" for aa in cleaned[focus_id]):
        raise ValueError("Focus sequence contains non-canonical symbols after cleaning")
    return cleaned, stats


def parse_plmc_ec(path: Path) -> pd.DataFrame:
    """
    Parse common plmc -c whitespace formats.
    Standard plmc EC output is expected to have:
      i aa_i j aa_j [placeholder] score
    A header line is tolerated. Unexpected layouts fail loudly.
    """
    rows = []
    for line_no, line in enumerate(path.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = re.split(r"\s+", line)
        if len(fields) < 5:
            continue
        # Skip a textual header, but do not silently skip malformed data rows.
        try:
            i = int(fields[0])
            j = int(fields[2])
        except (ValueError, IndexError):
            if not rows:
                continue
            raise ValueError(
                f"Cannot parse plmc EC row {line_no}: {line[:200]}"
            )
        try:
            score = float(fields[-1])
        except ValueError as exc:
            raise ValueError(
                f"Cannot parse score in plmc EC row {line_no}: {line[:200]}"
            ) from exc
        rows.append({
            "plmc_i": i,
            "plmc_aa_i": fields[1].upper(),
            "plmc_j": j,
            "plmc_aa_j": fields[3].upper(),
            "plmc_score": score,
            "plmc_n_fields": len(fields),
            "plmc_raw_line": line,
        })
    if not rows:
        raise RuntimeError(f"No pairwise coupling records parsed from {path}")
    df = pd.DataFrame(rows)
    if not np.isfinite(df["plmc_score"]).all():
        raise RuntimeError("Non-finite coupling scores found in plmc output")
    return df


def evaluate_coordinate_candidate(
    df: pd.DataFrame,
    mode: str,
    refseq: str,
    ref_aligned: str,
    col_to_ref: List[int],
) -> Dict:
    """
    Candidate conventions:
      focus: plmc positions are 1-based ungapped focus residue positions
      msa:   plmc positions are 1-based columns in the submitted MSA
    Candidate is accepted only if every endpoint maps and every AA matches.
    """
    mapped_i, mapped_j = [], []
    mapped_col_i, mapped_col_j = [], []
    reasons = []

    zero_based = mode.endswith("_0based")
    base_mode = mode.replace("_0based", "")
    for row in df.itertuples(index=False):
        pi_raw, pj_raw = int(row.plmc_i), int(row.plmc_j)
        pi = pi_raw + 1 if zero_based else pi_raw
        pj = pj_raw + 1 if zero_based else pj_raw
        if base_mode == "focus":
            if not (1 <= pi <= len(refseq) and 1 <= pj <= len(refseq)):
                reasons.append("out_of_range")
                mapped_i.append(np.nan); mapped_j.append(np.nan)
                mapped_col_i.append(np.nan); mapped_col_j.append(np.nan)
                continue
            ri, rj = pi, pj
            # Each focus residue corresponds to the MSA column containing it.
            focus_cols = [k + 1 for k, x in enumerate(ref_aligned) if x != "-"]
            ci, cj = focus_cols[pi - 1], focus_cols[pj - 1]
        elif base_mode == "msa":
            if not (1 <= pi <= len(ref_aligned) and 1 <= pj <= len(ref_aligned)):
                reasons.append("out_of_range")
                mapped_i.append(np.nan); mapped_j.append(np.nan)
                mapped_col_i.append(np.nan); mapped_col_j.append(np.nan)
                continue
            ri, rj = col_to_ref[pi - 1], col_to_ref[pj - 1]
            ci, cj = pi, pj
            if ri == 0 or rj == 0:
                reasons.append("reference_gap_column")
                mapped_i.append(np.nan); mapped_j.append(np.nan)
                mapped_col_i.append(ci); mapped_col_j.append(cj)
                continue
        else:
            raise ValueError(mode)

        aa_i_ref = refseq[ri - 1]
        aa_j_ref = refseq[rj - 1]
        if row.plmc_aa_i != aa_i_ref or row.plmc_aa_j != aa_j_ref:
            reasons.append("amino_acid_mismatch")
        mapped_i.append(ri); mapped_j.append(rj)
        mapped_col_i.append(ci); mapped_col_j.append(cj)

    valid = (
        len(mapped_i) == len(df)
        and all(pd.notna(x) for x in mapped_i)
        and all(pd.notna(x) for x in mapped_j)
    )
    aa_match_count = 0
    if valid:
        aa_match_count = sum(
            (row.plmc_aa_i == refseq[int(ri) - 1])
            and (row.plmc_aa_j == refseq[int(rj) - 1])
            for row, ri, rj in zip(df.itertuples(index=False), mapped_i, mapped_j)
        )
    return {
        "mode": mode,
        "valid": bool(valid and aa_match_count == len(df)),
        "n_records": len(df),
        "n_aa_endpoint_matches": int(aa_match_count),
        "match_fraction": aa_match_count / len(df),
        "n_diagnostic_flags": len(reasons),
        "diagnostic_flags": ";".join(sorted(set(reasons))),
        "ref_i": mapped_i,
        "ref_j": mapped_j,
        "msa_col_i": mapped_col_i,
        "msa_col_j": mapped_col_j,
    }


def map_plmc_coordinates(
    df: pd.DataFrame,
    refseq: str,
    ref_aligned: str,
    col_to_ref: List[int],
    outdir: Path,
) -> pd.DataFrame:
    candidates = [
        evaluate_coordinate_candidate(df, "focus", refseq, ref_aligned, col_to_ref),
        evaluate_coordinate_candidate(df, "msa", refseq, ref_aligned, col_to_ref),
        evaluate_coordinate_candidate(df, "focus_0based", refseq, ref_aligned, col_to_ref),
        evaluate_coordinate_candidate(df, "msa_0based", refseq, ref_aligned, col_to_ref),
    ]
    diag = pd.DataFrame([
        {k: v for k, v in c.items() if k not in {
            "ref_i", "ref_j", "msa_col_i", "msa_col_j"
        }} for c in candidates
    ])
    diag.to_csv(outdir / "plmc_coordinate_convention_diagnostics.csv", index=False)

    valid = [c for c in candidates if c["valid"]]
    if not valid:
        raise RuntimeError(
            "Cannot map plmc output positions unambiguously. Neither the "
            "1-based focus-residue convention nor the 1-based MSA-column "
            "convention passes full amino-acid validation. See "
            "plmc_coordinate_convention_diagnostics.csv. Do not clip positions."
        )

    if len(valid) > 1:
        a, b = valid[0], valid[1]
        same_mapping = (
            a["ref_i"] == b["ref_i"] and a["ref_j"] == b["ref_j"]
        )
        if not same_mapping:
            raise RuntimeError(
                "Both plmc coordinate conventions pass amino-acid validation "
                "but produce different AAV2 residue mappings. Mapping is "
                "ambiguous; inspect plmc_coordinate_convention_diagnostics.csv "
                "and the installed plmc version's output specification."
            )
        chosen = a
    else:
        chosen = valid[0]

    out = df.copy()
    out["coordinate_convention"] = chosen["mode"]
    out["AAV2_VP1_i"] = chosen["ref_i"]
    out["AAV2_VP1_j"] = chosen["ref_j"]
    out["MSA_column_i"] = chosen["msa_col_i"]
    out["MSA_column_j"] = chosen["msa_col_j"]
    out["reference_AA_i"] = out["AAV2_VP1_i"].map(lambda p: refseq[int(p)-1])
    out["reference_AA_j"] = out["AAV2_VP1_j"].map(lambda p: refseq[int(p)-1])
    if not (
        (out["plmc_aa_i"] == out["reference_AA_i"]).all()
        and (out["plmc_aa_j"] == out["reference_AA_j"]).all()
    ):
        raise RuntimeError("Internal coordinate/AA validation failed after mapping")
    return out


def region_order_from_config(regions: Dict, configured_order) -> List[str]:
    if configured_order:
        order = [str(x) for x in configured_order]
        missing = [x for x in regions if x not in order]
        if missing:
            order.extend(missing)
        return [x for x in order if x in regions]
    preferred = [x for x in DEFAULT_REGION_ORDER if x in regions]
    return preferred + [x for x in regions if x not in preferred]


def make_pair_tables(couplings: pd.DataFrame, region_ranges: OrderedDict, order: List[str],
                     outdir: Path, top_k: int) -> pd.DataFrame:
    region_positions = {
        name: set(range(region_ranges[name][0], region_ranges[name][1] + 1))
        for name in order
    }
    all_tables, summaries = [], []
    for ia, ra in enumerate(order):
        for rb in order[ia:]:
            pa, pb = region_positions[ra], region_positions[rb]
            if ra == rb:
                sub = couplings[
                    couplings["AAV2_VP1_i"].isin(pa)
                    & couplings["AAV2_VP1_j"].isin(pa)
                    & (couplings["AAV2_VP1_i"] < couplings["AAV2_VP1_j"])
                ].copy()
                # For intra-region pairs, preserve unique unordered pairs.
            else:
                sub = couplings[
                    (
                        couplings["AAV2_VP1_i"].isin(pa)
                        & couplings["AAV2_VP1_j"].isin(pb)
                    ) | (
                        couplings["AAV2_VP1_i"].isin(pb)
                        & couplings["AAV2_VP1_j"].isin(pa)
                    )
                ].copy()
                swap = sub["AAV2_VP1_i"].isin(pb)
                for x, y in [
                    ("plmc_i", "plmc_j"),
                    ("plmc_aa_i", "plmc_aa_j"),
                    ("plmc_score", "plmc_score"),
                    ("AAV2_VP1_i", "AAV2_VP1_j"),
                    ("MSA_column_i", "MSA_column_j"),
                    ("reference_AA_i", "reference_AA_j"),
                ]:
                    if x == y:
                        continue
                    tmp = sub.loc[swap, x].copy()
                    sub.loc[swap, x] = sub.loc[swap, y].values
                    sub.loc[swap, y] = tmp.values
            sub = sub.drop_duplicates(["AAV2_VP1_i", "AAV2_VP1_j"])
            sub["region_i"] = ra
            sub["region_j"] = rb
            sub["region_pair"] = f"{ra}__{rb}"
            sub["percentile_within_region_pair"] = (
                sub["plmc_score"].rank(pct=True) if len(sub) else np.nan
            )
            filename = f"couplings_{ra}__{rb}.csv".replace("/", "_")
            sub.to_csv(outdir / filename, index=False)
            all_tables.append(sub)
            scores = sub["plmc_score"] if len(sub) else pd.Series(dtype=float)
            top = scores.nlargest(min(top_k, len(scores))) if len(scores) else scores
            summaries.append({
                "region_i": ra, "region_j": rb, "region_pair": f"{ra}__{rb}",
                "n_pairs": len(sub),
                "mean_score": scores.mean() if len(scores) else np.nan,
                "median_score": scores.median() if len(scores) else np.nan,
                "max_score": scores.max() if len(scores) else np.nan,
                "mean_top_k_score": top.mean() if len(top) else np.nan,
                "top_k_used": len(top),
            })
    combined = pd.concat(all_tables, ignore_index=True) if all_tables else pd.DataFrame()
    combined.to_csv(outdir / "all_VR_intra_inter_couplings.csv", index=False)
    pd.DataFrame(summaries).to_csv(outdir / "region_pair_summary.csv", index=False)
    return combined


def plot_heatmaps(all_pairs: pd.DataFrame, region_ranges: OrderedDict,
                  order: List[str], outdir: Path):
    sns.set_theme(style="white", context="talk", font_scale=0.78)
    for ia, ra in enumerate(order):
        for rb in order[ia:]:
            start_a, end_a = region_ranges[ra]
            start_b, end_b = region_ranges[rb]
            idx = list(range(start_a, end_a + 1))
            cols = list(range(start_b, end_b + 1))
            matrix = pd.DataFrame(np.nan, index=idx, columns=cols)
            pair_name = f"{ra}__{rb}"
            sub = all_pairs[all_pairs["region_pair"] == pair_name]
            for row in sub.itertuples(index=False):
                matrix.loc[int(row.AAV2_VP1_i), int(row.AAV2_VP1_j)] = float(row.plmc_score)
            if ra == rb:
                matrix = matrix.combine_first(matrix.T)
                np.fill_diagonal(matrix.values, np.nan)
            fig, ax = plt.subplots(figsize=(
                max(6, 0.36 * len(cols)), max(5, 0.36 * len(idx))
            ))
            sns.heatmap(
                matrix, cmap="mako", ax=ax, linewidths=0.15,
                linecolor="white",
                cbar_kws={"label": "plmc coupling score"},
            )
            ax.set_title(f"{ra} × {rb}", weight="bold", pad=12)
            ax.set_xlabel(f"{rb} (AAV2 VP1 residue)")
            ax.set_ylabel(f"{ra} (AAV2 VP1 residue)")
            fig.tight_layout()
            stem = outdir / f"heatmap_{ra}__{rb}"
            fig.savefig(str(stem) + ".png", dpi=400, bbox_inches="tight")
            fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
            plt.close(fig)


def plot_network(all_pairs: pd.DataFrame, order: List[str], outdir: Path, top_k: int):
    summaries = []
    for ia, ra in enumerate(order):
        for rb in order[ia:]:
            sub = all_pairs[all_pairs["region_pair"] == f"{ra}__{rb}"]
            if len(sub):
                top = sub.nlargest(min(top_k, len(sub)), "plmc_score")
                summaries.append((ra, rb, float(top["plmc_score"].mean()), len(top)))
    if not summaries:
        log("No VR coupling pairs available; region network skipped.")
        return

    fig, ax = plt.subplots(figsize=(8, 7))
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(order), endpoint=False)
    xy = {name: (np.cos(a), np.sin(a)) for name, a in zip(order, angles)}
    vals = np.array([x[2] for x in summaries], dtype=float)
    lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    norm = (vals - lo) / (hi - lo) if hi > lo else np.zeros_like(vals)

    from matplotlib.patches import Arc
    for (ra, rb, val, n), z in zip(summaries, norm):
        x1, y1 = xy[ra]
        x2, y2 = xy[rb]
        if ra == rb:
            ax.add_patch(Arc(
                (x1, y1 + 0.13), 0.48, 0.38, theta1=15, theta2=165,
                linewidth=1.4 + 5.0*z, color=plt.cm.viridis(z), alpha=0.85
            ))
        else:
            ax.plot(
                [x1, x2], [y1, y2], color=plt.cm.viridis(z),
                linewidth=1.4 + 6.0*z, alpha=0.8, zorder=1
            )
    for name, (x, y) in xy.items():
        ax.scatter([x], [y], s=1900, c=REGION_COLORS.get(name, "#4C78A8"),
                   edgecolors="#263238", linewidths=1.2, zorder=3)
        ax.text(x, y, name, ha="center", va="center", color="white",
                fontsize=12, fontweight="bold", zorder=4)
    ax.set_title(
        "AAV VR evolutionary coupling network\n"
        f"Edges: mean of top {top_k} residue-pair scores",
        weight="bold"
    )
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.35, 1.45); ax.axis("off")
    sm = plt.cm.ScalarMappable(
        cmap="viridis", norm=plt.Normalize(lo, hi if hi > lo else lo + 1e-9)
    )
    fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.03, label="Mean top-pair score")
    fig.tight_layout()
    fig.savefig(outdir / "VR_coupling_network.png", dpi=400, bbox_inches="tight")
    fig.savefig(outdir / "VR_coupling_network.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Robust AAV VP1 VR coupling workflow")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml must contain a YAML mapping")

    base = config_path.parent

    def cfg_path(key: str) -> Path:
        p = Path(str(cfg[key])).expanduser()
        return (p if p.is_absolute() else base / p).resolve()

    for required in ("input_fasta", "reference_fasta", "plmc"):
        if required not in cfg:
            raise KeyError(f"Missing required config key: {required}")
    input_fasta, reference_fasta = cfg_path("input_fasta"), cfg_path("reference_fasta")
    if not input_fasta.is_file():
        raise FileNotFoundError(input_fasta)
    if not reference_fasta.is_file():
        raise FileNotFoundError(reference_fasta)

    outdir = Path(str(cfg.get("output_dir", "output"))).expanduser()
    outdir = (outdir if outdir.is_absolute() else base / outdir).resolve()
    workdir = outdir / "work"
    outdir.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)

    run_started = datetime.now(timezone.utc).isoformat()
    log("=" * 72)
    log("AAV VP1 evolutionary coupling workflow — robust version")
    log(f"Config: {config_path}")
    log(f"Output: {outdir}")

    # 1. Reference validation
    log("STEP 1/9: Read and validate AAV2 reference")
    refs, ref_original_ids = read_fasta(reference_fasta)
    if len(refs) != 1:
        raise ValueError(f"Reference FASTA must contain exactly one record; found {len(refs)}")
    ref_id_actual = next(iter(refs))
    reference_id = safe_id(str(cfg.get("reference_id", ref_id_actual)))
    if reference_id != ref_id_actual:
        raise ValueError(
            f"reference_id in config ({reference_id}) != FASTA record ID "
            f"({ref_id_actual}). Use the exact first-token FASTA ID."
        )
    refseq = refs[reference_id].replace("-", "")
    if not refseq:
        raise ValueError("Reference sequence is empty")
    bad_ref = set(refseq) - AA
    if bad_ref:
        raise ValueError(
            f"AAV2 reference contains noncanonical residues {sorted(bad_ref)}. "
            "Reference sequence must be manually resolved; do not replace them."
        )
    log(f"Reference ID: {reference_id}; length: {len(refseq)} aa")
    log(f"Reference SHA256: {sha256_file(reference_fasta)}")

    # 2. Load raw or prealigned input
    input_mode = str(cfg.get("input_mode", "raw")).strip().lower()
    if input_mode not in {"raw", "prealigned"}:
        raise ValueError("input_mode must be 'raw' or 'prealigned'")
    threads = int(cfg.get("threads", 4))
    if threads < 1:
        raise ValueError("threads must be >= 1")

    log(f"STEP 2/9: Load input sequences (mode={input_mode})")
    homologs, input_original_ids = read_fasta(input_fasta)
    if input_mode == "raw":
        seen = {refseq}
        unique = OrderedDict()
        duplicates = []
        for sid, seq in homologs.items():
            ungapped = seq.replace("-", "")
            if not ungapped:
                log(f"WARNING: empty sequence skipped: {sid}")
                continue
            if set(ungapped) <= AA and ungapped in seen:
                duplicates.append(sid)
                continue
            # Ambiguous symbols are retained here for QC and become gaps only
            # in the plmc copy; do not collapse distinct X-containing sequences.
            key = ungapped
            if key in seen:
                duplicates.append(sid)
                continue
            seen.add(key)
            unique[sid] = ungapped
        combined = OrderedDict([(reference_id, refseq)])
        combined.update(unique)
        if len(combined) < 2:
            raise ValueError("Need at least one nonduplicate homolog plus AAV2 reference")
        combined_path = workdir / "combined_reference_plus_homologs.fasta"
        write_fasta(combined, combined_path)
        mafft = resolve_executable(str(cfg.get("mafft", "mafft")), "MAFFT")
        alignment_path = outdir / "AAV_VP1_reference_focused_MSA.fasta"
        mafft_cmd = [mafft, "--auto", "--thread", str(threads), str(combined_path)]
        run_logged(mafft_cmd, workdir / "mafft.log", stdout_path=alignment_path)
        alignment, _ = read_fasta(alignment_path)
        log(f"Raw input unique homologs: {len(unique)}; duplicates removed: {len(duplicates)}")
    else:
        lengths = {len(x) for x in homologs.values()}
        if len(lengths) != 1:
            raise ValueError(
                "prealigned input has unequal sequence lengths. "
                "This is not a valid MSA; use input_mode='raw' if sequences are unaligned."
            )
        focus_input_id = safe_id(str(cfg.get("prealigned_reference_id", reference_id)))
        if focus_input_id not in homologs:
            raise ValueError(
                f"prealigned_reference_id='{focus_input_id}' not found. "
                f"Example available IDs: {list(homologs)[:15]}"
            )
        if homologs[focus_input_id].replace("-", "") != refseq:
            raise ValueError(
                "Selected prealigned focus row, after removing gaps, does not "
                "exactly equal the supplied AAV2 reference."
            )
        alignment = OrderedDict()
        for sid, seq in homologs.items():
            new_id = reference_id if sid == focus_input_id else sid
            if new_id in alignment:
                raise ValueError(f"Duplicate ID after focus-row rename: {new_id}")
            alignment[new_id] = seq
        # Exact duplicate aligned rows are removed; preserve original columns.
        focus_aligned = alignment[reference_id]
        seen_rows = {focus_aligned}
        dedup = OrderedDict([(reference_id, focus_aligned)])
        n_removed = 0
        for sid, seq in alignment.items():
            if sid == reference_id:
                continue
            if seq in seen_rows:
                n_removed += 1
                continue
            seen_rows.add(seq)
            dedup[sid] = seq
        alignment = dedup
        alignment_path = outdir / "AAV_VP1_reference_focused_MSA.fasta"
        write_fasta(alignment, alignment_path)
        log(f"Prealigned duplicate rows removed: {n_removed}")

    if reference_id not in alignment:
        raise RuntimeError("AAV2 focus sequence missing after alignment")
    lengths = {len(x) for x in alignment.values()}
    if len(lengths) != 1:
        raise RuntimeError(f"MSA rows have inconsistent lengths: {sorted(lengths)}")
    ref_aligned = alignment[reference_id]
    if ref_aligned.replace("-", "") != refseq:
        raise RuntimeError("Aligned focus sequence is not identical to reference after gap removal")
    if any(aa not in AA and aa != "-" for aa in ref_aligned):
        raise RuntimeError("Aligned focus row contains noncanonical symbols")
    aln_len = len(ref_aligned)
    log(f"MSA PASS: {len(alignment)} sequences × {aln_len} columns; focus length={len(refseq)}")

    # 3. Build explicit MSA <-> reference coordinate maps
    log("STEP 3/9: Build coordinate map and locate VRs")
    col_to_ref = []
    ref_to_col = {}
    pos = 0
    for col0, aa in enumerate(ref_aligned):
        if aa != "-":
            pos += 1
            col_to_ref.append(pos)
            ref_to_col[pos] = col0 + 1
        else:
            col_to_ref.append(0)
    if pos != len(refseq) or len(ref_to_col) != len(refseq):
        raise RuntimeError("Reference/MSA coordinate map failed completeness check")

    regions_cfg = cfg.get("regions")
    if not isinstance(regions_cfg, dict) or not regions_cfg:
        raise ValueError("config.yaml must contain a nonempty 'regions' mapping")
    region_ranges = OrderedDict()
    for name, motif in regions_cfg.items():
        start, end = locate_motif(refseq, str(motif), str(name))
        region_ranges[str(name)] = (start, end)
        log(f"{name}: VP1 {start}-{end} ({end-start+1} aa), motif={motif}")

    display_order = region_order_from_config(
        region_ranges, cfg.get("region_display_order", DEFAULT_REGION_ORDER)
    )

    map_rows = []
    for col1, refpos in enumerate(col_to_ref, start=1):
        map_rows.append({
            "MSA_column_1based": col1,
            "AAV2_VP1_position_1based": refpos if refpos else np.nan,
            "AAV2_reference_AA": ref_aligned[col1-1],
            "reference_gap_in_this_column": refpos == 0,
        })
    pd.DataFrame(map_rows).to_csv(outdir / "alignment_column_to_AAV2_reference.csv", index=False)

    region_rows = []
    for name, (start, end) in region_ranges.items():
        for vp1pos in range(start, end+1):
            region_rows.append({
                "region": name, "AAV2_VP1_position_1based": vp1pos,
                "reference_AA": refseq[vp1pos-1],
                "MSA_column_1based": ref_to_col[vp1pos],
            })
    pd.DataFrame(region_rows).to_csv(outdir / "VR_region_reference_coordinates.csv", index=False)

    # 4. Coverage and sequence QC
    log("STEP 4/9: Sequence coverage/QC filtering")
    min_cov = float(cfg.get("min_reference_coverage", 0.80))
    min_vr_cov = float(cfg.get("min_VR_coverage", 0.0))
    if not (0 <= min_cov <= 1 and 0 <= min_vr_cov <= 1):
        raise ValueError("Coverage thresholds must be between 0 and 1")
    qc_rows = []
    coverage_rows = []
    retained = OrderedDict([(reference_id, ref_aligned)])
    removed = []
    for sid, seq in alignment.items():
        if sid == reference_id:
            continue
        canonical_at_ref = [
            seq[k] in AA for k, refaa in enumerate(ref_aligned) if refaa != "-"
        ]
        ref_cov = sum(canonical_at_ref) / len(refseq)
        vr_covs = {}
        for region, (start, end) in region_ranges.items():
            cols = [ref_to_col[p] - 1 for p in range(start, end+1)]
            vr_covs[region] = sum(seq[c] in AA for c in cols) / len(cols)
        min_this_vr = min(vr_covs.values()) if vr_covs else 1.0
        keep = ref_cov >= min_cov and min_this_vr >= min_vr_cov
        row = {
            "sequence_id": sid,
            "aligned_length": len(seq),
            "ungapped_canonical_length": sum(aa in AA for aa in seq),
            "reference_coverage": ref_cov,
            "reference_coverage_pct": 100*ref_cov,
            "minimum_VR_coverage": min_this_vr,
            "minimum_VR_coverage_pct": 100*min_this_vr,
            "gap_fraction": seq.count("-") / len(seq),
            "ambiguous_count": sum(aa in AMBIGUOUS for aa in seq),
            "retained_for_plmc": keep,
        }
        for region, value in vr_covs.items():
            row[f"{region}_coverage"] = value
        qc_rows.append(row)
        coverage_rows.append(row.copy())
        if keep:
            retained[sid] = seq
        else:
            removed.append((sid, ref_cov, min_this_vr))
    alignment = retained
    if len(alignment) < 2:
        raise ValueError("Fewer than one homolog remains after coverage filtering")
    write_fasta(alignment, alignment_path)
    ref_aligned = alignment[reference_id]
    pd.DataFrame(qc_rows).to_csv(outdir / "sequence_QC.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(outdir / "coverage_QC.csv", index=False)
    log(
        f"Coverage filter: global >= {min_cov:.2f}; minimum VR >= {min_vr_cov:.2f}; "
        f"retained homologs={len(alignment)-1}; removed={len(removed)}"
    )
    for sid, gc, vc in removed[:15]:
        log(f"  Removed {sid}: global={gc:.3f}, min_VR={vc:.3f}")

    # Rebuild maps after filtering (columns unchanged, but verify focus unchanged)
    if ref_aligned.replace("-", "") != refseq:
        raise RuntimeError("Focus sequence changed unexpectedly during filtering")

    # 5. Conservation, plmc-specific normalization
    log("STEP 5/9: Conservation and plmc-specific input preparation")
    conservation_rows = []
    n_homologs = len(alignment) - 1
    for col0, refpos in enumerate(col_to_ref):
        if refpos == 0:
            continue
        values = [s[col0] for sid, s in alignment.items()
                  if sid != reference_id and s[col0] in AA]
        if values:
            freq = pd.Series(values).value_counts(normalize=True)
            entropy = float(-sum(p*np.log2(p) for p in freq.values))
            major = str(freq.index[0]); major_freq = float(freq.iloc[0])
        else:
            entropy = np.nan; major = "-"; major_freq = np.nan
        nvalid = len(values)
        conservation_rows.append({
            "AAV2_VP1_position": refpos,
            "reference_AA": refseq[refpos-1],
            "n_non_gap_canonical": nvalid,
            "n_homologs_after_filter": n_homologs,
            "gap_or_ambiguous_fraction": 1 - nvalid/n_homologs if n_homologs else np.nan,
            "most_common_AA": major,
            "major_AA_frequency": major_freq,
            "shannon_entropy_bits": entropy,
        })
    pd.DataFrame(conservation_rows).to_csv(
        outdir / "AAV2_reference_position_conservation.csv", index=False
    )

    plmc_alignment, ambiguity_counts = normalize_plmc_copy(alignment, reference_id)
    plmc_path = workdir / "AAV_VP1_plmc_input.fasta"
    write_fasta(plmc_alignment, plmc_path)
    if plmc_alignment[reference_id].replace("-", "") != refseq:
        raise RuntimeError("plmc focus sequence changed during ambiguity normalization")
    if len({len(s) for s in plmc_alignment.values()}) != 1:
        raise RuntimeError("plmc input alignment rows have unequal lengths")
    if any(aa not in AA and aa != "-" for aa in plmc_alignment[reference_id]):
        raise RuntimeError("Noncanonical symbol remains in plmc focus sequence")

    amb_df = pd.DataFrame([
        {"sequence_id": sid, "ambiguous_to_gap_count": n}
        for sid, n in ambiguity_counts.items()
    ])
    amb_df.to_csv(outdir / "plmc_ambiguity_conversion_QC.csv", index=False)

    # Explicit validation manifest for the focus row and coordinate systems.
    with (outdir / "plmc_input_validation.txt").open("w", encoding="utf-8") as h:
        h.write(f"focus_id={reference_id}\n")
        h.write(f"focus_ungapped_length={len(refseq)}\n")
        h.write(f"alignment_length={aln_len}\n")
        h.write(f"n_sequences={len(plmc_alignment)}\n")
        h.write(f"focus_sequence_matches_reference={plmc_alignment[reference_id].replace('-', '') == refseq}\n")
        h.write(f"focus_has_only_canonical_AA_and_gaps={all(x in AA or x == '-' for x in plmc_alignment[reference_id])}\n")
        h.write("Position coordinates are not assumed equivalent; see coordinate mapping CSVs.\n")

    # 6. Run plmc
    log("STEP 6/9: Run plmc")
    plmc_exe = resolve_executable(str(cfg["plmc"]), "plmc")
    ec_file = outdir / "AAV2_VP1_ECs.txt"
    params_file = outdir / "AAV2_VP1.params"
    weights_file = outdir / "sequence_weights.txt"
    for stale in (ec_file, params_file, weights_file):
        if stale.exists():
            stale.unlink()
    plmc_cmd = [
        plmc_exe,
        "-o", str(params_file),
        "-c", str(ec_file),
        "-f", reference_id,
        "-m", str(int(cfg.get("plmc_maxiter", 100))),
        "-le", str(float(cfg.get("plmc_lambda_e", 16.0))),
        "-lh", str(float(cfg.get("plmc_lambda_h", 0.01))),
        "-t", str(float(cfg.get("plmc_theta", 0.2))),
        "-n", str(threads),
    ]
    if bool(cfg.get("ignore_gaps", True)):
        plmc_cmd.append("-g")
    plmc_cmd += ["--save-weights", str(weights_file), str(plmc_path)]
    run_logged(plmc_cmd, workdir / "plmc_run.log")
    if not ec_file.is_file() or ec_file.stat().st_size == 0:
        raise RuntimeError("plmc returned success but EC output is missing/empty")
    if not params_file.is_file() or params_file.stat().st_size == 0:
        log("WARNING: plmc parameter file missing/empty; inspect plmc_run.log")
    log(f"plmc EC file size: {ec_file.stat().st_size:,} bytes")

    # Parse plmc log for rough diagnostics (not a substitute for convergence QC)
    plmc_log_text = (workdir / "plmc_run.log").read_text(
        encoding="utf-8", errors="replace"
    )
    meff_match = re.search(
        r"Effective number of samples:\s*([0-9.eE+-]+)", plmc_log_text
    )
    meff = float(meff_match.group(1)) if meff_match else np.nan
    valid_match = re.search(r"(\d+)\s+valid sequences out of\s+(\d+)", plmc_log_text)
    sites_match = re.search(r"(\d+)\s+sites out of\s+(\d+)", plmc_log_text)
    convergence_lines = [
        line.strip() for line in plmc_log_text.splitlines()
        if any(k in line.lower() for k in ["gradient optimization", "conver", "rounding_error"])
    ]
    pd.DataFrame([{
        "n_sequences_valid": int(valid_match.group(1)) if valid_match else np.nan,
        "n_sequences_input": int(valid_match.group(2)) if valid_match else len(alignment),
        "n_focus_sites_reported": int(sites_match.group(1)) if sites_match else np.nan,
        "n_alignment_columns_reported": int(sites_match.group(2)) if sites_match else aln_len,
        "Meff": meff,
        "Meff_over_L": meff / len(refseq) if np.isfinite(meff) else np.nan,
        "convergence_messages": " | ".join(convergence_lines),
    }]).to_csv(outdir / "plmc_run_diagnostics.csv", index=False)
    if np.isfinite(meff):
        log(f"plmc Meff={meff:.3f}; Meff/L={meff/len(refseq):.5f}")
        if meff < float(cfg.get("warn_meff_below", 50)):
            log(
                "WARNING: Meff is low. Coupling estimates may be unstable; "
                "interpret as exploratory and consider sequence de-redundancy/"
                "broader homolog sampling."
            )
    if any("rounding_error" in x.lower() for x in convergence_lines):
        log(
            "WARNING: plmc reported ROUNDING_ERROR. The run is not automatically "
            "discarded, but inspect plmc_run.log and assess parameter/score stability."
        )

    # 7. Parse and map output coordinates robustly
    log("STEP 7/9: Parse plmc ECs and infer coordinate convention")
    raw_ec = parse_plmc_ec(ec_file)
    mapped = map_plmc_coordinates(raw_ec, refseq, ref_aligned, col_to_ref, outdir)
    mapped.to_csv(outdir / "all_reference_coordinate_couplings.csv", index=False)
    chosen_mode = str(mapped["coordinate_convention"].iloc[0])
    log(
        f"Coordinate validation PASS: convention={chosen_mode}; "
        f"{len(mapped)} pair records; all focus amino acids match reference"
    )

    # 8. Extract VR subsets
    log("STEP 8/9: Extract VR intra/inter-region coupling tables")
    top_k = int(cfg.get("top_edges_per_region_pair", 12))
    if top_k < 1:
        raise ValueError("top_edges_per_region_pair must be >=1")
    all_pairs = make_pair_tables(mapped, region_ranges, display_order, outdir, top_k)

    # 9. Plots and manifest
    log("STEP 9/9: Generate heatmaps, network and run manifest")
    plot_heatmaps(all_pairs, region_ranges, display_order, outdir)
    plot_network(all_pairs, display_order, outdir, top_k)

    manifest = {
        "workflow": "AAV VP1 VR evolutionary coupling robust version",
        "script_version": "ultimate-1.0",
        "started_utc": run_started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "config_file": str(config_path),
        "input_fasta": str(input_fasta),
        "input_fasta_sha256": sha256_file(input_fasta),
        "reference_fasta": str(reference_fasta),
        "reference_fasta_sha256": sha256_file(reference_fasta),
        "reference_id": reference_id,
        "reference_length_aa": len(refseq),
        "input_mode": input_mode,
        "n_sequences_after_filter": len(alignment),
        "alignment_length": aln_len,
        "threads": threads,
        "min_reference_coverage": min_cov,
        "min_VR_coverage": min_vr_cov,
        "regions_VP1_1based": {
            name: {"start": int(a), "end": int(b), "length": int(b-a+1)}
            for name, (a, b) in region_ranges.items()
        },
        "region_display_order": display_order,
        "plmc_executable": plmc_exe,
        "plmc_coordinate_convention_inferred": chosen_mode,
        "plmc_Meff": meff if np.isfinite(meff) else None,
        "plmc_EC_records": int(len(mapped)),
        "notes": [
            "AAV2 VP1 coordinates are 1-based ungapped reference positions.",
            "MSA columns are 1-based alignment columns.",
            "plmc output positions were inferred by range and focus-AA identity checks.",
            "Ambiguous homolog residues were converted to gaps only in plmc input.",
            "Coupling scores are statistical associations, not direct H-bond energies.",
        ],
    }
    (outdir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    log("=" * 72)
    log("WORKFLOW COMPLETE")
    log(f"Output directory: {outdir}")
    log("Key QC files:")
    for name in [
        "sequence_QC.csv", "coverage_QC.csv",
        "alignment_column_to_AAV2_reference.csv",
        "VR_region_reference_coordinates.csv",
        "plmc_ambiguity_conversion_QC.csv",
        "plmc_input_validation.txt", "plmc_run_diagnostics.csv",
        "plmc_coordinate_convention_diagnostics.csv",
        "run_manifest.json",
    ]:
        log(f"  {outdir / name}")
    log(
        "Scientific caution: the previously observed Meff≈5 is far too small "
        "for confident long-range coevolution inference. Coordinate correctness "
        "does not solve insufficient sequence diversity."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FATAL: {type(exc).__name__}: {exc}")
        raise
