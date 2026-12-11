#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AAV peptide-library paired-end FASTQ analysis
- fastp paired-end QC + merge
- extract peptide-coding DNA between fixed flanks
- require unambiguous DNA and length divisible by 3
- translate, retain stop-containing peptides
- classify against motif families 1-113; Family 114 = unmatched 14-aa peptides
- summarize reads, unique peptides, stop rates, amino-acid positional frequencies
- write compressed peptide CSV.GZ tables, summary-only XLSX workbooks and PNG plots

Designed for Windows 10/11 + PyCharm or Linux, Python 3.10-3.12.
On Windows, install a native fastp.exe and configure FASTP_EXE below.
"""

from __future__ import annotations

import gzip
import gc
import json
import logging
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator, Tuple, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from Bio.Seq import Seq


# =============================================================================
# 0. USER CONFIGURATION -- EDIT THIS SECTION
# =============================================================================

# Recommended Windows/PyCharm folder layout:
# AAV_peplib_project/
#   aav_peplib_analysis.py
#   AAV_pepmotif_template.xlsx
#   fastq/
#       AAVpeplibBP1_R1.fastq
#       AAVpeplibBP1_R2.fastq
#       ...
#
# The project root is automatically set to the folder containing this script.
PROJECT_DIR = Path(__file__).resolve().parent

# FASTQ input folder. Change this if your FASTQ files are stored elsewhere.
INPUT_DIR = PROJECT_DIR / "fastq"

# Motif workbook. Keep it beside this script, or specify an absolute Windows path.
MOTIF_FILE = PROJECT_DIR / "AAV_pepmotif_template.xlsx"
MOTIF_SHEET = 0

# Output folder will be created automatically.
OUTPUT_DIR = PROJECT_DIR / "AAV_peplib_analysis"

# Native Windows fastp executable.
# Option A (recommended): set the full path to fastp.exe, keeping its DLL files
# in the same folder, e.g. r"C:\tools\fastp\fastp.exe".
# Option B: if fastp.exe is already in Windows PATH, use "fastp.exe".
FASTP_EXE = "/home/h666/anaconda3/bin/fastp"

#"IV", "IVL", "IVLC", "IVRAN", "VIII", "VIIIL", "VIIILC", "VIIIRAN"
SAMPLES = ["IV", "IVL", "IVLC", "IVRAN", "VIII", "VIIIL", "VIIILC", "VIIIRAN"]
FILE_PREFIX = ""
R1_SUFFIX = "_R1.fastq"
R2_SUFFIX = "_R2.fastq"

# Fixed sequences immediately flanking the peptide-coding DNA.
# These are taken from the library design supplied by the user.
LEFT_FLANK = ""
RIGHT_FLANK = ""

LEFT_FLANK_IV = "CTCTGATTGACCAGTACCTGTACTACCTG"
RIGHT_FLANK_IV = "CTCGGCTTCAGCCAAGGTGGGCCTAATAC"
LEFT_FLANK_VIII = "GAGGAATACGGTATCGTGGCGGACAACCTGCAG"
RIGHT_FLANK_VIII = "GGAACTGTCAACAGCCAGGGGGCCTTAC"


SPECIAL_FAMILY_114_LENGTH_AA_IV = 14
SPECIAL_FAMILY_114_LENGTH_AA_VIII = 8

# Allow a small number of substitutions in either fixed flank.
# Start with 0-2; increase only after inspecting extraction failure reads.
MAX_FLANK_MISMATCHES = 2

# fastp quality settings
THREADS = 12
QUALIFIED_QUALITY_PHRED = 20
UNQUALIFIED_PERCENT_LIMIT = 20
MAX_N_BASES = 0
MIN_READ_LENGTH = 80

# Translation / insert filters
MIN_INSERT_NT = 3
REQUIRE_ONLY_ACGT = True
REQUIRE_LENGTH_DIVISIBLE_BY_3 = True

# Family classification
SPECIAL_FAMILY_114_LENGTH_AA = 8
# X means a variable-length segment of any translated amino acids.
# A stop (*) is allowed only inside a variable X segment, not at a fixed motif residue.
ALLOW_STOP_WITHIN_X_SEGMENTS = True

# If multiple motifs match, primary family = highest fixed-AA count;
# ties are resolved by smallest Family number and flagged as ambiguous.
MAKE_PER_FAMILY_AA_HEATMAPS = True
MAX_HEATMAP_FAMILIES = 200

# Reuse existing merged FASTQ if present. Set True to rerun fastp.
FORCE_REPROCESS = False

# Reuse previously saved peptide/family/AA/QC tables when all are present.
# This avoids repeating FASTQ merging and translation after an interrupted run.
RESUME_FROM_SAVED_TABLES = True

# =============================================================================
# 1. LOGGING
# =============================================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUTPUT_DIR / "pipeline.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
LOG = logging.getLogger("AAV_peplib")


def log(msg: str):
    LOG.info(msg)


def save_csv_gz(df: pd.DataFrame, output_file: Path, label: str = "table") -> Path:
    """Save a potentially very large table as gzip-compressed CSV."""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    log(f"[SAVE] Writing {label}: {len(df):,} rows -> {output_file}")
    df.to_csv(output_file, index=False, compression="gzip")
    size_mb = output_file.stat().st_size / (1024 ** 2)
    log(f"[SAVE] Completed {label}: {size_mb:.1f} MB")
    return output_file


def check_executable(name):
    executable = str(name)
    try:
        result = subprocess.run(
            [executable, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        log(f"[CHECK] {name}: {(result.stdout or '').strip().splitlines()[:1]}")
    except FileNotFoundError:
        raise RuntimeError(
            f"Cannot run fastp executable: {executable}. "
            f"Check FASTP_EXE near the top of this script. "
            f"On Windows, download/extract fastp.exe and keep all DLL files "
            f"in the same folder as fastp.exe."
        )


# =============================================================================
# 2. FASTQ UTILITIES
# =============================================================================

def open_text(path: Path):
    path = Path(path)
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="ascii", errors="replace")
    return open(path, "rt", encoding="ascii", errors="replace")


def fastq_records(path: Path) -> Iterator[Tuple[str, str, str]]:
    """Yield (header, sequence, quality) from FASTQ."""
    with open_text(path) as handle:
        record_no = 0
        while True:
            h = handle.readline()
            if not h:
                break
            s = handle.readline()
            plus = handle.readline()
            q = handle.readline()
            record_no += 1
            if not (s and plus and q):
                raise ValueError(f"Truncated FASTQ record near record {record_no}: {path}")
            if not h.startswith("@") or not plus.startswith("+"):
                raise ValueError(f"Invalid FASTQ structure near record {record_no}: {path}")
            seq = s.strip().upper()
            qual = q.strip()
            if len(seq) != len(qual):
                raise ValueError(
                    f"Sequence/quality length mismatch at record {record_no}: {path}"
                )
            yield h.strip(), seq, qual


def count_fastq(path: Path) -> int:
    n = 0
    for _ in fastq_records(path):
        n += 1
    return n


def find_input_fastq(sample: str, read: str) -> Path:
    """Find plain or gzipped FASTQ, allowing .fastq or .fastq.gz."""
    stem = f"{FILE_PREFIX}{sample}_{read}"
    candidates = [
        INPUT_DIR / f"{stem}.fastq",
        INPUT_DIR / f"{stem}.fastq.gz",
        INPUT_DIR / f"{stem}.fq",
        INPUT_DIR / f"{stem}.fq.gz",
    ]
    found = [p for p in candidates if p.exists()]
    if len(found) == 0:
        raise FileNotFoundError(
            f"Cannot find {read} for {sample}. Tried: "
            + ", ".join(str(x) for x in candidates)
        )
    if len(found) > 1:
        raise RuntimeError(f"Multiple possible files for {sample} {read}: {found}")
    return found[0]


# =============================================================================
# 3. FASTP QC + PAIRED-END MERGING
# =============================================================================

def run_fastp(sample: str, r1: Path, r2: Path, sample_dir: Path) -> Tuple[Path, Path]:
    merged = sample_dir / f"{sample}.merged.fastq.gz"
    json_report = sample_dir / f"{sample}.fastp.json"
    html_report = sample_dir / f"{sample}.fastp.html"
    unmerged_r1 = sample_dir / f"{sample}.unmerged_R1.fastq.gz"
    unmerged_r2 = sample_dir / f"{sample}.unmerged_R2.fastq.gz"

    if merged.exists() and json_report.exists() and not FORCE_REPROCESS:
        log(f"[REUSE] Existing merged FASTQ found: {merged}")
        return merged, json_report

    cmd = [
        str(FASTP_EXE),
        "-i", str(r1),
        "-I", str(r2),
        "-o", str(unmerged_r1),
        "-O", str(unmerged_r2),
        "--merge",
        "--merged_out", str(merged),
        "--disable_adapter_trimming",
        "--qualified_quality_phred", str(QUALIFIED_QUALITY_PHRED),
        "--unqualified_percent_limit", str(UNQUALIFIED_PERCENT_LIMIT),
        "--n_base_limit", str(MAX_N_BASES),
        "--length_required", str(MIN_READ_LENGTH),
        "--thread", str(THREADS),
        "--json", str(json_report),
        "--html", str(html_report),
        "--verbose",
    ]

    log(f"[FASTP] Starting QC + PE merge for {sample}")
    log("[FASTP] " + " ".join(cmd))
    start = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        log(proc.stdout[-6000:])
        raise RuntimeError(f"fastp failed for {sample}, return code={proc.returncode}")
    log(f"[FASTP] Completed {sample} in {(time.time()-start)/60:.2f} min")
    if not merged.exists():
        raise RuntimeError(f"fastp finished but merged output is missing: {merged}")
    return merged, json_report



def read_fastp_summary(json_file: Path) -> Dict:
    """
    Read fastp JSON report.
    Recover from invalid backslash escapes that may occur
    in Windows-generated fastp JSON metadata.
    """

    if not json_file.exists():
        log(f"[WARNING] fastp JSON not found: {json_file}")
        return {}

    log(f"[JSON] Reading fastp report: {json_file}")

    raw = json_file.read_text(encoding="utf-8-sig")

    try:
        data = json.loads(raw)
        log("[JSON] Standard JSON parsing successful")

    except json.JSONDecodeError as e:

        log(
            f"[WARNING] Invalid JSON escape detected: "
            f"line={e.lineno}, column={e.colno}, "
            f"position={e.pos}"
        )

        # Print the problematic line for debugging
        lines = raw.splitlines()

        if 0 < e.lineno <= len(lines):
            log(
                "[JSON DEBUG] Problematic line: "
                + repr(lines[e.lineno - 1])
            )

        # Escape backslashes that are NOT valid JSON escapes.
        # Valid JSON escapes: \" \\ \/ \b \f \n \r \t \uXXXX
        fixed = re.sub(
            r'\\(?!["\\/bfnrtu])',
            r'\\\\',
            raw
        )

        try:
            data = json.loads(fixed)
            log(
                "[JSON] Successfully recovered JSON "
                "after fixing invalid backslash escapes"
            )

        except json.JSONDecodeError as e2:
            log(
                f"[ERROR] JSON recovery failed: "
                f"line={e2.lineno}, column={e2.colno}"
            )
            raise RuntimeError(
                f"Cannot parse fastp JSON report: {json_file}. "
                f"Please inspect the original JSON file."
            ) from e2

    before = data.get("summary", {}).get("before_filtering", {})
    after = data.get("summary", {}).get("after_filtering", {})

    result = {
        "raw_reads_total_R1_plus_R2": int(
            before.get("total_reads", 0)
        ),
        "after_filter_reads_total_R1_plus_R2": int(
            after.get("total_reads", 0)
        ),
        "raw_bases": int(before.get("total_bases", 0)),
        "after_filter_bases": int(after.get("total_bases", 0)),
        "before_q30_rate": float(before.get("q30_rate", 0)),
        "after_q30_rate": float(after.get("q30_rate", 0)),
        "before_gc_content": float(before.get("gc_content", 0)),
        "after_gc_content": float(after.get("gc_content", 0)),
    }

    log(
        f"[JSON] QC summary loaded: "
        f"raw_reads={result['raw_reads_total_R1_plus_R2']:,}, "
        f"filtered_reads={result['after_filter_reads_total_R1_plus_R2']:,}"
    )

    return result



# =============================================================================
# 4. FLANK FINDING AND INSERT EXTRACTION
# =============================================================================

def best_hamming_anchor(seq: str, anchor: str, start_at: int = 0,
                        max_mismatches: int = 2) -> Optional[Tuple[int, int]]:
    """
    Find the best ungapped anchor match.
    Returns (start_position, mismatch_count); None if no match within threshold.
    """
    anchor = anchor.upper()
    best = None
    last_start = len(seq) - len(anchor)
    if last_start < start_at:
        return None

    for pos in range(max(0, start_at), last_start + 1):
        window = seq[pos:pos + len(anchor)]
        mismatches = sum(a != b for a, b in zip(window, anchor))
        if best is None or mismatches < best[1]:
            best = (pos, mismatches)
            if mismatches == 0:
                break
    if best is not None and best[1] <= max_mismatches:
        return best
    return None


def extract_insert_one_orientation(seq: str) -> Optional[Tuple[str, int, int]]:
    left = best_hamming_anchor(seq, LEFT_FLANK, 0, MAX_FLANK_MISMATCHES)
    if left is None:
        return None
    left_pos, left_mm = left
    after_left = left_pos + len(LEFT_FLANK)

    right = best_hamming_anchor(seq, RIGHT_FLANK, after_left, MAX_FLANK_MISMATCHES)
    if right is None:
        return None
    right_pos, right_mm = right

    if right_pos < after_left:
        return None

    insert = seq[after_left:right_pos]
    return insert, left_mm, right_mm


def extract_insert(seq: str) -> Tuple[Optional[str], str, int, int]:
    """
    Try expected R1/merged orientation first, then reverse-complement orientation.
    """
    result = extract_insert_one_orientation(seq)
    if result is not None:
        insert, lmm, rmm = result
        return insert, "forward", lmm, rmm

    rc = str(Seq(seq).reverse_complement())
    result = extract_insert_one_orientation(rc)
    if result is not None:
        insert, lmm, rmm = result
        return insert, "reverse_complement", lmm, rmm

    return None, "anchor_not_found", -1, -1


# =============================================================================
# 5. MOTIF TABLE AND FAMILY CLASSIFICATION
# =============================================================================

def normalize_column_name(x: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(x).strip().lower())


def load_motifs(path: Path, sheet=0) -> List[Dict]:
    if not path.exists():
        raise FileNotFoundError(f"Motif workbook not found: {path}")

    df = pd.read_excel(path, sheet_name=sheet)
    colmap = {normalize_column_name(c): c for c in df.columns}

    family_col = colmap.get("family")
    aa_col = colmap.get("aaseq") or colmap.get("motif") or colmap.get("sequence")
    target_col = colmap.get("target")
    length_col = colmap.get("length")

    if family_col is None or aa_col is None:
        raise ValueError(
            f"Motif file needs columns 'Family' and 'AA_seq'. Found: {list(df.columns)}"
        )

    motifs = []
    for _, row in df.iterrows():
        try:
            fam = int(float(row[family_col]))
        except Exception:
            continue

        aa = str(row[aa_col]).strip().upper()
        if aa in ("", "NAN", "NONE"):
            continue

        # Family 114 is handled separately by length, not by its all-X placeholder.
        if fam == 114:
            continue
        if fam < 1 or fam > 113:
            continue

        aa = re.sub(r"\s+", "", aa)
        if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYX]+", aa):
            log(f"[WARNING] Ignoring Family {fam}: invalid motif string {aa}")
            continue

        # X-runs represent variable-length segments. '*' is allowed only in X regions
        # if configured; it is never allowed to replace a fixed amino acid.
        wildcard = "[ACDEFGHIKLMNPQRSTVWY*]*" if ALLOW_STOP_WITHIN_X_SEGMENTS else "[ACDEFGHIKLMNPQRSTVWY]*"
        regex_body = re.sub(r"X+", lambda m: wildcard, aa)
        regex = re.compile("^" + regex_body + "$")

        fixed_count = sum(1 for ch in aa if ch != "X")
        target = str(row[target_col]).strip() if target_col and pd.notna(row[target_col]) else ""
        length = row[length_col] if length_col and pd.notna(row[length_col]) else ""

        motifs.append({
            "family": fam,
            "target": target,
            "length_in_file": length,
            "aa_pattern": aa,
            "regex": regex,
            "fixed_aa_count": fixed_count,
            "wildcard_segments": len(re.findall(r"X+", aa)),
        })

    if not motifs:
        raise ValueError("No valid Family 1-113 motifs were loaded.")
    motifs.sort(key=lambda x: x["family"])
    log(f"[MOTIF] Loaded {len(motifs)} motifs from {path}")
    return motifs


def classify_peptide(peptide: str, motifs: List[Dict]) -> Dict:
    matches = []
    for m in motifs:
        if m["regex"].fullmatch(peptide):
            matches.append(m)

    if matches:
        # Most fixed amino acids = most specific motif.
        best_fixed = max(m["fixed_aa_count"] for m in matches)
        best = [m for m in matches if m["fixed_aa_count"] == best_fixed]

        # If same specificity, keep ambiguity in output; choose smallest family for
        # mutually exclusive primary-count summaries.
        best.sort(key=lambda x: x["family"])
        primary = best[0]
        ambiguous = len(best) > 1

        return {
            "family_primary": f"Family {primary['family']}",
            "family_id_primary": primary["family"],
            "family_matches": ";".join(f"Family {m['family']}" for m in matches),
            "family_ambiguous": ambiguous,
            "match_fixed_aa_count": primary["fixed_aa_count"],
        }

    if len(peptide) == SPECIAL_FAMILY_114_LENGTH_AA:
        return {
            "family_primary": "Family 114",
            "family_id_primary": 114,
            "family_matches": "Family 114 (14-aa unmatched)",
            "family_ambiguous": False,
            "match_fixed_aa_count": 0,
        }

    return {
        "family_primary": "Others",
        "family_id_primary": 0,
        "family_matches": "Others",
        "family_ambiguous": False,
        "match_fixed_aa_count": 0,
    }


# =============================================================================
# 6. PER-SAMPLE READ PROCESSING
# =============================================================================

def process_sample(sample: str, motifs: List[Dict]) -> Tuple[pd.DataFrame, Dict]:
    sample_dir = OUTPUT_DIR / sample
    sample_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 78)
    log(f"[SAMPLE] START {sample}")
    log("=" * 78)

    r1 = find_input_fastq(sample, "R1")
    r2 = find_input_fastq(sample, "R2")
    log(f"[INPUT] R1={r1} ({r1.stat().st_size/1e6:.1f} MB)")
    log(f"[INPUT] R2={r2} ({r2.stat().st_size/1e6:.1f} MB)")

    merged, fastp_json = run_fastp(sample, r1, r2, sample_dir)
    qc = read_fastp_summary(fastp_json)
    log(f"[QC] raw reads total (R1+R2)={qc.get('raw_reads_total_R1_plus_R2', 0):,}")
    log(f"[QC] after-filter reads total (R1+R2)={qc.get('after_filter_reads_total_R1_plus_R2', 0):,}")

    merged_count = 0
    extracted_count = 0
    divisible_count = 0
    valid_dna_count = 0
    stop_read_count = 0
    ambiguous_dna_count = 0

    status_counts = Counter()
    peptide_read_counts = Counter()
    peptide_dna_variants = defaultdict(Counter)
    peptide_stop_reads = Counter()
    peptide_dna_lengths = defaultdict(Counter)

    log(f"[MERGE] Counting merged reads and extracting peptide inserts from {merged}")
    t0 = time.time()

    for header, seq, qual in fastq_records(merged):
        merged_count += 1
        insert, orientation, lmm, rmm = extract_insert(seq)

        if insert is None:
            status_counts["anchor_not_found"] += 1
            continue

        extracted_count += 1
        status_counts["anchor_found"] += 1
        status_counts[f"orientation_{orientation}"] += 1

        if len(insert) < MIN_INSERT_NT:
            status_counts["insert_too_short"] += 1
            continue

        if REQUIRE_ONLY_ACGT and not re.fullmatch(r"[ACGT]+", insert):
            ambiguous_dna_count += 1
            status_counts["ambiguous_or_non_ACGT"] += 1
            continue

        if REQUIRE_LENGTH_DIVISIBLE_BY_3 and len(insert) % 3 != 0:
            status_counts["length_not_divisible_by_3"] += 1
            continue

        divisible_count += 1
        peptide = str(Seq(insert).translate(table=1, to_stop=False))
        if not peptide:
            status_counts["empty_translation"] += 1
            continue

        valid_dna_count += 1
        peptide_read_counts[peptide] += 1
        peptide_dna_variants[peptide][insert] += 1
        peptide_dna_lengths[peptide][len(insert)] += 1

        if "*" in peptide:
            stop_read_count += 1
            peptide_stop_reads[peptide] += 1
            status_counts["stop_containing_reads"] += 1
        else:
            status_counts["no_stop_reads"] += 1

        if merged_count % 100000 == 0:
            elapsed = (time.time() - t0) / 60
            log(
                f"[PROGRESS] {sample}: merged={merged_count:,}; "
                f"insert_extracted={extracted_count:,}; "
                f"valid_in_frame={valid_dna_count:,}; elapsed={elapsed:.1f} min"
            )

    log(f"[DONE] {sample}: merged reads={merged_count:,}")
    log(f"[DONE] {sample}: anchor extracted={extracted_count:,}")
    log(f"[DONE] {sample}: in-frame valid inserts={valid_dna_count:,}")
    log(f"[DONE] {sample}: unique translated peptides={len(peptide_read_counts):,}")

    # One row per unique translated peptide; reads with identical AA sequence collapse.
    peptide_rows = []
    for peptide, read_count in peptide_read_counts.items():
        cls = classify_peptide(peptide, motifs)
        dna_counter = peptide_dna_variants[peptide]
        most_common_dna, most_common_dna_count = dna_counter.most_common(1)[0]
        peptide_rows.append({
            "Sample": sample,
            "Peptide_AA": peptide,
            "Peptide_length_AA": len(peptide),
            "Read_count": int(read_count),
            "Unique_DNA_variants": len(dna_counter),
            "Most_common_DNA": most_common_dna,
            "Most_common_DNA_read_count": int(most_common_dna_count),
            "Stop_present": "*" in peptide,
            "Stop_read_count": int(peptide_stop_reads.get(peptide, 0)),
            **cls,
        })

    peptide_df = pd.DataFrame(peptide_rows)
    if not peptide_df.empty:
        peptide_df = peptide_df.sort_values(
            ["Read_count", "Peptide_AA"], ascending=[False, True]
        ).reset_index(drop=True)

    qc.update({
        "Sample": sample,
        "merged_reads": merged_count,
        "anchor_extracted_reads": extracted_count,
        "in_frame_insert_reads": divisible_count,
        "valid_translated_reads": valid_dna_count,
        "unique_peptide_sequences": len(peptide_read_counts),
        "stop_containing_reads": stop_read_count,
        "ambiguous_or_non_ACGT_reads": ambiguous_dna_count,
        "anchor_extraction_rate_of_merged": (
            extracted_count / merged_count if merged_count else 0
        ),
        "valid_insert_rate_of_merged": (
            valid_dna_count / merged_count if merged_count else 0
        ),
        "stop_read_fraction": (
            stop_read_count / valid_dna_count if valid_dna_count else 0
        ),
    })

    for key, value in status_counts.items():
        qc[f"status_{key}"] = int(value)

    # Save the large peptide table immediately in compressed form.
    # Excel worksheets are limited to 1,048,576 rows.
    peptide_file = sample_dir / f"{sample}_peptide_counts.csv.gz"
    save_csv_gz(peptide_df, peptide_file, label=f"{sample} peptide counts")

    return peptide_df, qc


# =============================================================================
# 7. SUMMARIES AND POSITIONAL AMINO-ACID FREQUENCIES
# =============================================================================

def build_family_summary(peptide_df: pd.DataFrame, sample: str) -> pd.DataFrame:
    family_order = [f"Family {i}" for i in range(1, 115)] + ["Others"]
    if peptide_df.empty:
        return pd.DataFrame({
            "Sample": sample,
            "Family_primary": family_order,
            "Unique_peptides": 0,
            "Read_count": 0,
            "Read_fraction": 0.0,
            "Unique_peptide_fraction": 0.0,
            "Stop_unique_peptides": 0,
            "Stop_reads": 0,
            "Stop_fraction_within_family_reads": 0.0,
            "Stop_fraction_within_family_unique": 0.0,
        })

    rows = []
    total_reads = int(peptide_df["Read_count"].sum())
    total_unique = len(peptide_df)

    for fam in family_order:
        sub = peptide_df[peptide_df["family_primary"] == fam]
        reads = int(sub["Read_count"].sum()) if not sub.empty else 0
        unique = len(sub)
        stop_unique = int(sub["Stop_present"].sum()) if not sub.empty else 0
        stop_reads = int(sub["Stop_read_count"].sum()) if not sub.empty else 0

        rows.append({
            "Sample": sample,
            "Family_primary": fam,
            "Unique_peptides": unique,
            "Read_count": reads,
            "Read_fraction": reads / total_reads if total_reads else 0,
            "Unique_peptide_fraction": unique / total_unique if total_unique else 0,
            "Stop_unique_peptides": stop_unique,
            "Stop_reads": stop_reads,
            "Stop_fraction_within_family_reads": stop_reads / reads if reads else 0,
            "Stop_fraction_within_family_unique": stop_unique / unique if unique else 0,
        })

    return pd.DataFrame(rows)


def build_aa_position_frequency(peptide_df: pd.DataFrame, sample: str) -> pd.DataFrame:
    """
    Position = raw N-terminal position in the translated peptide.
    Frequencies are calculated both read-weighted and unique-peptide-weighted.
    This is not motif/gap alignment; see explanation in the report.
    """
    aa_alphabet = list("ACDEFGHIKLMNPQRSTVWY*")
    records = []

    if peptide_df.empty:
        return pd.DataFrame(columns=[
            "Sample", "Family_primary", "Position", "AA", "Read_count",
            "Read_weighted_frequency", "Unique_peptide_count",
            "Unique_peptide_weighted_frequency"
        ])

    for family, sub in peptide_df.groupby("family_primary"):
        read_counts = defaultdict(Counter)
        unique_counts = defaultdict(Counter)
        read_denominators = Counter()
        unique_denominators = Counter()

        for _, row in sub.iterrows():
            peptide = str(row["Peptide_AA"])
            reads = int(row["Read_count"])
            for pos, aa in enumerate(peptide, start=1):
                read_counts[pos][aa] += reads
                unique_counts[pos][aa] += 1
                read_denominators[pos] += reads
                unique_denominators[pos] += 1

        max_pos = max(read_denominators.keys()) if read_denominators else 0
        for pos in range(1, max_pos + 1):
            for aa in aa_alphabet:
                rc = int(read_counts[pos].get(aa, 0))
                uc = int(unique_counts[pos].get(aa, 0))
                records.append({
                    "Sample": sample,
                    "Family_primary": family,
                    "Position": pos,
                    "AA": aa,
                    "Read_count": rc,
                    "Read_weighted_frequency": (
                        rc / read_denominators[pos] if read_denominators[pos] else 0
                    ),
                    "Unique_peptide_count": uc,
                    "Unique_peptide_weighted_frequency": (
                        uc / unique_denominators[pos] if unique_denominators[pos] else 0
                    ),
                })

    return pd.DataFrame(records)


# =============================================================================
# 8. PLOTS
# =============================================================================

def save_plots(sample: str, peptide_df: pd.DataFrame,
               family_df: pd.DataFrame, aa_df: pd.DataFrame,
               sample_dir: Path):
    sns.set_theme(style="whitegrid", context="talk")

    # 1. Family read distribution
    plot_df = family_df[family_df["Read_count"] > 0].copy()
    if not plot_df.empty:
        plot_df = plot_df.sort_values("Read_count", ascending=False)
        plt.figure(figsize=(16, 7))
        ax = sns.barplot(data=plot_df, x="Family_primary", y="Read_count", color="#4776A8")
        ax.set_yscale("log")
        ax.set_xlabel("Primary family")
        ax.set_ylabel("Read count (log scale)")
        ax.set_title(f"{sample}: peptide reads by family")
        ax.tick_params(axis="x", rotation=90, labelsize=8)
        plt.tight_layout()
        plt.savefig(sample_dir / f"{sample}_family_read_counts.png", dpi=300)
        plt.close()

        # 2. Family read fraction
        plt.figure(figsize=(16, 7))
        plot_df2 = plot_df.sort_values("Read_fraction", ascending=False)
        ax = sns.barplot(
            data=plot_df2, x="Family_primary", y="Read_fraction", color="#E28E65"
        )
        ax.set_xlabel("Primary family")
        ax.set_ylabel("Fraction of valid peptide reads")
        ax.set_title(f"{sample}: family read fractions")
        ax.tick_params(axis="x", rotation=90, labelsize=8)
        plt.tight_layout()
        plt.savefig(sample_dir / f"{sample}_family_read_fraction.png", dpi=300)
        plt.close()

        # 3. Stop rate by family
        plt.figure(figsize=(16, 7))
        plot_df3 = plot_df.sort_values(
            "Stop_fraction_within_family_reads", ascending=False
        )
        ax = sns.barplot(
            data=plot_df3,
            x="Family_primary",
            y="Stop_fraction_within_family_reads",
            color="#B84A62",
        )
        ax.set_xlabel("Primary family")
        ax.set_ylabel("Stop-containing reads / family reads")
        ax.set_ylim(0, 1)
        ax.set_title(f"{sample}: stop-containing read fraction by family")
        ax.tick_params(axis="x", rotation=90, labelsize=8)
        plt.tight_layout()
        plt.savefig(sample_dir / f"{sample}_stop_fraction_by_family.png", dpi=300)
        plt.close()

    # 4. AA positional frequency heatmaps; raw N-terminal position.
    if MAKE_PER_FAMILY_AA_HEATMAPS and not aa_df.empty:
        families = (
            peptide_df.groupby("family_primary")["Read_count"].sum()
            .sort_values(ascending=False).index.tolist()
        )
        families = families[:MAX_HEATMAP_FAMILIES]
        aa_order = list("ACDEFGHIKLMNPQRSTVWY*")

        heat_dir = sample_dir / "AA_position_heatmaps"
        heat_dir.mkdir(exist_ok=True)

        for fam in families:
            sub = aa_df[aa_df["Family_primary"] == fam]
            if sub.empty:
                continue
            mat = sub.pivot(
                index="AA", columns="Position", values="Read_weighted_frequency"
            ).fillna(0)
            mat = mat.reindex(aa_order).fillna(0)

            plt.figure(figsize=(max(8, mat.shape[1] * 0.45), 7))
            sns.heatmap(
                mat,
                cmap="viridis",
                vmin=0,
                vmax=max(0.05, float(mat.to_numpy().max())),
                linewidths=0.15,
                linecolor="white",
                cbar_kws={"label": "Read-weighted amino-acid frequency"},
            )
            plt.title(f"{sample} | {fam} | N-terminal position")
            plt.xlabel("Position from peptide N-terminus")
            plt.ylabel("Amino acid")
            plt.tight_layout()
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", fam)
            plt.savefig(heat_dir / f"{sample}_{safe}_AA_position.png", dpi=250)
            plt.close()

    log(f"[PLOT] Completed plots for {sample}")


# =============================================================================
# 9. EXCEL EXPORT
# =============================================================================

def save_sample_workbook(sample: str, peptide_df: pd.DataFrame,
                         family_df: pd.DataFrame, aa_df: pd.DataFrame,
                         qc_df: pd.DataFrame, sample_dir: Path):
    """
    Write compact summary tables to Excel.

    Full peptide and ambiguous-match tables are stored as CSV.GZ because
    they can exceed Excel's 1,048,576-row worksheet limit.
    """
    out_xlsx = sample_dir / f"{sample}_analysis.xlsx"
    ambiguous_file = sample_dir / f"{sample}_ambiguous_matches.csv.gz"

    if not peptide_df.empty and "family_ambiguous" in peptide_df.columns:
        ambiguous = peptide_df.loc[
            peptide_df["family_ambiguous"].fillna(False)
        ].copy()
    else:
        ambiguous = pd.DataFrame(columns=peptide_df.columns)

    save_csv_gz(
        ambiguous, ambiguous_file,
        label=f"{sample} ambiguous peptide matches"
    )

    # Write QC first so the workbook always has a visible worksheet.
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        qc_df.to_excel(writer, sheet_name="QC_summary", index=False)
        family_df.to_excel(writer, sheet_name="Family_summary", index=False)

        excel_max_data_rows = 1_048_575
        if len(aa_df) <= excel_max_data_rows:
            aa_df.to_excel(writer, sheet_name="AA_position_frequency", index=False)
        else:
            log(
                f"[WARNING] {sample} AA-position table has {len(aa_df):,} rows; "
                "saving it as CSV.GZ instead of Excel."
            )
            save_csv_gz(
                aa_df,
                sample_dir / f"{sample}_AA_position_frequency.csv.gz",
                label=f"{sample} AA-position frequencies"
            )

    log(f"[SAVE] Summary workbook: {out_xlsx}")


# =============================================================================
# 10. MAIN
# =============================================================================

def main():

    log("=" * 90)
    log("[START] AAV peptide library analysis")
    log(f"[CONFIG] INPUT_DIR={INPUT_DIR}")
    log(f"[CONFIG] MOTIF_FILE={MOTIF_FILE}")
    log(f"[CONFIG] OUTPUT_DIR={OUTPUT_DIR}")
    log(f"[CONFIG] samples={SAMPLES}")
    log("[CONFIG] Full peptide tables are stored as per-sample CSV.GZ files.")
    log("[CONFIG] Excel workbooks contain summary tables only.")
    log(f"[CONFIG] RESUME_FROM_SAVED_TABLES={RESUME_FROM_SAVED_TABLES}")
    log("=" * 90)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"INPUT_DIR does not exist: {INPUT_DIR}")
    check_executable(FASTP_EXE)

    motifs = load_motifs(MOTIF_FILE, MOTIF_SHEET)

    # Keep only compact cross-sample summaries in memory.
    all_qc = []
    all_families = []
    all_aa = []

    global LEFT_FLANK, RIGHT_FLANK, SPECIAL_FAMILY_114_LENGTH_AA
    for i, sample in enumerate(SAMPLES, start=1):
        if sample in ("IV", "IVL", "IVLC", "IVRAN"):
            LEFT_FLANK = LEFT_FLANK_IV
            RIGHT_FLANK = RIGHT_FLANK_IV
            SPECIAL_FAMILY_114_LENGTH_AA = SPECIAL_FAMILY_114_LENGTH_AA_IV

        if sample in ("VIII", "VIIIL", "VIIILC", "VIIIRAN"):
            LEFT_FLANK = LEFT_FLANK_VIII
            RIGHT_FLANK = RIGHT_FLANK_VIII
            SPECIAL_FAMILY_114_LENGTH_AA = SPECIAL_FAMILY_114_LENGTH_AA_VIII


        log(f"[MAIN] Sample {i}/{len(SAMPLES)}: {sample}")
        sample_dir = OUTPUT_DIR / sample
        sample_dir.mkdir(parents=True, exist_ok=True)

        peptide_gz = sample_dir / f"{sample}_peptide_counts.csv.gz"
        peptide_csv = sample_dir / f"{sample}_peptide_counts.csv"
        family_csv = sample_dir / f"{sample}_family_summary.csv"
        aa_csv = sample_dir / f"{sample}_AA_position_frequency.csv"
        qc_csv = sample_dir / f"{sample}_QC_summary.csv"

        reusable_table = (
            RESUME_FROM_SAVED_TABLES
            and (peptide_gz.exists() or peptide_csv.exists())
            and family_csv.exists()
            and aa_csv.exists()
            and qc_csv.exists()
        )

        if reusable_table:
            peptide_source = peptide_gz if peptide_gz.exists() else peptide_csv
            log(
                f"[RESUME] Reusing saved tables for {sample}; "
                f"loading {peptide_source}"
            )
            peptide_df = pd.read_csv(peptide_source, low_memory=False)
            family_df = pd.read_csv(family_csv)
            aa_df = pd.read_csv(aa_csv)
            qc_df = pd.read_csv(qc_csv)
            qc = qc_df.iloc[0].to_dict() if not qc_df.empty else {"Sample": sample}

            # Convert an old uncompressed peptide CSV to gzip once.
            if not peptide_gz.exists():
                save_csv_gz(
                    peptide_df, peptide_gz,
                    label=f"{sample} peptide counts (resumed conversion)"
                )
        else:
            log(f"[PROCESS] No complete saved table set for {sample}; processing FASTQ.")
            peptide_df, qc = process_sample(sample, motifs)
            family_df = build_family_summary(peptide_df, sample)
            aa_df = build_aa_position_frequency(peptide_df, sample)
            qc_df = pd.DataFrame([qc])

            family_df.to_csv(family_csv, index=False)
            aa_df.to_csv(aa_csv, index=False)
            qc_df.to_csv(qc_csv, index=False)

        save_plots(sample, peptide_df, family_df, aa_df, sample_dir)
        save_sample_workbook(
            sample, peptide_df, family_df, aa_df, qc_df, sample_dir
        )

        all_qc.append(qc_df)
        all_families.append(family_df)
        all_aa.append(aa_df)

        log(f"[MAIN] Finished {sample} ({i}/{len(SAMPLES)})")

        del peptide_df, family_df, aa_df, qc_df, qc
        gc.collect()
        log(f"[MEMORY] Released per-sample objects after {sample}")

    # Combined cross-sample summary tables only; full peptide tables stay per-sample.
    combined_qc = pd.concat(all_qc, ignore_index=True) if all_qc else pd.DataFrame()
    combined_families = (
        pd.concat(all_families, ignore_index=True) if all_families else pd.DataFrame()
    )
    combined_aa = pd.concat(all_aa, ignore_index=True) if all_aa else pd.DataFrame()

    combined_qc.to_csv(OUTPUT_DIR / "ALL_samples_QC_summary.csv", index=False)
    combined_families.to_csv(
        OUTPUT_DIR / "ALL_samples_family_summary.csv", index=False
    )
    combined_aa.to_csv(
        OUTPUT_DIR / "ALL_samples_AA_position_frequency.csv", index=False
    )

    combined_xlsx = OUTPUT_DIR / "ALL_samples_AAVpeplib_summary.xlsx"
    with pd.ExcelWriter(combined_xlsx, engine="openpyxl") as writer:
        combined_qc.to_excel(writer, sheet_name="QC_summary", index=False)
        combined_families.to_excel(writer, sheet_name="Family_summary", index=False)

        if len(combined_aa) <= 1_048_575:
            combined_aa.to_excel(
                writer, sheet_name="AA_position_frequency", index=False
            )
        else:
            log(
                f"[WARNING] Combined AA-position table has {len(combined_aa):,} rows; "
                "it remains available as CSV."
            )

    log("=" * 90)
    log("[SUCCESS] All configured samples completed.")
    log(f"[OUTPUT] {OUTPUT_DIR}")
    log(f"[OUTPUT] Combined summary workbook: {combined_xlsx}")
    log("[OUTPUT] Full peptide tables: <sample>/<sample>_peptide_counts.csv.gz")
    log("[NOTE] Review per-sample fastp HTML reports and QC_summary before interpretation.")
    log("=" * 90)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        LOG.exception(f"[FATAL] Pipeline failed: {exc}")
        sys.exit(1)