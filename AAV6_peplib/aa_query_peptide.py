
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AAV peptide sequence lookup tool

Features
--------
1. Exact peptide lookup across all libraries.
2. Motif lookup: X represents exactly one arbitrary amino acid.
3. Print read counts, frequencies, family annotation.
4. Retrieve precomputed pairwise enrichment statistics.
5. Save query results to CSV.

Input files:
    RESULTS_DIR/
        Pep/Pep_peptide_counts.csv.gz
        Ran/Ran_peptide_counts.csv.gz
        ...
        evolutionary_analysis/
            pairwise_enrichment/
                Pep_to_P0_log_enrichment.csv.gz
                ...

No recalculation of the full analysis pipeline.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd


# ============================================================
# 1. USER CONFIGURATION
# ============================================================

# 原始子文库分析结果目录
RESULTS_DIR = Path(
    r"G:\software\OneDrive\Postdoc_GIBH\primer and gene and sequencing"
    r"\HTseq\AAVpeplib\AAV_peplib_analysis"
)

# 完整进化分析结果目录
EVOLUTION_DIR = RESULTS_DIR / "evolutionary_analysis"

# 输出目录
OUTPUT_DIR = EVOLUTION_DIR / "sequence_lookup"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 输入需要查询的序列
# ------------------------------------------------------------

# 精确序列查询
QUERY_SEQUENCES = [
    "EEIKATNPVA",

]

# Motif 查询：X = exactly one arbitrary amino acid
QUERY_MOTIFS = [
    "AFADADAGADADA",
]

# 查询模式：
# "exact"  : 只查询 QUERY_SEQUENCES
# "motif"  : 只查询 QUERY_MOTIFS
# "both"   : 两者都查询
QUERY_MODE = "both"

# Motif 匹配方式：
# "contains": motif 可以位于 peptide 的任意位置
# "exact"   : 整条 peptide 必须与 motif 完全匹配
MOTIF_MATCH_MODE = "contains"

# ------------------------------------------------------------
# 文库顺序
# ------------------------------------------------------------

LIBRARIES = [
    "Pep", "Ran", "P0",
    "TP1", "BP1",
    "BP2", "TP24", "TP28"
]

# Pairwise comparison，与主分析代码保持一致
COMPARISONS = [
    ("Pep", "P0"),
    ("Ran", "P0"),
    ("P0", "TP1"),
    ("P0", "BP1"),
    ("TP1", "TP24"),
    ("TP1", "TP28"),
    ("BP1", "BP2"),
]

# ------------------------------------------------------------
# CSV 列名：必须与 peptide_counts.csv 中的实际列名一致
# ------------------------------------------------------------

PEPTIDE_COLUMN = "Peptide_AA"
COUNT_COLUMN = "Read_count"
FAMILY_COLUMN = "family_primary"


# ============================================================
# 2. FILE DISCOVERY
# ============================================================

def find_library_file(library):

    candidates = [
        RESULTS_DIR / library /
        f"{library}_peptide_counts.csv.gz",

        RESULTS_DIR / library /
        f"{library}_peptide_counts.csv",

        RESULTS_DIR /
        f"{library}_peptide_counts.csv.gz",

        RESULTS_DIR /
        f"{library}_peptide_counts.csv",
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Cannot find peptide table for {library}.\n"
        + "\n".join(str(x) for x in candidates)
    )


def find_pairwise_file(pre, post):

    folder = EVOLUTION_DIR / "pairwise_enrichment"

    candidates = [
        folder / f"{pre}_to_{post}_log_enrichment.csv.gz",
        folder / f"{pre}_to_{post}_log_enrichment.csv",
    ]

    for path in candidates:
        if path.exists():
            return path

    return None


# ============================================================
# 3. LOAD LIBRARY TABLE
# ============================================================

def load_library(library):

    path = find_library_file(library)

    print(f"\n[LOAD] {library}")
    print(f"File: {path}")

    df = pd.read_csv(
        path,
        low_memory=False
    )

    required = [
        PEPTIDE_COLUMN,
        COUNT_COLUMN
    ]

    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"{path.name} is missing column: {col}\n"
                f"Available columns: {list(df.columns)}"
            )

    df[PEPTIDE_COLUMN] = (
        df[PEPTIDE_COLUMN]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df[COUNT_COLUMN] = pd.to_numeric(
        df[COUNT_COLUMN],
        errors="coerce"
    ).fillna(0)

    df = df[df[COUNT_COLUMN] > 0].copy()

    # 防止同一个 peptide 出现重复行
    agg = {
        COUNT_COLUMN: "sum"
    }

    if FAMILY_COLUMN in df.columns:
        agg[FAMILY_COLUMN] = "first"

    df = (
        df.groupby(
            PEPTIDE_COLUMN,
            as_index=False,
            sort=False
        )
        .agg(agg)
    )

    df[COUNT_COLUMN] = df[COUNT_COLUMN].astype(np.int64)

    total_reads = int(df[COUNT_COLUMN].sum())

    print(f"[INFO] Total reads: {total_reads:,}")
    print(f"[INFO] Unique peptides: {len(df):,}")

    return df, total_reads


# ============================================================
# 4. EXACT SEQUENCE QUERY
# ============================================================

def query_exact_sequence(sequence, library_data):

    sequence = sequence.strip().upper()

    print("\n" + "=" * 75)
    print(f"EXACT SEQUENCE QUERY: {sequence}")
    print("=" * 75)

    rows = []

    for library in LIBRARIES:

        if library not in library_data:
            continue

        df, total_reads = library_data[library]

        hit = df[df[PEPTIDE_COLUMN] == sequence]

        if hit.empty:

            count = 0
            frequency = 0.0
            family = "Not detected"

        else:

            count = int(hit[COUNT_COLUMN].sum())

            frequency = (
                count / total_reads
                if total_reads > 0 else 0
            )

            if FAMILY_COLUMN in hit.columns:
                family = str(
                    hit.iloc[0][FAMILY_COLUMN]
                )
            else:
                family = "Family column unavailable"

        row = {
            "Query": sequence,
            "Library": library,
            "Read_Count": count,
            "Total_Filtered_Reads": total_reads,
            "Frequency": frequency,
            "Percent_Reads": frequency * 100,
            "Log10_Percent_Reads": (
                np.log10(frequency * 100)
                if frequency > 0 else np.nan
            ),
            "Family": family,
        }

        rows.append(row)

        print(
            f"{library:6s} | "
            f"Reads = {count:>10,} | "
            f"Frequency = {frequency:.6e} | "
            f"Percent = {frequency*100:.6f}% | "
            f"Family = {family}"
        )

    return pd.DataFrame(rows)


# ============================================================
# 5. PAIRWISE ENRICHMENT QUERY
# ============================================================

def query_pairwise_enrichment(sequence):

    sequence = sequence.strip().upper()

    print("\n" + "-" * 75)
    print(f"PAIRWISE ENRICHMENT: {sequence}")
    print("-" * 75)

    rows = []

    for pre, post in COMPARISONS:

        path = find_pairwise_file(pre, post)

        if path is None:
            print(
                f"[SKIP] Missing enrichment table: "
                f"{pre} -> {post}"
            )
            continue

        # 只读必要列，避免加载数百万行的完整表
        header = pd.read_csv(path, nrows=0).columns.tolist()

        required = [
            PEPTIDE_COLUMN,
            "Log_Enrichment",
            "Enrichment_Fold",
            "Pre_Read_Count",
            "Post_Read_Count",
        ]

        missing = [
            x for x in required
            if x not in header
        ]

        if missing:
            print(
                f"[WARNING] {path.name} missing columns: {missing}"
            )
            continue

        usecols = required.copy()

        optional = [
            "Pre_Percent_Reads",
            "Post_Percent_Reads",
            "Variance_Log_Enrichment",
            "SE_Log_Enrichment",
            "LogEnrichment_CI95_Lower",
            "LogEnrichment_CI95_Upper",
            "Family",
        ]

        usecols += [
            x for x in optional
            if x in header
        ]

        # 通过 chunksize 避免一次性载入整个 enrichment 文件
        found = False

        for chunk in pd.read_csv(
            path,
            usecols=usecols,
            chunksize=500_000,
            low_memory=False
        ):

            chunk[PEPTIDE_COLUMN] = (
                chunk[PEPTIDE_COLUMN]
                .astype(str)
                .str.strip()
                .str.upper()
            )

            hit = chunk[
                chunk[PEPTIDE_COLUMN] == sequence
            ]

            if not hit.empty:

                r = hit.iloc[0].to_dict()

                r["Pre_Library"] = pre
                r["Post_Library"] = post

                rows.append(r)

                print(
                    f"{pre:6s} -> {post:6s} | "
                    f"Pre reads = {int(r['Pre_Read_Count']):,} | "
                    f"Post reads = {int(r['Post_Read_Count']):,} | "
                    f"Fold = {r['Enrichment_Fold']:.4g} | "
                    f"Log enrichment = {r['Log_Enrichment']:.4f}"
                )

                if "Family" in r:
                    print(f"             Family = {r['Family']}")

                found = True
                break

        if not found:
            print(
                f"{pre:6s} -> {post:6s} | "
                f"Sequence not found in enrichment table"
            )

    return pd.DataFrame(rows)


# ============================================================
# 6. MOTIF QUERY
# ============================================================

def motif_to_regex(motif):

    motif = motif.strip().upper()

    if not re.fullmatch(
        r"[ACDEFGHIKLMNPQRSTVWYX]+",
        motif
    ):
        raise ValueError(
            f"Invalid motif: {motif}"
        )

    regex = "".join(
        "." if aa == "X" else re.escape(aa)
        for aa in motif
    )

    if MOTIF_MATCH_MODE == "exact":
        regex = "^" + regex + "$"

    elif MOTIF_MATCH_MODE == "contains":
        pass

    else:
        raise ValueError(
            "MOTIF_MATCH_MODE must be exact or contains"
        )

    return re.compile(regex)


def query_motif(motif, library_data):

    regex = motif_to_regex(motif)

    print("\n" + "=" * 75)
    print(f"MOTIF QUERY: {motif}")
    print(f"Matching mode: {MOTIF_MATCH_MODE}")
    print("=" * 75)

    rows = []

    for library in LIBRARIES:

        if library not in library_data:
            continue

        df, total_reads = library_data[library]

        mask = df[PEPTIDE_COLUMN].str.contains(
            regex,
            na=False
        )

        hit = df.loc[mask].copy()

        hit_reads = int(hit[COUNT_COLUMN].sum())
        hit_variants = len(hit)

        frequency = (
            hit_reads / total_reads
            if total_reads > 0 else 0
        )

        print(
            f"{library:6s} | "
            f"Matching reads = {hit_reads:>10,} | "
            f"Matching variants = {hit_variants:>10,} | "
            f"Percent = {frequency*100:.6f}%"
        )

        # 输出每个匹配的具体 peptide
        if not hit.empty:

            hit["Library"] = library
            hit["Pattern"] = motif

            rows.append(hit)

    if rows:
        return pd.concat(rows, ignore_index=True)

    return pd.DataFrame()


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("[START] AAV peptide sequence lookup")
    print("=" * 75)

    library_data = {}

    # 只加载一次各文库数据，后续查询重复使用
    for library in LIBRARIES:

        try:
            df, total = load_library(library)
            library_data[library] = (df, total)

        except FileNotFoundError as e:
            print(f"[SKIP] {library}: {e}")

    all_exact_results = []
    all_enrichment_results = []
    all_motif_results = []

    # --------------------------------------------------------
    # Exact sequence queries
    # --------------------------------------------------------

    if QUERY_MODE in ("exact", "both"):

        for sequence in QUERY_SEQUENCES:

            result = query_exact_sequence(
                sequence,
                library_data
            )

            if not result.empty:
                all_exact_results.append(result)

            enrichment = query_pairwise_enrichment(
                sequence
            )

            if not enrichment.empty:
                all_enrichment_results.append(enrichment)

    # --------------------------------------------------------
    # Motif queries
    # --------------------------------------------------------

    if QUERY_MODE in ("motif", "both"):

        for motif in QUERY_MOTIFS:

            result = query_motif(
                motif,
                library_data
            )

            if not result.empty:
                all_motif_results.append(result)

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    if all_exact_results:

        out = pd.concat(
            all_exact_results,
            ignore_index=True
        )

        path = OUTPUT_DIR / "exact_sequence_library_summary.csv"

        out.to_csv(path, index=False)

        print(f"\n[SAVE] {path}")

    if all_enrichment_results:

        out = pd.concat(
            all_enrichment_results,
            ignore_index=True
        )

        path = OUTPUT_DIR / "exact_sequence_pairwise_enrichment.csv"

        out.to_csv(path, index=False)

        print(f"\n[SAVE] {path}")

    if all_motif_results:

        out = pd.concat(
            all_motif_results,
            ignore_index=True
        )

        path = OUTPUT_DIR / "motif_matching_peptides.csv"

        out.to_csv(path, index=False)

        print(f"\n[SAVE] {path}")

    print("\n" + "=" * 75)
    print("[DONE] Sequence lookup completed.")
    print(f"[OUTPUT] {OUTPUT_DIR}")
    print("=" * 75)


if __name__ == "__main__":
    main()
