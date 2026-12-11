# -*- coding: utf-8 -*-
"""
AAV library quality: interactive bubble scatter plot.

X = Inverse_Simpson_Diversity
Y = Effective_Number_of_Variants
Bubble size = Variants_ge_5_reads

Bubble sizing uses a perceptual log mapping with a visible minimum diameter.
This intentionally prioritizes visual readability over strict area proportionality.
The same mapping is used for data bubbles and a custom size-key panel. The size key uses actual scatter markers on secondary axes, not native legend symbols.
"""

from pathlib import Path
import sys
import time
import webbrowser
import importlib.metadata

import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go


# ============================================================
# 1. USER CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILE = SCRIPT_DIR / "AAV_library_metrics.xlsx"
DATA_SHEET = "Library_Metrics"

OUTPUT_DIR = SCRIPT_DIR / "AAV_library_quality_plot"
OUTPUT_NAME = "AAV_library_quality"

SAMPLES_TO_PLOT = ["IVRAN", "IV", "VIIIRAN", "Ran", "P0", "VIIILC", "TP1"]
STRICT_SAMPLE_CHECK = True

X_COLUMN = "Inverse_Simpson_Diversity"
Y_COLUMN = "Effective_Number_of_Variants"
SIZE_COLUMN = "Variants_ge_5_reads"

X_DIVISOR = 1e6
Y_DIVISOR = 1e6
X_AXIS_TITLE = "Inverse Simpson Diversity (×10⁶)"
Y_AXIS_TITLE = "Effective Number of Variants (×10⁶)"
PLOT_TITLE = "AAV Library Diversity and Abundance Distribution"

# Display units after division by 1e6.
X_RANGE = [0, 2.8]
Y_RANGE = [0, 14]
FILTER_POINTS_TO_AXIS_RANGE = True

# Bubble sizing:
# LOG maps several orders of magnitude into a readable visual range.
# Diameter is clamped/mapped to [BUBBLE_MIN_SIZE, BUBBLE_MAX_SIZE].
# This is NOT strict area-proportional scaling.
BUBBLE_SCALE = "log"             # "log" or "sqrt"
BUBBLE_MIN_SIZE = 22              # Keep small bubbles visible
BUBBLE_MAX_SIZE = 128              # Avoid oversized bubbles
BUBBLE_SIZE_DOMAIN = "data_and_legend"  # "data_and_legend" or "data"
SHOW_BUBBLE_SIZE_LEGEND = True
BUBBLE_LEGEND_VALUES = [1000, 10000, 100000]
BUBBLE_LEGEND_TITLE = "Variants ≥5 reads"

SHOW_SAMPLE_LABELS = False
POINT_LABEL_MODE = "sample"  # "sample", "sample_value", or "none"
POINT_LABEL_METRIC = "Variants_ge_5_reads"
SAMPLE_LABELS = {}
LABEL_OFFSETS = {
    "IVRAN": (12, 12), "IV": (12, -15),
    "VIIIRAN": (12, 12), "VIII": (12, -12),
    "Pep": (-12, 12), "Ran": (12, 12), "P0": (-12, -12),
    "IVL": (12, 12), "IVLC": (12, -12),
    "VIIIL": (-12, 12), "VIIILC": (-12, -12),
    "TP1": (12, 12), "BP1": (12, -12), "BP2": (-12, 12),
    "TP24": (12, -12), "TP28": (-12, -12),
}
LABEL_FONT_SIZE = 28
LABEL_FONT_COLOR = "#303030"
SHOW_METRIC_VALUE_LABELS = False
METRIC_LABEL_COLUMN = "Variants_ge_5_reads"

HOVER_COLUMNS = [
    "Number_of_Filtered_Reads",
    "Number_of_Variants",
    "Effective_Number_of_Variants",
    "Shannon_Entropy_nats",
    "Inverse_Simpson_Diversity",
    "Simpson_1_minus_D",
    "Pielou_Evenness",
    "Singleton_Variants",
    "Singleton_Variant_Fraction",
    "Variants_ge_2_reads",
    "Variants_ge_5_reads",
    "Variants_ge_10_reads",
    "Top1_Read_Fraction",
    "Top10_Read_Fraction",
    "Top50_Read_Fraction",
    "Effective_Number_of_Variants/filtered reads",
]

SHOW_LEGEND = True
LEGEND_TITLE = "Library / Packaging Strategy"
LEGEND_POSITION = "right"  # "right", "top", "bottom"
LEGEND_FONT_SIZE = 34

# Larger canvas and typography: easier to downscale into a manuscript figure.
FIGURE_WIDTH = 1400
FIGURE_HEIGHT = 900  # Wider canvas reserves room for the custom bubble key
BACKGROUND_COLOR = "white"
FONT_FAMILY = "Arial"
TITLE_FONT_SIZE = 54
AXIS_FONT_SIZE = 50
TICK_FONT_SIZE = 42
SHOW_GRID = True
AXIS_LINE_WIDTH = 4.4
AXIS_LINE_COLOR = "#333333"
MARKER_LINE_COLOR = "#FFFFFF"
MARKER_LINE_WIDTH = 4.0

HTML_RESPONSIVE = False

SAVE_HTML = True
SAVE_CSV = True
SAVE_SVG = True
SAVE_PDF = True
SAVE_PNG = True

EXPORT_WIDTH = FIGURE_WIDTH
EXPORT_HEIGHT = FIGURE_HEIGHT
PNG_SCALE = 3
OPEN_HTML_AFTER_EXPORT = True


# ============================================================
# 2. FUNCTIONS
# ============================================================

def load_metrics_file(file_path: Path, sheet_name: str) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Cannot find metrics file:\n{file_path}\n"
            "Check DATA_FILE at the top of this script."
        )

    suffix = file_path.suffix.lower()
    print(f"[INFO] Loading metrics file: {file_path}", flush=True)

    if suffix in (".xlsx", ".xls"):
        data = pd.read_excel(file_path, sheet_name=sheet_name)
    elif suffix == ".csv":
        data = pd.read_csv(file_path)
    elif suffix in (".tsv", ".txt"):
        data = pd.read_csv(file_path, sep="\t")
    else:
        raise ValueError(f"Unsupported input format: {suffix}")

    data.columns = [str(c).strip() for c in data.columns]
    if "Sample" not in data.columns:
        raise ValueError(
            "The metrics file must contain a column named 'Sample'. "
            f"Columns found: {data.columns.tolist()}"
        )

    data = data.dropna(how="all").copy()
    data["Sample"] = data["Sample"].astype("string").str.strip()
    data = data[data["Sample"].notna() & (data["Sample"] != "")].copy()

    duplicated = data.loc[data["Sample"].duplicated(keep=False), "Sample"].tolist()
    if duplicated:
        raise ValueError("Duplicate Sample names: " + ", ".join(sorted(set(duplicated))))

    print(f"[INFO] Loaded {len(data)} sample rows.", flush=True)
    print(f"[INFO] Available samples: {data['Sample'].tolist()}", flush=True)
    return data


def validate_range(value, label):
    if value is not None:
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or value[0] >= value[1]):
            raise ValueError(f"{label}_RANGE must be None or [min, max], with min < max.")


def transform_bubble_values(values):
    """Transform raw bubble values before visual size mapping."""
    values = np.asarray(values, dtype=float)
    values = np.clip(values, 0, None)

    if BUBBLE_SCALE == "log":
        return np.log10(values + 1.0)
    if BUBBLE_SCALE == "sqrt":
        return np.sqrt(values)
    raise ValueError("BUBBLE_SCALE must be 'log' or 'sqrt'.")


def bubble_size_domain(data_values, legend_values=None):
    """Return the shared raw-value domain used by data and legend markers."""
    data_values = np.asarray(data_values, dtype=float)
    data_values = data_values[np.isfinite(data_values)]
    data_values = np.clip(data_values, 0, None)

    if data_values.size == 0:
        raise ValueError("No finite values available for bubble sizing.")

    domain_values = list(data_values)

    if BUBBLE_SIZE_DOMAIN == "data_and_legend" and legend_values is not None:
        lv = np.asarray(legend_values, dtype=float)
        lv = lv[np.isfinite(lv)]
        domain_values.extend(np.clip(lv, 0, None).tolist())
    elif BUBBLE_SIZE_DOMAIN != "data":
        if BUBBLE_SIZE_DOMAIN != "data_and_legend":
            raise ValueError("BUBBLE_SIZE_DOMAIN must be 'data' or 'data_and_legend'.")

    transformed = transform_bubble_values(domain_values)
    lo = float(np.min(transformed))
    hi = float(np.max(transformed))
    return lo, hi


def bubble_sizes(values, domain):
    """
    Convert raw values to marker diameters in Plotly pixels.

    A monotonic transformed scale maps the smallest domain value to
    BUBBLE_MIN_SIZE and the largest to BUBBLE_MAX_SIZE. The minimum
    diameter prevents low-abundance samples becoming invisible.
    """
    values = np.asarray(values, dtype=float)
    values = np.clip(np.nan_to_num(values, nan=0.0), 0, None)

    lo, hi = domain
    transformed = transform_bubble_values(values)

    if np.isclose(hi, lo):
        return np.full(values.shape, (BUBBLE_MIN_SIZE + BUBBLE_MAX_SIZE) / 2.0)

    fraction = (transformed - lo) / (hi - lo)
    fraction = np.clip(fraction, 0.0, 1.0)

    return BUBBLE_MIN_SIZE + fraction * (BUBBLE_MAX_SIZE - BUBBLE_MIN_SIZE)


def fmt(value):
    if pd.isna(value):
        return "NA"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    if isinstance(value, (float, np.floating)):
        return f"{value:,.3g}" if abs(value) >= 1000 else f"{value:.5g}"
    return str(value)


def make_hover_text(row, hover_columns):
    lines = [
        f"<b>{row['Sample']}</b>",
        f"{X_COLUMN}: {fmt(row[X_COLUMN])}",
        f"{Y_COLUMN}: {fmt(row[Y_COLUMN])}",
        f"{SIZE_COLUMN}: {fmt(row[SIZE_COLUMN])}",
    ]
    for col in hover_columns:
        if col not in (X_COLUMN, Y_COLUMN, SIZE_COLUMN):
            lines.append(f"{col}: {fmt(row[col])}")
    return "<br>".join(lines)


def report_file(path: Path, label: str):
    if path.exists() and path.stat().st_size > 0:
        print(
            f"[SAVED] {label}: {path.resolve()} "
            f"({path.stat().st_size:,} bytes)",
            flush=True
        )
        return True
    print(f"[ERROR] {label} file missing or empty: {path}", flush=True)
    return False


# ============================================================
# 3. LOAD AND PREPARE DATA
# ============================================================

print("\n========== AAV LIBRARY PLOT: DEBUG ==========", flush=True)
print(f"[VERSION] Python: {sys.version.split()[0]}", flush=True)
print(f"[VERSION] Plotly: {plotly.__version__}", flush=True)
try:
    print(f"[VERSION] Kaleido: {importlib.metadata.version('kaleido')}", flush=True)
except importlib.metadata.PackageNotFoundError:
    print("[WARNING] Kaleido package metadata not found.", flush=True)

df = load_metrics_file(DATA_FILE, DATA_SHEET)

required_columns = [X_COLUMN, Y_COLUMN, SIZE_COLUMN]
missing_columns = [c for c in required_columns if c not in df.columns]
if missing_columns:
    raise ValueError(
        "Required plotting columns are missing: "
        + ", ".join(missing_columns)
        + f"\nColumns found: {df.columns.tolist()}"
    )

if SAMPLES_TO_PLOT is not None:
    sample_order = list(dict.fromkeys(str(s).strip() for s in SAMPLES_TO_PLOT))
    available = set(df["Sample"].astype(str))
    missing_samples = [s for s in sample_order if s not in available]
    print("[INFO] Requested sample order:", sample_order, flush=True)

    if missing_samples:
        msg = "Requested samples absent from metrics file: " + ", ".join(missing_samples)
        if STRICT_SAMPLE_CHECK:
            raise ValueError(msg)
        print("[WARNING] " + msg, flush=True)

    df = df[df["Sample"].isin(sample_order)].copy()
    order_map = {sample: i for i, sample in enumerate(sample_order)}
    df["_order"] = df["Sample"].map(order_map)
    df = df.sort_values("_order").reset_index(drop=True)
else:
    print("[INFO] Plotting all samples in file order.", flush=True)
    df = df.reset_index(drop=True)

if df.empty:
    raise ValueError("No samples remain for plotting.")

numeric_columns = list(dict.fromkeys(
    required_columns + [c for c in HOVER_COLUMNS if c in df.columns]
))
for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

bad_rows = df[df[required_columns].isna().any(axis=1)]
if not bad_rows.empty:
    raise ValueError(
        "Missing/non-numeric plotting values for: "
        + ", ".join(bad_rows["Sample"].astype(str))
    )

if (df[SIZE_COLUMN] < 0).any():
    raise ValueError("Bubble-size values cannot be negative.")

validate_range(X_RANGE, "X")
validate_range(Y_RANGE, "Y")

df["_X_plot"] = df[X_COLUMN] / X_DIVISOR
df["_Y_plot"] = df[Y_COLUMN] / Y_DIVISOR

if FILTER_POINTS_TO_AXIS_RANGE:
    before = len(df)
    if X_RANGE is not None:
        df = df[df["_X_plot"].between(*X_RANGE)]
    if Y_RANGE is not None:
        df = df[df["_Y_plot"].between(*Y_RANGE)]
    print(f"[INFO] Axis-range filtering: {before} -> {len(df)}", flush=True)
    if df.empty:
        raise ValueError("No samples remain inside the specified axis ranges.")

raw_sizes = df[SIZE_COLUMN].to_numpy(dtype=float)
legend_values = (
    np.asarray(BUBBLE_LEGEND_VALUES, dtype=float)
    if SHOW_BUBBLE_SIZE_LEGEND else np.array([], dtype=float)
)
size_domain = bubble_size_domain(raw_sizes, legend_values)
df["_Bubble_Size"] = bubble_sizes(raw_sizes, size_domain)

hover_columns_present = [c for c in HOVER_COLUMNS if c in df.columns]

print("[INFO] Samples actually plotted:", df["Sample"].astype(str).tolist(), flush=True)
print("[INFO] X range (display units):", X_RANGE, "| Y range (display units):", Y_RANGE, flush=True)
print("[INFO] Bubble scaling:", BUBBLE_SCALE, flush=True)
print("[INFO] Bubble diameter range (px):",
      (float(df["_Bubble_Size"].min()), float(df["_Bubble_Size"].max())), flush=True)
print("[INFO] Bubble-size mapping is perceptual/logarithmic, not strict area proportional.", flush=True)
if SHOW_BUBBLE_SIZE_LEGEND:
    _legend_debug_sizes = bubble_sizes(legend_values, size_domain)
    print("[INFO] Bubble legend diameters (px):", flush=True)
    for _v, _s in zip(legend_values, _legend_debug_sizes):
        print(f"       {_v:,.0f} -> {_s:.2f} px", flush=True)
print("[INFO] Bubble raw-value domain:",
      (float(min(raw_sizes.min(), np.min(legend_values)) if legend_values.size else raw_sizes.min()),
       float(max(raw_sizes.max(), np.max(legend_values)) if legend_values.size else raw_sizes.max())),
      flush=True)
print("[INFO] Hover columns:", hover_columns_present, flush=True)


# ============================================================
# 4. COLORS
# ============================================================

COLORS = {
    "IVRAN": "#0072B2",
    "IV": "#56B4E9",
    "IVL": "#332288",
    "IVLC": "#88CCEE",
    "VIIIRAN": "#D55E00",
    "VIII": "#E69F00",
    "VIIIL": "#CC6677",
    "VIIILC": "#AA4499",
    "Pep": "#999999",
    "Ran": "#009E73",
    "P0": "#4D4D4D",
    "TP1": "#117733",
    "BP1": "#44AA99",
    "BP2": "#882255",
    "TP24": "#DDCC77",
    "TP28": "#661100",
}
FALLBACK_COLORS = [
    "#4477AA", "#EE6677", "#228833", "#CCBB44",
    "#66CCEE", "#AA3377", "#BBBBBB", "#000000",
]


# ============================================================
# 5. BUILD FIGURE
# ============================================================

print("[PLOT] Building Plotly figure...", flush=True)
fig = go.Figure()

# Actual data traces: hide from legend so their large bubbles do not
# create oversized sample legend symbols.
for idx, (_, row) in enumerate(df.iterrows()):
    sample = str(row["Sample"])
    color = COLORS.get(sample, FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])

    fig.add_trace(go.Scatter(
        x=[row["_X_plot"]],
        y=[row["_Y_plot"]],
        mode="markers",
        name=sample,
        legendgroup=f"sample_{sample}",
        marker=dict(
            size=float(row["_Bubble_Size"]),
            color=color,
            symbol="circle",
            opacity=0.90,
            sizemode="diameter",
            line=dict(color=MARKER_LINE_COLOR, width=MARKER_LINE_WIDTH),
        ),
        text=[make_hover_text(row, hover_columns_present)],
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ))

# Fixed-size proxy traces for the sample legend.
if SHOW_LEGEND:
    for idx, sample in enumerate(df["Sample"].astype(str)):
        color = COLORS.get(sample, FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers",
            name=sample,
            legendgroup=f"sample_{sample}",
            legendrank=10 + idx,
            marker=dict(
                size=17, color=color, symbol="circle",
                opacity=0.95,
                line=dict(color=MARKER_LINE_COLOR, width=1.2),
            ),
            hoverinfo="skip",
            showlegend=True,
        ))

# Bubble-size legend is drawn as real markers on dedicated secondary axes.
# This bypasses native Plotly legend-symbol sizing, which can make different
# marker sizes appear identical or visually compressed in some Plotly versions.
if SHOW_BUBBLE_SIZE_LEGEND and len(raw_sizes):
    legend_sizes = bubble_sizes(legend_values, size_domain)

    # Evenly spaced vertical positions; marker diameters remain the actual
    # pixel sizes calculated by bubble_sizes().
    legend_y = np.linspace(0.16, 0.86, len(legend_values))
    legend_labels = [f"{value:,.0f}" for value in legend_values]

    fig.add_trace(go.Scatter(
        x=np.full(len(legend_values), 0.24, dtype=float),
        y=legend_y,
        xaxis="x2",
        yaxis="y2",
        mode="markers+text",
        name="Bubble-size reference",
        marker=dict(
            size=legend_sizes.tolist(),
            color="#888888",
            symbol="circle",
            opacity=0.76,
            sizemode="diameter",
            line=dict(color="#555555", width=1.4),
        ),
        text=legend_labels,
        textposition="middle right",
        textfont=dict(family=FONT_FAMILY, size=16, color="#333333"),
        cliponaxis=False,
        hovertemplate=(
            BUBBLE_LEGEND_TITLE + ": %{text}<extra></extra>"
        ),
        showlegend=False,
    ))

    # Heading for the custom bubble-size key.
    fig.add_annotation(
        x=0.86,
        y=0.425,
        xref="paper",
        yref="paper",
        text=f"<b>{BUBBLE_LEGEND_TITLE}</b>",
        showarrow=False,
        xanchor="center",
        yanchor="bottom",
        font=dict(family=FONT_FAMILY, size=16, color="#222222"),
        align="center",
    )

    print("[DEBUG] Bubble legend mapping:", flush=True)
    for value, size in zip(legend_values, legend_sizes):
        print(f"        {value:,.0f} -> {size:.2f} px diameter", flush=True)

if SHOW_SAMPLE_LABELS and POINT_LABEL_MODE != "none":
    if POINT_LABEL_MODE not in ("sample", "sample_value"):
        raise ValueError("POINT_LABEL_MODE must be 'sample', 'sample_value', or 'none'.")
    if POINT_LABEL_MODE == "sample_value" and POINT_LABEL_METRIC not in df.columns:
        raise ValueError(f"POINT_LABEL_METRIC not found: {POINT_LABEL_METRIC}")

    for _, row in df.iterrows():
        sample = str(row["Sample"])
        label = SAMPLE_LABELS.get(sample, sample)
        if POINT_LABEL_MODE == "sample_value":
            label += f"<br>{fmt(row[POINT_LABEL_METRIC])}"
        dx, dy = LABEL_OFFSETS.get(sample, (10, 10))
        fig.add_annotation(
            x=row["_X_plot"], y=row["_Y_plot"], text=label,
            showarrow=False, xshift=dx, yshift=dy,
            font=dict(family=FONT_FAMILY, size=LABEL_FONT_SIZE, color=LABEL_FONT_COLOR),
            bgcolor="rgba(255,255,255,0.78)", borderpad=2,
        )

if SHOW_METRIC_VALUE_LABELS:
    if METRIC_LABEL_COLUMN not in df.columns:
        raise ValueError(f"METRIC_LABEL_COLUMN not found: {METRIC_LABEL_COLUMN}")
    for _, row in df.iterrows():
        fig.add_annotation(
            x=row["_X_plot"], y=row["_Y_plot"], text=fmt(row[METRIC_LABEL_COLUMN]),
            showarrow=True, arrowhead=0, arrowwidth=1.0, arrowcolor="#777777",
            ax=0, ay=-42, font=dict(size=14, color="#555555"),
        )

if LEGEND_POSITION == "right":
    legend_pos = dict(x=1.02, y=1, xanchor="left", yanchor="top", orientation="v")
elif LEGEND_POSITION == "top":
    legend_pos = dict(x=0.5, y=1.16, xanchor="center", yanchor="bottom", orientation="h")
elif LEGEND_POSITION == "bottom":
    legend_pos = dict(x=0.5, y=-0.24, xanchor="center", yanchor="top", orientation="h")
else:
    raise ValueError("LEGEND_POSITION must be 'right', 'top', or 'bottom'.")

fig.update_layout(
    title=dict(
        text=PLOT_TITLE, x=0.5, xanchor="center",
        font=dict(family=FONT_FAMILY, size=TITLE_FONT_SIZE, color="#222222"),
    ),
    width=FIGURE_WIDTH,
    height=FIGURE_HEIGHT,
    autosize=False,
    paper_bgcolor=BACKGROUND_COLOR,
    plot_bgcolor=BACKGROUND_COLOR,
    font=dict(family=FONT_FAMILY, size=AXIS_FONT_SIZE, color="#222222"),
    showlegend=SHOW_LEGEND or SHOW_BUBBLE_SIZE_LEGEND,
    legend=dict(
        title=dict(text=LEGEND_TITLE, font=dict(size=17)),
        font=dict(size=LEGEND_FONT_SIZE),
        bgcolor="rgba(255,255,255,0.92)",
        borderwidth=0,
        tracegroupgap=14,
        itemsizing="trace",
        **legend_pos,
    ),
    margin=dict(
        l=125,
        r=270 if LEGEND_POSITION == "right" else 75,
        t=145 if LEGEND_POSITION == "top" else 115,
        b=145 if LEGEND_POSITION == "bottom" else 105,
    ),
    hoverlabel=dict(bgcolor="white", font_size=15, font_family=FONT_FAMILY),
)

axis_common = dict(
    showline=True,
    linewidth=AXIS_LINE_WIDTH,
    linecolor=AXIS_LINE_COLOR,
    mirror=False,
    ticks="outside",
    tickfont=dict(size=TICK_FONT_SIZE),
    showgrid=SHOW_GRID,
    gridcolor="#E5E5E5",
    zeroline=False,
)
fig.update_xaxes(
    title=dict(text=X_AXIS_TITLE, font=dict(size=AXIS_FONT_SIZE)),
    range=X_RANGE,
    domain=[0.0, 0.72] if SHOW_BUBBLE_SIZE_LEGEND else [0.0, 1.0],
    **axis_common,
)
fig.update_yaxes(
    title=dict(text=Y_AXIS_TITLE, font=dict(size=AXIS_FONT_SIZE)),
    range=Y_RANGE,
    domain=[0.0, 1.0],
    **axis_common,
)

# Secondary invisible axes reserve a dedicated panel for true-size bubble
# markers. Marker diameters are in screen pixels, not data coordinates.
if SHOW_BUBBLE_SIZE_LEGEND:
    fig.update_layout(
        xaxis2=dict(
            domain=[0.76, 0.99],
            range=[0.0, 1.0],
            visible=False,
            fixedrange=True,
            showgrid=False,
            zeroline=False,
        ),
        yaxis2=dict(
            domain=[0.035, 0.405],
            range=[0.0, 1.0],
            visible=False,
            fixedrange=True,
            showgrid=False,
            zeroline=False,
        ),
    )

print(f"[PLOT] Figure built: {len(fig.data)} traces.", flush=True)
print(
    f"[PLOT] Canvas: {FIGURE_WIDTH} x {FIGURE_HEIGHT}; "
    f"aspect ratio={FIGURE_WIDTH / FIGURE_HEIGHT:.5f}",
    flush=True
)


# ============================================================
# 6. EXPORT
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
html_path = OUTPUT_DIR / f"{OUTPUT_NAME}.html"
csv_path = OUTPUT_DIR / f"{OUTPUT_NAME}_data.csv"
svg_path = OUTPUT_DIR / f"{OUTPUT_NAME}.svg"
pdf_path = OUTPUT_DIR / f"{OUTPUT_NAME}.pdf"
png_path = OUTPUT_DIR / f"{OUTPUT_NAME}.png"

print("\n========== EXPORT DEBUG ==========", flush=True)
print("[EXPORT] Output directory:", OUTPUT_DIR.resolve(), flush=True)

if SAVE_HTML:
    try:
        print("[EXPORT] Writing interactive HTML...", flush=True)
        fig.write_html(
            str(html_path),
            include_plotlyjs=True,
            full_html=True,
            config={
                "responsive": HTML_RESPONSIVE,
                "editable": True,
                "edits": {
                    "annotationPosition": True,
                    "annotationText": True,
                    "legendPosition": True,
                    "titleText": True,
                    "axisTitleText": True,
                },
                "displaylogo": False,
                "modeBarButtonsToAdd": [
                    "drawline", "drawopenpath", "drawrect",
                    "drawcircle", "eraseshape"
                ],
            },
        )
        report_file(html_path, "HTML")
    except Exception as exc:
        print(f"[ERROR] HTML export failed: {type(exc).__name__}: {exc}", flush=True)

if SAVE_CSV:
    try:
        print("[EXPORT] Writing plotted-data CSV...", flush=True)
        export_df = df.drop(columns=["_order"], errors="ignore").copy()
        export_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        report_file(csv_path, "CSV")
    except Exception as exc:
        print(f"[ERROR] CSV export failed: {type(exc).__name__}: {exc}", flush=True)

static_jobs = []
if SAVE_SVG:
    static_jobs.append(("SVG", svg_path, "svg"))
if SAVE_PDF:
    static_jobs.append(("PDF", pdf_path, "pdf"))
if SAVE_PNG:
    static_jobs.append(("PNG", png_path, "png"))

if static_jobs:
    print(
        f"[EXPORT] Static canvas: {EXPORT_WIDTH} x {EXPORT_HEIGHT}; "
        f"ratio={EXPORT_WIDTH / EXPORT_HEIGHT:.5f}",
        flush=True
    )
    try:
        print("[EXPORT] Kaleido:", importlib.metadata.version("kaleido"), flush=True)
    except Exception:
        print("[WARNING] Kaleido version could not be read.", flush=True)

    for label, out_path, fmt_name in static_jobs:
        try:
            print(f"\n[EXPORT] Starting {label} export...", flush=True)
            t0 = time.time()

            fig.write_image(
                str(out_path),
                format=fmt_name,
                width=EXPORT_WIDTH,
                height=EXPORT_HEIGHT,
                scale=PNG_SCALE if fmt_name == "png" else 1,
            )

            elapsed = time.time() - t0
            if report_file(out_path, label):
                print(f"[EXPORT] {label} completed in {elapsed:.2f} s.", flush=True)

            if fmt_name == "png":
                print(
                    f"[EXPORT] PNG pixel dimensions: "
                    f"{EXPORT_WIDTH * PNG_SCALE} x {EXPORT_HEIGHT * PNG_SCALE}",
                    flush=True
                )
        except Exception as exc:
            print(
                f"[ERROR] {label} export failed: {type(exc).__name__}: {exc}",
                flush=True
            )
            print("[ERROR] Target:", out_path.resolve(), flush=True)

print("\n========== PLOTTED DATA ==========", flush=True)
print(
    df[["Sample", X_COLUMN, Y_COLUMN, SIZE_COLUMN, "_Bubble_Size"]].to_string(index=False),
    flush=True,
)

print("\n========== OUTPUT FILE CHECK ==========", flush=True)
enabled = {
    "HTML": SAVE_HTML, "CSV": SAVE_CSV, "SVG": SAVE_SVG,
    "PDF": SAVE_PDF, "PNG": SAVE_PNG
}
for label, path in [
    ("HTML", html_path), ("CSV", csv_path), ("SVG", svg_path),
    ("PDF", pdf_path), ("PNG", png_path)
]:
    if path.exists() and path.stat().st_size > 0:
        print(
            f"[CHECK] {label}: EXISTS | {path.stat().st_size:,} bytes | {path.resolve()}",
            flush=True
        )
    else:
        status = "MISSING (export enabled)" if enabled[label] else "NOT REQUESTED"
        print(f"[CHECK] {label}: {status}", flush=True)

print("\n========== PLOT EXPORT COMPLETED ==========", flush=True)

if OPEN_HTML_AFTER_EXPORT and SAVE_HTML and html_path.exists():
    print("[OPEN] Opening HTML in the default browser...", flush=True)
    webbrowser.open(html_path.as_uri())
else:
    print("[OPEN] HTML auto-open skipped.", flush=True)
