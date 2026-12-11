#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AAV peptide-library diversity/enrichment analysis and plotting.

Bubble plot semantics:
  one panel per PRE -> POST comparison; one point per POST peptide;
  x = reproducible random position (not rank); y = POST read percentage;
  bubble AREA = log-scaled POST/PRE enrichment fold.
Calculations are checkpointed: valid existing result CSVs are reused.
"""
from __future__ import annotations
import gc, re, warnings
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Figure export: all formats use the same Matplotlib figure/layout.
SAVE_PNG = True
SAVE_SVG = True
SAVE_PDF = True
FIGURE_DPI = 300
SVG_FONT_TYPE = "none"       # "none" keeps editable text; "path" converts text to vector paths
SVG_TRANSPARENT = False
PDF_TRANSPARENT = False

# ============================== CONFIGURATION ==============================
RESULTS_DIR = Path(r"G:\software\OneDrive\Postdoc_GIBH\primer and gene and sequencing\HTseq\AAVpeplib\AAV_peplib_analysis")
OUTPUT_DIR = RESULTS_DIR / "evolutionary_analysis"
RUN_MODE = "plot_only"                 # "full" or "plot_only"
SKIP_EXISTING_RESULTS = True
FORCE_RECALCULATE = False

LIBRARY_ORDER = ["Pep","P0", "TP1", "TP24"]  # "Pep", "Ran", "P0", "TP1", "BP1", "BP2", "TP24", "TP28"]
COMPARISONS = [#("Pep", "P0"),("P0", "TP1"), ("TP1", "TP24")
    ("Pep", "P0"), ("Ran", "P0"), ("P0", "TP1"), ("P0", "BP1"),
    ("TP1", "TP24"), ("TP1", "TP28"), ("BP1", "BP2")
]
PLOT_LIBRARIES = None                 # None = all; e.g. ["Pep","P0","TP1"]
PLOT_COMPARISONS = None               # None = all; e.g. [("P0","TP1")]
DEFAULT_COLORS = {
    "Pep":"#4C78A8", "Ran":"#72B7B2", "P0":"#8C8C8C", "TP1":"#E45756",
    "BP1":"#F2A541", "BP2":"#B279A2", "TP24":"#D45087", "TP28":"#7A5195"
}
PLOT_COLORS = None                    # None, dict by library, or list matching PLOT_LIBRARIES

PEPTIDE_COLUMN = "Peptide_AA"
COUNT_COLUMN = "Read_count"
FAMILY_COLUMN = "family_primary"
PSEUDOCOUNT = 1.0

# Plot switches
MAKE_BUBBLE_PLOT = True
MAKE_DIVERSITY_PLOTS = False
MAKE_FAMILY_DIVERSITY_PLOTS = False
MAKE_RAREFACTION_PLOT = False
MAKE_BETWEEN_LIBRARY_SIMILARITY = False
MAKE_FAMILY_ENRICHMENT_PLOT = False
MAKE_SEQUENCE_LOGOS = False
MAKE_PATTERN_PLOTS = False

# Bubble plot: display subsampling never changes saved calculations.
BUBBLE_MAX_POINTS = 150_000
BUBBLE_TOP_ABUNDANCE_KEEP = 20_000
BUBBLE_RANDOM_SEED = 20261130
BUBBLE_MIN_PERCENT = 0.0
BUBBLE_Y_LOG = True
BUBBLE_SIZE_MIN = 8.0
BUBBLE_SIZE_MAX = 320.0
BUBBLE_ENRICHMENT_CAP = 10_000.0  # visualization cap only
BUBBLE_LEGEND_FOLDS = [1, 10, 100, 1_000, 10_000]  # representative POST/PRE fold values
BUBBLE_LEGEND_COLOR = "#777777"
BUBBLE_ALPHA = 0.48
BUBBLE_LABEL_TOP_N = 0           # 0 = no sequence labels
BUBBLE_LABEL_BY = "fold"          # "fold" or "post_reads"
BUBBLE_LABEL_MIN_POST_READS = 5

# Sequence logos
LOGO_TOP_N = 50
LOGO_MIN_FOLD_ENRICHMENT = 500.0
LOGO_MIN_POST_READS = 1
LOGO_SPLIT_BY_FAMILY = True
LOGO_MAX_FAMILIES_PER_COMPARISON = 20

# Patterns: X = exactly one arbitrary amino acid; full peptide match.
PEPTIDE_PATTERNS = {
    "AAV6": "TGSAATAA",
    "RGD1": "LSERGDSSP",
    "RGD2": "RLARGDAAY",
    "RGD3": "VRSRGDLMY",
    "WSNG1": "KSSWSNGARG",
    "WSNG2": "VRPWSNGLLL",
    "WSNG3": "SPMRSNGART",
    "WSNG4": "NRYWSNGLAE",
}
PATTERN_PLOT_METRIC = "both"       # "percent", "log_percent", "both"
PATTERN_LOG_PSEUDOCOUNT_READS = 0.5

DIVERSITY_METRICS = [
    "Effective_Number_of_Variants", "Shannon_Entropy_nats",
    "Inverse_Simpson_Diversity", "Pielou_Evenness",
    "Singleton_Variant_Fraction", "Top10_Read_Fraction", "Top50_Read_Fraction"
]
DIVERSITY_X_ORDER = "biological"   # "biological" or "metric"
FAMILY_TOP_N = 30
RAREFACTION_POINTS = 25

TITER_FILE = None                  # optional CSV: Sample,Titer
TITER_VALUE_COLUMN = "Titer"


def save_figure(fig, output_path, **savefig_kwargs):
    """Save one figure as enabled PNG/SVG/PDF formats with identical layout."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    stem = output_path.with_suffix("") if suffix in {".png", ".svg", ".pdf"} else output_path
    base_kwargs = dict(savefig_kwargs)

    if SAVE_PNG:
        png_kwargs = dict(base_kwargs)
        png_kwargs.setdefault("dpi", FIGURE_DPI)
        fig.savefig(stem.with_suffix(".png"), format="png", **png_kwargs)

    if SAVE_SVG:
        svg_kwargs = dict(base_kwargs)
        svg_kwargs.setdefault("transparent", SVG_TRANSPARENT)
        with matplotlib.rc_context({"svg.fonttype": SVG_FONT_TYPE}):
            fig.savefig(stem.with_suffix(".svg"), format="svg", **svg_kwargs)

    if SAVE_PDF:
        pdf_kwargs = dict(base_kwargs)
        pdf_kwargs.setdefault("transparent", PDF_TRANSPARENT)
        fig.savefig(stem.with_suffix(".pdf"), format="pdf", **pdf_kwargs)

# ================================ HELPERS ==================================
AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY*]+$")

def log(s): print(f"[INFO] {s}", flush=True)

def stem(a,b): return f"{a}_to_{b}"

def pair_path(a,b):
    return OUTPUT_DIR / "pairwise_enrichment" / f"{stem(a,b)}_log_enrichment.csv.gz"

def save_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip" if str(path).endswith(".gz") else None)

def cache_valid(path, required):
    if FORCE_RECALCULATE or not SKIP_EXISTING_RESULTS or not path.exists():
        return False
    try:
        cols = pd.read_csv(path, nrows=0).columns
        if not set(required).issubset(cols): return False
        if pd.read_csv(path, nrows=1).empty: return False
        log(f"[CACHE HIT] {path.name}")
        return True
    except Exception as e:
        log(f"[CACHE INVALID] {path.name}: {e}")
        return False

def find_input(lib):
    candidates = [
        RESULTS_DIR/lib/f"{lib}_peptide_counts.csv.gz",
        RESULTS_DIR/lib/f"{lib}_peptide_counts.csv",
        RESULTS_DIR/f"{lib}_peptide_counts.csv.gz",
        RESULTS_DIR/f"{lib}_peptide_counts.csv"
    ]
    for p in candidates:
        if p.exists(): return p
    raise FileNotFoundError(f"No peptide-count CSV for {lib}: " + "; ".join(map(str,candidates)))

def load_peptides(lib):
    p = find_input(lib)
    log(f"[LOAD] {lib}: {p}")
    df = pd.read_csv(p, usecols=lambda c: c in {PEPTIDE_COLUMN,COUNT_COLUMN,FAMILY_COLUMN},
                     low_memory=False)
    missing = [c for c in (PEPTIDE_COLUMN,COUNT_COLUMN) if c not in df]
    if missing: raise ValueError(f"{p} missing columns {missing}")
    df[PEPTIDE_COLUMN] = df[PEPTIDE_COLUMN].astype(str).str.strip().str.upper()
    df[COUNT_COLUMN] = pd.to_numeric(df[COUNT_COLUMN],errors="coerce").fillna(0)
    df = df[df[PEPTIDE_COLUMN].map(lambda x: bool(AA_RE.fullmatch(x))) & (df[COUNT_COLUMN]>0)].copy()
    agg = {COUNT_COLUMN:"sum"}
    if FAMILY_COLUMN in df: agg[FAMILY_COLUMN] = "first"
    df = df.groupby(PEPTIDE_COLUMN,as_index=False,sort=False).agg(agg)
    df[COUNT_COLUMN] = df[COUNT_COLUMN].astype(np.int64)
    log(f"[LOAD] {lib}: reads={df[COUNT_COLUMN].sum():,}; variants={len(df):,}")
    return df

def get_colors(libs):
    if PLOT_COLORS is None: return {x:DEFAULT_COLORS.get(x,"#777777") for x in libs}
    if isinstance(PLOT_COLORS,dict):
        return {x:PLOT_COLORS.get(x,DEFAULT_COLORS.get(x,"#777777")) for x in libs}
    if isinstance(PLOT_COLORS,(list,tuple)):
        if len(PLOT_COLORS)!=len(libs): raise ValueError("PLOT_COLORS list must match selected libraries.")
        return dict(zip(libs,PLOT_COLORS))
    raise TypeError("PLOT_COLORS must be None, dict, or list.")

def get_pairs(available):
    requested = PLOT_COMPARISONS if PLOT_COMPARISONS is not None else COMPARISONS
    out=[]
    for a,b in requested:
        if a in available and b in available: out.append((a,b))
        else: warnings.warn(f"Skipping {a}->{b}: input library missing.")
    return out

# ============================== DIVERSITY ==================================
def diversity_metrics(df,lib):
    c=df[COUNT_COLUMN].to_numpy(float); total=c.sum(); n=len(c)
    if total<=0 or n==0: return {"Sample":lib,"Number_of_Filtered_Reads":0,"Number_of_Variants":0}
    p=c/total; h=float(-np.sum(p*np.log(p))); inv=float(1/np.sum(p*p))
    sc=np.sort(c)[::-1]
    return {
        "Sample":lib,"Number_of_Filtered_Reads":int(total),"Number_of_Variants":n,
        "Effective_Number_of_Variants":float(np.exp(h)),"Shannon_Entropy_nats":h,
        "Inverse_Simpson_Diversity":inv,"Simpson_1_minus_D":float(1-np.sum(p*p)),
        "Pielou_Evenness":float(h/np.log(n)) if n>1 else 1.0,
        "Singleton_Variants":int(np.sum(c==1)),
        "Singleton_Variant_Fraction":float(np.mean(c==1)),
        "Variants_ge_2_reads":int(np.sum(c>=2)),"Variants_ge_5_reads":int(np.sum(c>=5)),
        "Variants_ge_10_reads":int(np.sum(c>=10)),
        "Top1_Read_Fraction":float(sc[:1].sum()/total),
        "Top10_Read_Fraction":float(sc[:10].sum()/total),
        "Top50_Read_Fraction":float(sc[:50].sum()/total)
    }

def family_tables(libs):
    rows=[]
    for lib in libs:
        d=load_peptides(lib)
        if FAMILY_COLUMN not in d: log(f"[FAMILY] {lib}: no family column"); continue
        d[FAMILY_COLUMN]=d[FAMILY_COLUMN].fillna("Unclassified").astype(str)
        total=d[COUNT_COLUMN].sum()
        for fam,s in d.groupby(FAMILY_COLUMN,sort=False):
            c=s[COUNT_COLUMN].to_numpy(float); n=c.sum(); p=c/n if n else np.array([])
            h=float(-np.sum(p[p>0]*np.log(p[p>0]))) if len(p) else 0
            rows.append({"Sample":lib,"Family":fam,"Family_Reads":int(n),
                "Family_Read_Fraction":n/total if total else 0,"Family_Variants":len(s),
                "Family_Effective_Number_of_Variants":float(np.exp(h)),
                "Family_Shannon_Entropy_nats":h,
                "Family_Inverse_Simpson":float(1/np.sum(p*p)) if len(p) else 0,
                "Family_Singleton_Fraction":float(np.mean(c==1)) if len(c) else 0})
        del d; gc.collect()
    fam=pd.DataFrame(rows); overall=[]
    if not fam.empty:
        for lib,s in fam.groupby("Sample"):
            p=s.Family_Read_Fraction.to_numpy(float); p=p[p>0]
            h=float(-np.sum(p*np.log(p))) if len(p) else 0
            overall.append({"Sample":lib,"Number_of_Families":len(s),
                "Family_Shannon_Entropy_nats":h,"Family_Effective_Number":float(np.exp(h)),
                "Family_Inverse_Simpson":float(1/np.sum(p*p)) if len(p) else 0,
                "Top1_Family_Read_Fraction":s.Family_Read_Fraction.max(),
                "Top5_Family_Read_Fraction":s.nlargest(5,"Family_Read_Fraction").Family_Read_Fraction.sum()})
    return fam,pd.DataFrame(overall)

def rarefaction(libs):
    rows=[]
    for lib in libs:
        d=load_peptides(lib); c=d[COUNT_COLUMN].to_numpy(float); total=int(c.sum())
        if total:
            p=c/total; depths=np.unique(np.maximum(1,np.geomspace(1,total,RAREFACTION_POINTS).astype(int)))
            for depth in depths:
                expected=0.
                for start in range(0,len(p),200000):
                    pp=p[start:start+200000]
                    expected+=float(np.sum(-np.expm1(depth*np.log1p(-np.minimum(pp,1-1e-15)))))
                rows.append({"Sample":lib,"Read_Depth":int(depth),
                             "Expected_Observed_Variants":expected,"Total_Reads":total})
        del d; gc.collect()
    return pd.DataFrame(rows)

def similarities(libs):
    rows=[]
    for i,a_name in enumerate(libs):
        for b_name in libs[i+1:]:
            log(f"[SIMILARITY] {a_name} vs {b_name}")
            da,db=load_peptides(a_name),load_peptides(b_name)
            a=dict(zip(da[PEPTIDE_COLUMN],da[COUNT_COLUMN].astype(float)))
            b=dict(zip(db[PEPTIDE_COLUMN],db[COUNT_COLUMN].astype(float)))
            ka,kb=set(a),set(b); union=ka|kb; inter=ka&kb
            na,nb=sum(a.values()),sum(b.values()); dot=aa=bb=diff=0.
            for seq in union:
                xa,xb=a.get(seq,0),b.get(seq,0); pa=xa/na if na else 0; pb=xb/nb if nb else 0
                dot+=pa*pb; aa+=pa*pa; bb+=pb*pb; diff+=abs(xa-xb)
            rows.append({"Library_A":a_name,"Library_B":b_name,"Shared_Variants":len(inter),
                "Union_Variants":len(union),"Jaccard_Similarity":len(inter)/len(union) if union else np.nan,
                "Bray_Curtis_Similarity":1-diff/(na+nb) if na+nb else np.nan,
                "Morisita_Horn_Similarity":2*dot/(aa+bb) if aa+bb else np.nan})
            del da,db,a,b,ka,kb,union,inter; gc.collect()
    return pd.DataFrame(rows)

# ========================== PAIRWISE ENRICHMENT =============================
def calculate_pair(pre_df,post_df,pre,post):
    npre=float(pre_df[COUNT_COLUMN].sum()); npost=float(post_df[COUNT_COLUMN].sum())
    m=pre_df[[PEPTIDE_COLUMN,COUNT_COLUMN]].merge(
        post_df[[PEPTIDE_COLUMN,COUNT_COLUMN]],on=PEPTIDE_COLUMN,how="outer",suffixes=("_pre","_post"))
    cp=m[f"{COUNT_COLUMN}_pre"].fillna(0).to_numpy(float)
    cq=m[f"{COUNT_COLUMN}_post"].fillna(0).to_numpy(float)
    k=len(m); c=float(PSEUDOCOUNT)
    np_=cp+c; nq=cq+c; Np=npre+c*k; Nq=npost+c*k
    pp=np_/Np; pq=nq/Nq; le=np.log(pq)-np.log(pp)
    var=(1/nq)*(1-pq)+(1/np_)*(1-pp); se=np.sqrt(np.maximum(var,0))
    out=pd.DataFrame({PEPTIDE_COLUMN:m[PEPTIDE_COLUMN],"Pre_Library":pre,"Post_Library":post,
        "Pre_Read_Count":cp.astype(np.int64),"Post_Read_Count":cq.astype(np.int64),
        "Pre_Frequency":pp,"Post_Frequency":pq,"Pre_Percent_Reads":100*pp,
        "Post_Percent_Reads":100*pq,"Log_Enrichment":le,
        "Enrichment_Fold":np.exp(np.clip(le,-700,700)),
        "Variance_Log_Enrichment":var,"SE_Log_Enrichment":se,
        "LogEnrichment_CI95_Lower":le-1.96*se,"LogEnrichment_CI95_Upper":le+1.96*se})
    fam_frames=[]
    for d in (post_df,pre_df):
        if FAMILY_COLUMN in d:
            fam_frames.append(d[[PEPTIDE_COLUMN,FAMILY_COLUMN]].drop_duplicates().rename(columns={FAMILY_COLUMN:"Family"}))
    if fam_frames:
        fam=fam_frames[0]
        for extra in fam_frames[1:]:
            fam=fam.merge(extra.rename(columns={"Family":"Family_alt"}),on=PEPTIDE_COLUMN,how="outer")
            fam["Family"]=fam.Family.fillna(fam.Family_alt); fam.drop(columns="Family_alt",inplace=True)
        out=out.merge(fam,on=PEPTIDE_COLUMN,how="left")
    return out.sort_values(["Log_Enrichment","Post_Read_Count"],ascending=False).reset_index(drop=True)

def run_pairs(pairs):
    paths=[]; req=[PEPTIDE_COLUMN,"Log_Enrichment","Enrichment_Fold","Post_Read_Count","Post_Percent_Reads"]
    for pre,post in pairs:
        out=pair_path(pre,post)
        if cache_valid(out,req): paths.append(out); continue
        log(f"[ENRICH] {pre} -> {post}")
        a,b=load_peptides(pre),load_peptides(post)
        result=calculate_pair(a,b,pre,post); save_csv(result,out)
        positive=result[result.LogEnrichment_CI95_Lower>0]
        save_csv(positive,OUTPUT_DIR/"pairwise_enrichment"/f"{stem(pre,post)}_positive_CI_variants.csv.gz")
        log(f"[ENRICH] {len(result):,} variants; positive lower 95% CI={len(positive):,}")
        paths.append(out); del a,b,result,positive; gc.collect()
    return paths

def family_enrichment(fam,pairs):
    if fam.empty:return
    for pre,post in pairs:
        out=OUTPUT_DIR/"pairwise_enrichment"/f"{stem(pre,post)}_family_enrichment.csv"
        if cache_valid(out,["Family","Log_Enrichment","Enrichment_Fold"]):continue
        a=fam[fam.Sample==pre].set_index("Family").Family_Reads
        b=fam[fam.Sample==post].set_index("Family").Family_Reads
        keys=a.index.union(b.index); ca=a.reindex(keys,fill_value=0).astype(float); cb=b.reindex(keys,fill_value=0).astype(float)
        k=len(keys); pa=(ca+PSEUDOCOUNT)/(ca.sum()+PSEUDOCOUNT*k); pb=(cb+PSEUDOCOUNT)/(cb.sum()+PSEUDOCOUNT*k)
        le=np.log(pb)-np.log(pa)
        save_csv(pd.DataFrame({"Family":keys,"Pre_Library":pre,"Post_Library":post,
            "Pre_Read_Fraction":pa.values,"Post_Read_Fraction":pb.values,
            "Log_Enrichment":le.values,"Enrichment_Fold":np.exp(le.values)}),out)

# ============================== PLOT HELPERS ===============================
def plot_diversity(df,colors):
    if df.empty:return
    order=[x for x in LIBRARY_ORDER if x in set(df.Sample)]
    for metric in DIVERSITY_METRICS:
        if metric not in df:continue
        s=df.set_index("Sample").reindex(order).dropna(subset=[metric]).reset_index()
        if DIVERSITY_X_ORDER=="metric":s=s.sort_values(metric,ascending=False)
        fig,ax=plt.subplots(figsize=(max(7,len(s)),4.8))
        ax.plot(s.Sample,s[metric],color="#777777",lw=1,alpha=.6)
        for _,r in s.iterrows():
            ax.scatter(r.Sample,r[metric],s=85,color=colors.get(r.Sample,"#777777"),edgecolor="black",lw=.5)
        ax.set(xlabel="Library",ylabel=metric.replace("_"," "),title=metric.replace("_"," "))
        ax.grid(axis="y",alpha=.2); ax.tick_params(axis="x",rotation=35)
        fig.tight_layout(); save_figure(fig, OUTPUT_DIR/f"diversity_{metric}.png",dpi=300); plt.close(fig)

def plot_family_heatmaps(df,libs):
    if df.empty:return
    top=df.groupby("Family").Family_Reads.sum().nlargest(FAMILY_TOP_N).index
    for metric in ["Family_Read_Fraction","Family_Effective_Number_of_Variants",
                   "Family_Shannon_Entropy_nats","Family_Inverse_Simpson"]:
        mat=df.pivot_table(index="Family",columns="Sample",values=metric,aggfunc="first").reindex(index=top,columns=libs).fillna(0)
        fig,ax=plt.subplots(figsize=(max(8,len(libs)*1.2),max(5,len(mat)*.25)))
        im=ax.imshow(mat.values,aspect="auto",interpolation="nearest",cmap="viridis")
        ax.set_xticks(range(len(mat.columns)),labels=mat.columns,rotation=35,ha="right")
        ax.set_yticks(range(len(mat.index)),labels=mat.index); ax.set_title(metric.replace("_"," "))
        fig.colorbar(im,ax=ax,label=metric); fig.tight_layout()
        save_figure(fig, OUTPUT_DIR/f"family_heatmap_{metric}.png",dpi=300); plt.close(fig)

def plot_similarity(df,libs):
    if df.empty or not libs:return
    for metric in ["Jaccard_Similarity","Bray_Curtis_Similarity","Morisita_Horn_Similarity"]:
        mat=pd.DataFrame(np.eye(len(libs)),index=libs,columns=libs)
        for _,r in df.iterrows():
            if r.Library_A in mat.index and r.Library_B in mat.columns:
                mat.loc[r.Library_A,r.Library_B]=mat.loc[r.Library_B,r.Library_A]=r[metric]
        fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(mat.values,vmin=0,vmax=1,cmap="viridis")
        ax.set_xticks(range(len(libs)),labels=libs,rotation=35,ha="right"); ax.set_yticks(range(len(libs)),labels=libs)
        ax.set_title(metric.replace("_"," ")); fig.colorbar(im,ax=ax,label="Similarity")
        fig.tight_layout(); save_figure(fig, OUTPUT_DIR/f"similarity_{metric}.png",dpi=300); plt.close(fig)

def plot_rarefaction(df,colors):
    if df.empty:return
    fig,ax=plt.subplots(figsize=(8.5,5.5))
    for lib,s in df.groupby("Sample"):
        s=s.sort_values("Read_Depth"); ax.plot(s.Read_Depth,s.Expected_Observed_Variants,color=colors.get(lib),lw=2,label=lib)
    ax.set_xscale("log"); ax.set(xlabel="Subsampled read depth",ylabel="Expected observed variants",title="Rarefaction curves")
    ax.legend(frameon=False,ncol=2); ax.grid(alpha=.2); fig.tight_layout()
    save_figure(fig, OUTPUT_DIR/"rarefaction_curves.png",dpi=300); plt.close(fig)

def plot_family_enrichment(pairs):
    tables=[]
    for a,b in pairs:
        p=OUTPUT_DIR/"pairwise_enrichment"/f"{stem(a,b)}_family_enrichment.csv"
        if p.exists():
            d=pd.read_csv(p); d["Comparison"]=f"{a} → {b}"; tables.append(d)
    if not tables:return
    d=pd.concat(tables,ignore_index=True); top=d.groupby("Family").Post_Read_Fraction.max().nlargest(FAMILY_TOP_N).index
    mat=d.pivot_table(index="Family",columns="Comparison",values="Log_Enrichment").reindex(index=top)
    v=mat.to_numpy(float); lim=max(float(np.nanpercentile(np.abs(v),95)) if np.isfinite(v).any() else 1,1e-9)
    fig,ax=plt.subplots(figsize=(max(8,mat.shape[1]*1.3),max(5,mat.shape[0]*.25)))
    im=ax.imshow(v,aspect="auto",cmap="coolwarm",vmin=-lim,vmax=lim)
    ax.set_xticks(range(len(mat.columns)),labels=mat.columns,rotation=35,ha="right")
    ax.set_yticks(range(len(mat.index)),labels=mat.index); ax.set_title("Family-level log enrichment")
    fig.colorbar(im,ax=ax,label="Natural-log enrichment"); fig.tight_layout()
    save_figure(fig, OUTPUT_DIR/"family_level_log_enrichment.png",dpi=300); plt.close(fig)

# ======================= ENRICHMENT BUBBLE PLOT =============================
def bubble_sizes(fold):
    f=np.nan_to_num(np.asarray(fold,float),nan=1,posinf=BUBBLE_ENRICHMENT_CAP)
    f=np.clip(f,0,BUBBLE_ENRICHMENT_CAP)
    z=np.log10(1+f)/np.log10(1+BUBBLE_ENRICHMENT_CAP)
    return BUBBLE_SIZE_MIN+z*(BUBBLE_SIZE_MAX-BUBBLE_SIZE_MIN)

def make_bubble_legend_handles():
    """Create size-legend handles consistent with the bubble_sizes() mapping."""
    cap = float(BUBBLE_ENRICHMENT_CAP)
    requested = [float(x) for x in BUBBLE_LEGEND_FOLDS
                 if float(x) > 0 and float(x) <= cap]
    if cap > 0:
        requested.append(cap)
    folds = list(dict.fromkeys(requested))

    handles = []
    for fold in folds:
        area = float(bubble_sizes([fold])[0])
        handles.append(
            Line2D(
                [], [], linestyle="none", marker="o",
                markersize=np.sqrt(area),
                markerfacecolor=BUBBLE_LEGEND_COLOR,
                markeredgecolor="black", markeredgewidth=0.6,
                alpha=0.65, label=f"{fold:,.0f}×"
            )
        )
    return handles


def get_post_library_total_reads(library: str) -> int:
    """
    Return the unadjusted total filtered reads for a library.
    Reads only the count column, avoiding loading/grouping the full peptide table.
    Used only when an old pairwise table lacks both Post_Percent_Reads and
    Post_Frequency.
    """
    input_path = find_input(library)
    try:
        counts = pd.read_csv(input_path, usecols=[COUNT_COLUMN], low_memory=False)[COUNT_COLUMN]
    except Exception as exc:
        raise RuntimeError(
            f"Cannot calculate POST read percentage for {library}. "
            f"Failed to read {COUNT_COLUMN} from {input_path}: {exc}"
        ) from exc
    total = pd.to_numeric(counts, errors="coerce").fillna(0).clip(lower=0).sum()
    if total <= 0:
        raise ValueError(f"{library} has zero filtered reads in {input_path}")
    return int(total)


def plot_bubbles(pairs, colors):
    """
    Plot one bubble per POST-library peptide.

    X = random position
    Y = actual POST read percentage
    Bubble area = log-scaled enrichment fold

    Layout:
      - Manual Matplotlib layout only (no constrained_layout)
      - Shared X-axis title
      - Shared bubble-size legend below the X-axis title
      - PNG/SVG/PDF exported from the same figure
    """
    if not pairs:
        log("[BUBBLE] No comparisons")
        return

    n = len(pairs)

    # IMPORTANT:
    # constrained_layout must be False because we use subplots_adjust below.
    # Do not combine constrained_layout=True with subplots_adjust().
    fig, axes = plt.subplots(
        1,
        n,
        figsize=(max(5.2, 3.6 * n), 7.2),
        sharey=True,
        constrained_layout=False
    )

    if n == 1:
        axes = [axes]

    rng = np.random.default_rng(BUBBLE_RANDOM_SEED)
    total_reads_cache = {}

    for ax, (pre, post) in zip(axes, pairs):
        path = pair_path(pre, post)

        if not path.exists():
            log(f"[BUBBLE] Missing enrichment table: {path}")
            ax.set_visible(False)
            continue

        # Read only columns actually present in this CSV.
        header = pd.read_csv(path, nrows=0).columns.tolist()

        required_base = [
            PEPTIDE_COLUMN,
            "Post_Read_Count",
            "Enrichment_Fold"
        ]

        missing = [c for c in required_base if c not in header]

        if missing:
            raise ValueError(
                f"{path} is missing required columns {missing}. "
                f"Available columns: {header}"
            )

        optional = [
            "Post_Percent_Reads",
            "Post_Frequency",
            "Log_Enrichment",
            "Family"
        ]

        usecols = required_base + [
            c for c in optional if c in header
        ]

        d = pd.read_csv(
            path,
            usecols=usecols,
            low_memory=False
        )

        d[PEPTIDE_COLUMN] = (
            d[PEPTIDE_COLUMN]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        d["Post_Read_Count"] = pd.to_numeric(
            d["Post_Read_Count"],
            errors="coerce"
        )

        d["Enrichment_Fold"] = pd.to_numeric(
            d["Enrichment_Fold"],
            errors="coerce"
        )

        d = d.dropna(
            subset=[
                PEPTIDE_COLUMN,
                "Post_Read_Count",
                "Enrichment_Fold"
            ]
        )

        d = d[d["Post_Read_Count"] > 0].copy()

        # ---------------------------------------------------------
        # Resolve POST percentage.
        # ---------------------------------------------------------
        if "Post_Percent_Reads" in d.columns:
            d["Post_Percent_Reads"] = pd.to_numeric(
                d["Post_Percent_Reads"],
                errors="coerce"
            )

            percent_source = "Post_Percent_Reads"

        else:
            try:
                if post not in total_reads_cache:
                    total_reads_cache[post] = (
                        get_post_library_total_reads(post)
                    )

                post_total = total_reads_cache[post]

                d["Post_Percent_Reads"] = (
                    100.0 * d["Post_Read_Count"] / post_total
                )

                percent_source = (
                    f"Post_Read_Count / {post_total:,} × 100"
                )

            except Exception as total_exc:
                if "Post_Frequency" not in d.columns:
                    raise

                d["Post_Percent_Reads"] = (
                    100.0
                    * pd.to_numeric(
                        d["Post_Frequency"],
                        errors="coerce"
                    )
                )

                percent_source = (
                    "Post_Frequency × 100 "
                    "(fallback; raw POST total unavailable)"
                )

                log(
                    f"[BUBBLE WARNING] {post}: "
                    f"using adjusted Post_Frequency; "
                    f"could not read raw total: {total_exc}"
                )

        d = d.replace(
            [np.inf, -np.inf],
            np.nan
        )

        d = d.dropna(
            subset=["Post_Percent_Reads"]
        )

        d = d[
            (d["Post_Percent_Reads"] > 0)
            & (
                d["Post_Percent_Reads"]
                >= BUBBLE_MIN_PERCENT
            )
        ].copy()

        if d.empty:
            log(
                f"[BUBBLE] {pre}->{post}: "
                "no variants remain after filtering."
            )

            ax.set_title(
                f"{pre} → {post}\n(no data)",
                fontweight="bold"
            )
            continue

        # ---------------------------------------------------------
        # Select plotting subset.
        # ---------------------------------------------------------
        d.sort_values(
            "Post_Read_Count",
            ascending=False,
            inplace=True
        )

        label = pd.DataFrame(columns=d.columns)

        if BUBBLE_LABEL_TOP_N > 0:
            label = d[
                d["Post_Read_Count"]
                >= BUBBLE_LABEL_MIN_POST_READS
            ].copy()

            key = (
                "Enrichment_Fold"
                if BUBBLE_LABEL_BY == "fold"
                else "Post_Read_Count"
            )

            if BUBBLE_LABEL_BY not in {
                "fold",
                "post_reads"
            }:
                raise ValueError(
                    "BUBBLE_LABEL_BY must be "
                    "'fold' or 'post_reads'."
                )

            label.sort_values(
                key,
                ascending=False,
                inplace=True
            )

            label = label.head(BUBBLE_LABEL_TOP_N)

        top = d.iloc[
            :min(BUBBLE_TOP_ABUNDANCE_KEEP, len(d))
        ]

        tail = d.iloc[len(top):]

        n_random = min(
            max(0, BUBBLE_MAX_POINTS - len(top)),
            len(tail)
        )

        if n_random:
            idx = rng.choice(
                tail.index.to_numpy(),
                size=n_random,
                replace=False
            )

            sampled = pd.concat(
                [top, tail.loc[idx]],
                ignore_index=True
            )

        else:
            sampled = top.copy()

        if not label.empty:
            sampled = pd.concat(
                [sampled, label],
                ignore_index=True
            )

            sampled.drop_duplicates(
                subset=[PEPTIDE_COLUMN],
                keep="first",
                inplace=True
            )

        # ---------------------------------------------------------
        # Bubble plot.
        # ---------------------------------------------------------
        x = rng.uniform(
            0,
            1,
            len(sampled)
        )

        y = sampled[
            "Post_Percent_Reads"
        ].to_numpy(float)

        sizes = bubble_sizes(
            sampled["Enrichment_Fold"].to_numpy(float)
        )

        point_color = colors.get(
            post,
            DEFAULT_COLORS.get(post, "#777777")
        )

        ax.scatter(
            x,
            y,
            s=sizes,
            color=point_color,
            alpha=BUBBLE_ALPHA,
            edgecolors="black",
            linewidths=0.12,
            rasterized=True
        )

        # ---------------------------------------------------------
        # Optional sequence labels.
        # ---------------------------------------------------------
        if not label.empty:
            x_by_seq = dict(
                zip(
                    sampled[PEPTIDE_COLUMN].astype(str),
                    x
                )
            )

            for _, row in label.iterrows():
                seq = str(row[PEPTIDE_COLUMN])
                lx = x_by_seq[seq]

                ly = max(
                    float(row["Post_Percent_Reads"]),
                    1e-10
                )

                ax.annotate(
                    seq,
                    (lx, ly),
                    xytext=(3, 5),
                    textcoords="offset points",
                    fontsize=6.5,
                    rotation=25,
                    ha="left",
                    arrowprops=dict(
                        arrowstyle="-",
                        lw=0.35,
                        alpha=0.45
                    )
                )

        # ---------------------------------------------------------
        # Axes styling.
        # ---------------------------------------------------------
        ax.set_title(
            f"{pre} → {post}",
            fontweight="bold",
            fontsize=12,
            pad=10
        )

        ax.set_xlim(-0.03, 1.03)

        if BUBBLE_Y_LOG:
            ax.set_yscale("log")

        ax.grid(
            True,
            which="major",
            axis="y",
            alpha=0.22
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.tick_params(
            axis="x",
            labelsize=9,
            pad=3
        )

        ax.tick_params(
            axis="y",
            labelsize=9
        )

        log(
            f"[BUBBLE] {pre}->{post}: "
            f"displayed {len(sampled):,}/{len(d):,}; "
            f"labels={len(label)}; "
            f"percentage source={percent_source}; "
            f"color={point_color}"
        )

        del d, sampled, label
        gc.collect()

    # -------------------------------------------------------------
    # Shared labels and title.
    # -------------------------------------------------------------
    axes[0].set_ylabel(
        "Percentage of filtered reads in POST library (%)",
        fontsize=11,
        labelpad=8
    )

    fig.suptitle(
        "AAV capsid variant abundance and enrichment\n"
        "Bubble area = log-scaled fold enrichment vs PRE library",
        fontsize=14,
        fontweight="bold",
        y=0.965
    )

    # -------------------------------------------------------------
    # IMPORTANT: reserve three separate vertical regions:
    #
    # 1. Axes + x tick labels
    # 2. Shared X-axis title
    # 3. Bubble-size legend
    #
    # Coordinates are figure fractions (0 to 1).
    # -------------------------------------------------------------
    fig.subplots_adjust(
        left=0.085,
        right=0.99,
        top=0.86,
        bottom=0.31,
        wspace=0.08
    )

    # Shared X-axis title.
    # This is below the x tick labels and above the legend.
    fig.supxlabel(
        "Unique peptide variants (randomized positions)",
        fontsize=11,
        y=0.195
    )

    # -------------------------------------------------------------
    # Shared bubble-size legend.
    # -------------------------------------------------------------
    legend_handles = make_bubble_legend_handles()

    if legend_handles:
        fig.legend(
            handles=legend_handles,
            title="Enrichment fold (POST / PRE)",
            loc="lower center",
            bbox_to_anchor=(0.5, 0.015),
            ncol=min(5, len(legend_handles)),
            frameon=False,
            fontsize=9,
            title_fontsize=10,
            columnspacing=1.5,
            handletextpad=0.6,
            labelspacing=0.8,
            borderaxespad=0
        )

    # -------------------------------------------------------------
    # Export.
    # All three formats use this exact same figure and layout.
    # -------------------------------------------------------------
    out_file = (
        OUTPUT_DIR
        / "AAV_enrichment_bubble_comparisons.png"
    )

    save_figure(
        fig,
        out_file,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        pad_inches=0.15
    )

    plt.close(fig)

    log(f"[BUBBLE] Saved: {out_file}")

# =============================== LOGOS =====================================
def make_logo(group,title,outfile):
    try:import logomaker
    except ImportError:
        warnings.warn("Install logomaker: pip install logomaker");return
    seqs=group[PEPTIDE_COLUMN].astype(str).tolist()
    if len(seqs)<2 or len({len(s) for s in seqs})!=1:return
    alphabet=list("ACDEFGHIKLMNPQRSTVWY")
    mat=pd.DataFrame(0.,index=range(len(seqs[0])),columns=alphabet)
    for s in seqs:
        for i,aa in enumerate(s):
            if aa in mat:mat.loc[i,aa]+=1
    mat=mat.div(mat.sum(axis=1).replace(0,np.nan),axis=0).fillna(0)
    fig,ax=plt.subplots(figsize=(max(7,len(seqs[0])*.48),3.2))
    logomaker.Logo(mat,ax=ax,color_scheme="weblogo_protein")
    ax.set(title=title,xlabel="Peptide position",ylabel="Amino-acid frequency")
    ax.set_xticks(range(len(seqs[0])),labels=range(1,len(seqs[0])+1))
    fig.tight_layout();save_figure(fig, outfile,dpi=300,bbox_inches="tight");plt.close(fig)

def logos(paths):
    for p in paths:
        d=pd.read_csv(p,low_memory=False)
        ok=d[PEPTIDE_COLUMN].astype(str).str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+")
        s=d[(d.Enrichment_Fold>=LOGO_MIN_FOLD_ENRICHMENT)&(d.Post_Read_Count>=LOGO_MIN_POST_READS)&ok].copy()
        s.sort_values(["Post_Read_Count","Log_Enrichment"],ascending=False,inplace=True)
        if s.empty:continue
        folder=OUTPUT_DIR/"sequence_logos"/p.stem;folder.mkdir(parents=True,exist_ok=True)
        if LOGO_SPLIT_BY_FAMILY and "Family" in s:
            fams=s.Family.fillna("Unclassified").astype(str).value_counts().index[:LOGO_MAX_FAMILIES_PER_COMPARISON]
            for fam in fams:
                sub=s[s.Family.fillna("Unclassified").astype(str)==fam].head(LOGO_TOP_N)
                if len(sub)<2:continue
                safe=re.sub(r"[^A-Za-z0-9_-]+","_",fam)
                make_logo(sub,f"{p.stem} | {fam} | top {len(sub)}",folder/f"{safe}_logo.png")
                save_csv(sub,folder/f"{safe}_logo_input.csv")
        else:
            sub=s.head(LOGO_TOP_N);make_logo(sub,f"{p.stem} | top {len(sub)}",folder/"all_top_enriched_logo.png")
            save_csv(sub,folder/"logo_input_top_sequences.csv")
        del d,s;gc.collect()

# ============================ PATTERN TRACKING =============================
def pattern_regex(pattern):
    p=pattern.strip().upper()
    if not p or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYX]+",p):
        raise ValueError(f"Invalid pattern {pattern!r}")
    return re.compile("".join("." if x=="X" else re.escape(x) for x in p))

def calculate_patterns(libs,pairs):
    freqfile=OUTPUT_DIR/"peptide_pattern_frequency.csv"
    req=["Pattern_ID","Pattern","Sample","Matching_Reads","Percent_Reads","Log10_Percent_Reads"]
    if not cache_valid(freqfile,req):
        compiled={k:pattern_regex(v) for k,v in PEPTIDE_PATTERNS.items()};rows=[]
        for lib in libs:
            d=load_peptides(lib); total=int(d[COUNT_COLUMN].sum()); seq=d[PEPTIDE_COLUMN].astype(str)
            for name,rx in compiled.items():
                hit=seq.str.fullmatch(rx); reads=int(d.loc[hit,COUNT_COLUMN].sum()); nv=int(hit.sum())
                pct=100*reads/total if total else 0
                logpct=float(np.log10(100*(reads+PATTERN_LOG_PSEUDOCOUNT_READS)/
                    (total+PATTERN_LOG_PSEUDOCOUNT_READS))) if total else np.nan
                rows.append({"Pattern_ID":name,"Pattern":PEPTIDE_PATTERNS[name],"Sample":lib,
                    "Matching_Reads":reads,"Matching_Variants":nv,"Total_Filtered_Reads":total,
                    "Read_Frequency":reads/total if total else 0,"Percent_Reads":pct,
                    "Log10_Percent_Reads":logpct})
            del d;gc.collect()
        save_csv(pd.DataFrame(rows),freqfile)
    enrichfile=OUTPUT_DIR/"peptide_pattern_pairwise_enrichment.csv"
    if not cache_valid(enrichfile,["Pattern_ID","Pre_Library","Post_Library","Log_Enrichment"]):
        d=pd.read_csv(freqfile);rows=[]
        for a,b in pairs:
            for pid,pat in PEPTIDE_PATTERNS.items():
                x=d[(d.Sample==a)&(d.Pattern_ID==pid)];y=d[(d.Sample==b)&(d.Pattern_ID==pid)]
                if x.empty or y.empty:continue
                px=(float(x.iloc[0].Matching_Reads)+PSEUDOCOUNT)/(float(x.iloc[0].Total_Filtered_Reads)+PSEUDOCOUNT)
                py=(float(y.iloc[0].Matching_Reads)+PSEUDOCOUNT)/(float(y.iloc[0].Total_Filtered_Reads)+PSEUDOCOUNT)
                le=float(np.log(py)-np.log(px))
                rows.append({"Pattern_ID":pid,"Pattern":pat,"Pre_Library":a,"Post_Library":b,
                    "Pre_Frequency":px,"Post_Frequency":py,"Log_Enrichment":le,"Enrichment_Fold":np.exp(le)})
        save_csv(pd.DataFrame(rows),enrichfile)

def plot_patterns():
    p=OUTPUT_DIR/"peptide_pattern_frequency.csv"
    if not p.exists():return
    d=pd.read_csv(p);order=[x for x in LIBRARY_ORDER if x in set(d.Sample)]
    metrics=[]
    if PATTERN_PLOT_METRIC in ("percent","both"):metrics.append(("Percent_Reads","Matching reads (%)"))
    if PATTERN_PLOT_METRIC in ("log_percent","both"):metrics.append(("Log10_Percent_Reads","log10(percent of reads)"))
    for metric,ylabel in metrics:
        fig,ax=plt.subplots(figsize=(max(8,len(order)*1.15),5))
        for pid,s in d.groupby("Pattern_ID"):
            s=s.set_index("Sample").reindex(order).reset_index()
            pat=s.Pattern.dropna().iloc[0] if s.Pattern.notna().any() else pid
            ax.plot(s.Sample,s[metric],marker="o",lw=2,label=f"{pid}: {pat}")
        ax.set(xlabel="Library",ylabel=ylabel,title=f"Peptide pattern abundance: {metric}")
        ax.legend(frameon=False,fontsize=8);ax.tick_params(axis="x",rotation=35);ax.grid(axis="y",alpha=.2)
        fig.tight_layout();save_figure(fig, OUTPUT_DIR/f"peptide_patterns_{metric}.png",dpi=300);plt.close(fig)
    e=OUTPUT_DIR/"peptide_pattern_pairwise_enrichment.csv"
    if e.exists():
        x=pd.read_csv(e)
        if not x.empty:
            x["Comparison"]=x.Pre_Library.astype(str)+" → "+x.Post_Library.astype(str)
            order2=[f"{a} → {b}" for a,b in COMPARISONS]
            fig,ax=plt.subplots(figsize=(max(8,len(order2)*1.1),5))
            for pid,s in x.groupby("Pattern_ID"):
                s=s.set_index("Comparison").reindex(order2).reset_index()
                pat=s.Pattern.dropna().iloc[0] if s.Pattern.notna().any() else pid
                ax.plot(s.Comparison,s.Log_Enrichment,marker="o",lw=2,label=f"{pid}: {pat}")
            ax.axhline(0,color="black",lw=.8);ax.set(xlabel="Pre → post",ylabel="ln enrichment",title="Pattern-level enrichment")
            ax.legend(frameon=False,fontsize=8);ax.tick_params(axis="x",rotation=35);fig.tight_layout()
            save_figure(fig, OUTPUT_DIR/"peptide_patterns_pairwise_enrichment.png",dpi=300);plt.close(fig)

# ============================== TITER ======================================
def add_titer(df):
    if TITER_FILE is None:return df
    t=pd.read_csv(TITER_FILE)
    if "Sample" not in t or TITER_VALUE_COLUMN not in t:raise ValueError("Titer CSV needs Sample and Titer columns.")
    x=df.merge(t[["Sample",TITER_VALUE_COLUMN]],on="Sample",how="left").rename(columns={TITER_VALUE_COLUMN:"Functional_Titer"})
    x["Titer_per_Filtered_Read"]=x.Functional_Titer/x.Number_of_Filtered_Reads.replace(0,np.nan)
    return x

# ================================= MAIN =====================================
def main():
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    mode=RUN_MODE.lower().strip()
    if mode not in ("full","plot_only"):raise ValueError("RUN_MODE must be full or plot_only")
    available=[]
    for lib in LIBRARY_ORDER:
        try:find_input(lib);available.append(lib)
        except FileNotFoundError:log(f"[SKIP] No count table: {lib}")
    pairs=get_pairs(available)
    paths=[]

    if mode=="full":
        if not available:raise FileNotFoundError("No peptide count tables found.")
        dp=OUTPUT_DIR/"library_diversity_summary.csv"
        if cache_valid(dp,["Sample","Number_of_Filtered_Reads","Number_of_Variants","Effective_Number_of_Variants"]):
            div=pd.read_csv(dp)
        else:
            rows=[]
            for lib in available:
                d=load_peptides(lib);rows.append(diversity_metrics(d,lib));del d;gc.collect()
            div=add_titer(pd.DataFrame(rows));save_csv(div,dp)
            if len(div)<1_048_576:div.to_excel(OUTPUT_DIR/"library_diversity_summary.xlsx",index=False)
        fp=OUTPUT_DIR/"family_diversity_summary.csv"
        if cache_valid(fp,["Sample","Family","Family_Read_Fraction"]):
            fam=pd.read_csv(fp)
        else:
            fam,overall=family_tables(available);save_csv(fam,fp)
            save_csv(overall,OUTPUT_DIR/"family_composition_diversity_summary.csv")
        rp=OUTPUT_DIR/"rarefaction_curves.csv"
        if cache_valid(rp,["Sample","Read_Depth","Expected_Observed_Variants"]):rare=pd.read_csv(rp)
        else:rare=rarefaction(available);save_csv(rare,rp)
        sp=OUTPUT_DIR/"between_library_similarity.csv"
        if cache_valid(sp,["Library_A","Library_B","Jaccard_Similarity"]):sim=pd.read_csv(sp)
        else:sim=similarities(available);save_csv(sim,sp)
        family_enrichment(fam,pairs)
        paths=run_pairs(pairs)
        calculate_patterns(available,pairs)
    else:
        log("[PLOT-ONLY] No metrics will be recalculated.")
        def read_saved(name):
            p=OUTPUT_DIR/name
            return pd.read_csv(p) if p.exists() else pd.DataFrame()
        div=read_saved("library_diversity_summary.csv")
        fam=read_saved("family_diversity_summary.csv")
        rare=read_saved("rarefaction_curves.csv")
        sim=read_saved("between_library_similarity.csv")
        paths=[pair_path(a,b) for a,b in pairs if pair_path(a,b).exists()]

    libs=PLOT_LIBRARIES if PLOT_LIBRARIES is not None else available
    libs=[x for x in libs if x in available];colors=get_colors(libs)
    divp=div[div.Sample.isin(libs)] if not div.empty else div
    famp=fam[fam.Sample.isin(libs)] if not fam.empty else fam
    rarep=rare[rare.Sample.isin(libs)] if not rare.empty else rare
    if MAKE_DIVERSITY_PLOTS:plot_diversity(divp,colors)
    if MAKE_FAMILY_DIVERSITY_PLOTS:plot_family_heatmaps(famp,libs)
    if MAKE_FAMILY_ENRICHMENT_PLOT:plot_family_enrichment(pairs)
    if MAKE_RAREFACTION_PLOT:plot_rarefaction(rarep,colors)
    if MAKE_BETWEEN_LIBRARY_SIMILARITY:plot_similarity(sim,libs)
    if MAKE_BUBBLE_PLOT:
        bp=PLOT_COMPARISONS if PLOT_COMPARISONS is not None else pairs
        bp=[(a,b) for a,b in bp if pair_path(a,b).exists()]
        plot_bubbles(bp, colors)
    if MAKE_SEQUENCE_LOGOS:logos(paths)
    if MAKE_PATTERN_PLOTS:plot_patterns()
    log("="*70);log("[SUCCESS] Completed.");log(f"[OUTPUT] {OUTPUT_DIR}")
    if mode=="plot_only":log("[NOTE] No diversity/enrichment/pattern calculations were rerun.")
    log("="*70)

if __name__=="__main__":
    try:main()
    except Exception:
        import traceback;traceback.print_exc();raise
