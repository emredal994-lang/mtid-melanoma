#!/usr/bin/env python3
"""
Generate Streamlined Publication-Grade Supplementary Figures S1 and S2
(.png at 300 DPI + .svg) for the Cutaneous Melanoma Immune-Silence (MITC) Manuscript.

Streamlined 2-Figure Supplement:
  - Supplementary Figure S1 (figS1_cohort_qc_and_ici_validation):
      A. Pretrained CONCH Pathology Quality Control & Prompt-Sensitivity Audit
      B. Global Sample-Median Offset Purging Across 14,070 Genes (TCGA & CPTAC-CM)
      C. Unified 20-Gene Per-Trial Immunotherapy Forest Plot (5/5 OS, 2/2 audited PFS)
      D. All Pre-Treatment ICI Patients Kaplan-Meier Audited PFS (n = 156) & OS (n = 304)
  - Supplementary Figure S2 (figS2_mechanism_pancancer_and_utility):
      A. Single-Cell Lineage Specificity Across 8 Cell Types (GSE115978, 21 genes)
      B. Five-State CD8+ T-Cell Decomposition: Unprimed vs. Exhausted (GSE120575)
      C. Pan-Cancer Specificity Across 31 TCGA Cancers (30 Solid Tumors + AML; 10,239 Tumors)
      D. Exploratory Uno IPCW Decision Curve Analysis (12-Mo Audited ICI PFS, n = 78)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "axes.labelweight": "bold",
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "savefig.dpi": 300,
    "svg.fonttype": "none",
})

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data"
FIG_IN = DATA / "figure_inputs"

# Colorblind-safe Nature Clinical Oncology palette
COL_MITC = "#C0392B"
COL_HOT  = "#1B7F79"
COL_CRYP = "#D9822B"
COL_COLD = "#5D6D7E"
COL_BLUE = "#1F618D"
COL_PURP = "#7D3C98"
COL_GRAY = "#95A5A6"


def save_pair(fig, stem: str):
    png_p = ASSETS / f"{stem}.png"
    svg_p = ASSETS / f"{stem}.svg"
    fig.savefig(png_p, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {png_p.name} ({png_p.stat().st_size:,} B) & {svg_p.name}")


# Load verified disk files
w2 = json.loads((FIG_IN / "multiomic_convergence_results.json").read_text())
ext_w3 = json.loads((FIG_IN / "external_bulk_and_longitudinal_ici.json").read_text())
ici_df = pd.read_csv(DATA / "ici_5cohorts_N305_unified_full20_benchmarks.csv")
r3 = json.loads((FIG_IN / "purity_dnam_competing_risks_results.json").read_text())
r4 = json.loads((FIG_IN / "normalization_and_qc_verification.json").read_text())
w4_01 = json.loads((FIG_IN / "01_archival_dnam_and_grounding.json").read_text())
w4_02 = json.loads((FIG_IN / "02_ici_ipcw_firth_geo_decomp.json").read_text())
w4_03 = json.loads((FIG_IN / "03_complement_spatial_scrna_chain.json").read_text())
clean_pfs = json.loads((FIG_IN / "clean_pfs_and_revision_audit.json").read_text())
sc_mean = pd.read_csv(DATA / "gse115978_gene_by_celltype_mean_matrix.csv").set_index("gene")
tcga31 = pd.read_csv(DATA / "tcga_33cancer_two_axis_atlas.csv")


# ==============================================================================
# SUPPLEMENTARY FIGURE S1: Cohort QC, Normalization, and Five-Trial ICI Validation
# ==============================================================================
print("[Supp Fig S1] Building Supplementary Figure S1...")
fig = plt.figure(figsize=(15.8, 11.4))
fig.suptitle("Pathology QC, Expression Normalization, and ICI Validation", fontsize=12.6, fontweight="bold", y=0.978)

axA  = fig.add_axes([0.195, 0.595, 0.275, 0.315])
axB  = fig.add_axes([0.590, 0.595, 0.370, 0.315])
axC  = fig.add_axes([0.165, 0.088, 0.240, 0.390])
axD1 = fig.add_axes([0.565, 0.328, 0.395, 0.155])
axD2 = fig.add_axes([0.565, 0.088, 0.395, 0.155])

# Panel A: Pretrained Fixed-Weight CONCH Pathology QC & Prompt-Sensitivity Audit
pa_dx = r3["conch_prompt_ablation"]["cohorts"]["TCGA_DX"]
bcr = r4["conch_vs_bcr"]
qc_labels = [
    "Diagnostic TCGA: CONCH vs. CYT RNA",
    "Frozen TCGA: CONCH vs. CYT RNA",
    "CPTAC-CM: CONCH vs. CYT RNA",
    "Diagnostic TCGA: CONCH vs. DNAm leuk.",
    "Diagnostic TCGA: Clean prompt vs. DNAm",
    "Diagnostic TCGA: Clean vs. locked prompt",
    "Frozen TCGA: CONCH vs. path. % lym.",
    "Diagnostic TCGA: CONCH vs. path. % lym.",
]
qc_vals = [
    0.398,
    0.372,
    0.367,
    0.325,
    pa_dx["revised_clean"]["rho_dnam_leuk"],
    pa_dx["revised_clean"]["spearman_rho_vs_locked"],
    bcr["TS"]["S_TIL_HE_vs_BCR_percent_lymphocyte_infiltration"]["rho"],
    bcr["DX"]["S_TIL_HE_vs_BCR_percent_lymphocyte_infiltration"]["rho"],
]
qc_cols = [COL_BLUE, COL_CRYP, COL_MITC, COL_HOT, COL_HOT, COL_PURP, COL_COLD, COL_COLD]
y_qc = np.arange(len(qc_labels))[::-1]
axA.barh(y_qc, qc_vals, color=qc_cols, height=0.62, alpha=0.88, edgecolor="white")
for y, v, c in zip(y_qc, qc_vals, qc_cols):
    axA.text(v + 0.015, y, f"rho = {v:.3f}", va="center", ha="left", fontsize=6.9, fontweight="bold", color=c)
axA.set_yticks(y_qc)
axA.set_yticklabels(qc_labels, fontsize=6.9)
axA.set_xlim(0, 0.80)
axA.set_xlabel("Spearman rank correlation (rho)")
axA.set_title("A. Pathology Model QC & Prompt Sensitivity", loc="left", pad=8)
axA.text(0.78, 0.25,
         f"Prompt ablation (TIL-high MV HR):\n"
         f"Locked 4+4: HR = 2.56 (P = 0.013)\n"
         f"Clean 4+4: HR = {pa_dx['revised_clean']['dx_tilhigh_mv_mitc_hr']:.2f} (P = {pa_dx['revised_clean']['dx_tilhigh_mv_mitc_p']:.3f})\n"
         f"Concise 3+3: rho_DNAm = {pa_dx['revised_concise']['rho_dnam_leuk']:.3f} (drift)",
         ha="right", va="bottom", fontsize=6.25, color="#1B2631",
         bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BDC3C7", alpha=0.94))
axA.grid(axis="x", alpha=0.22, ls=":")

# Panel B: Sample-Median Normalization Offset Audit across 14,070 Common Genes
noa = w2["normalization_offset_audit"]
quads_n = ["Concordant_Hot", "MITC", "Cryptic_Hot", "Concordant_Cold"]
q_short = ["Hot", "MITC", "Cryptic", "Cold"]
dx_meds = [noa["tcga_dx_mean_sample_median"][q] for q in quads_n]
cp_meds = [noa["cptac_cm_mean_sample_median"][q] for q in quads_n]
dx_rel = [v - noa["tcga_dx_mean_sample_median"]["Concordant_Cold"] for v in dx_meds]
cp_rel = [v - noa["cptac_cm_mean_sample_median"]["Concordant_Cold"] for v in cp_meds]
x_n = np.arange(4)
w_bar = 0.34
axB.bar(x_n - w_bar/2, dx_rel, width=w_bar, color=COL_BLUE, alpha=0.88, label="Diagnostic TCGA-SKCM (vs. Cold)")
axB.bar(x_n + w_bar/2, cp_rel, width=w_bar, color=COL_MITC, alpha=0.88, label="CPTAC-CM (vs. Cold)")
axB.axhline(0, color="#2C3E50", lw=0.9)
for i, (dv, cv) in enumerate(zip(dx_rel, cp_rel)):
    axB.text(i - w_bar/2, dv + 0.015, f"{dv:+.2f}", ha="center", va="bottom", fontsize=6.9, color=COL_BLUE, fontweight="bold")
    axB.text(i + w_bar/2, cv + 0.015, f"{cv:+.2f}", ha="center", va="bottom", fontsize=6.9, color=COL_MITC, fontweight="bold")
axB.set_xticks(x_n)
axB.set_xticklabels(q_short, fontsize=8.1, fontweight="bold")
axB.set_ylim(-0.08, 0.74)
axB.set_ylabel("Sample median shift vs. Cold (log2 units)")
axB.set_title("B. Removing Global Expression Baseline Shifts (14,070 Genes)", loc="left", pad=8)
axB.text(0.98, 0.96,
         f"CPTAC MITC - Cold offset: +{noa['cptac_mitc_minus_cold_median_offset']:.3f} log2\n"
         f"Raw MITC-specific genes: {noa['agent1_raw_mitc_specific_dx_cp_count']:,}\n"
         f"Offset artifacts purged: {noa['raw_eliminated_as_offset_artifact']:,}\n"
         f"Centered hits (incl. 1,096 new): {noa['sample_centered_4way_mitc_specific_count']:,}",
         transform=axB.transAxes, ha="right", va="top", fontsize=6.85, color="#1B2631",
         bbox=dict(boxstyle="round,pad=0.24", fc="#FEF9E7", ec=COL_CRYP, lw=0.85))
axB.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=6.8)
axB.grid(axis="y", alpha=0.22, ls=":")

# Panel C: Per-Cohort Pre-Treatment Melanoma ICI Forest Plot (5-Trial OS, Audited 2-Trial PFS)
p2a = ext_w3["part2A_full_transcriptome_5cohort_ici"]
pcf = p2a["per_cohort_Full20_adjCD8"]
ici_all_os = p2a["pooled_5cohort_models"]["TwoAxis_Full20"]["all_adj_cd8cd3"]["os"]
ici_all_orr = p2a["pooled_5cohort_models"]["TwoAxis_Full20"]["all_adj_cd8cd3"]["orr"]
va_w4 = w4_02["upgrade3_pd1_specificity_subgroups_and_ph"]["regimen_and_sensitivity"]["Anti_CTLA4_Mono_VanAllen"]["All"]["OS"]
va_os_rec = {"HR": va_w4["cd8adj_HR"], "ci_lo": va_w4["cd8adj_CI"][0], "ci_hi": va_w4["cd8adj_CI"][1], "p": va_w4["cd8adj_p"]}

cp_liu = clean_pfs["clean_pfs_per_trial"]["Liu_2019"]
cp_va  = clean_pfs["clean_pfs_per_trial"]["VanAllen_2015"]
cp_all = clean_pfs["clean_pfs_all_n156"]["cox_cd8adj"]
liu_pfs_rec = {"HR": cp_liu["hr"], "ci_lo": cp_liu["ci_lo"], "ci_hi": cp_liu["ci_hi"], "p": cp_liu["p"]}
va_pfs_rec  = {"HR": cp_va["hr"],  "ci_lo": cp_va["ci_lo"],  "ci_hi": cp_va["ci_hi"],  "p": cp_va["p"]}
pool_pfs_rec = {"HR": cp_all["hr"], "ci_lo": cp_all["ci_lo"], "ci_hi": cp_all["ci_hi"], "p": cp_all["p"]}

f_rows = [
    ("Liu 2019 OS (n=116, 59d)",       pcf["Liu_2019"]["os"],       COL_BLUE, False),
    ("Gide 2019 OS (n=73, 29d)",       pcf["Gide_2019"]["os"],      COL_BLUE, False),
    ("Riaz 2017 OS (n=51, 34d)",       pcf["Riaz_2017"]["os"],      COL_BLUE, False),
    ("Van Allen 2015 OS (n=40, 27d)",  va_os_rec,                   COL_BLUE, False),
    ("Hugo 2016 OS (n=24, 11d)",       pcf["Hugo_2016"]["os"],      COL_BLUE, False),
    ("Pooled 5-Trial OS (N=304)",      ici_all_os,                  COL_MITC, True),
    ("Liu 2019 PFS (n=116, 82e)",      liu_pfs_rec,                 COL_HOT,  False),
    ("Van Allen 2015 PFS (n=40, 35e)", va_pfs_rec,                  COL_HOT,  False),
    ("Pooled 2-Trial PFS (N=156)*",    pool_pfs_rec,                COL_MITC, True),
]
y_fc = np.arange(len(f_rows))[::-1]
axC.axvline(1.0, ls="--", color="#2C3E50", lw=1.0)
axC.axhline(2.5, color="#2C3E50", ls=":", lw=0.9)
for y, (lbl, rec, col, is_p) in zip(y_fc, f_rows):
    hr, lo, hi, p = rec["HR"], rec["ci_lo"], rec["ci_hi"], rec["p"]
    axC.plot([lo, hi], [y, y], color=col, lw=2.1 if is_p else 1.4)
    axC.plot(hr, y, "D" if is_p else "o", markersize=6.8 if is_p else 5.0, color=col, markeredgecolor="white", markeredgewidth=0.6)
    ptxt = "P < 0.0001" if p < 1e-4 else f"P = {p:.4f}"
    axC.text(1.04, y, f"{hr:.2f} ({lo:.2f}-{hi:.2f})  {ptxt}", transform=axC.get_yaxis_transform(),
             va="center", ha="left", fontsize=6.9, fontweight="bold" if is_p else "normal",
             color=col if is_p else "#1B2631")
axC.set_xscale("log")
axC.set_xlim(0.55, 3.8)
axC.set_xticks([0.6, 1.0, 1.5, 2.0, 3.0])
axC.set_xticklabels(["0.6", "1.0", "1.5", "2.0", "3.0"])
axC.xaxis.set_minor_formatter(mticker.NullFormatter())
axC.set_yticks(y_fc)
axC.set_yticklabels([r[0] for r in f_rows], fontsize=7.2)
axC.set_xlabel("CD8A/CD3D-adjusted HR per SD (log scale)")
fig.text(axA.get_position().x0, axD1.get_position().y1 + 0.010, "C. Unified 20-Gene Per-Trial Concordance (5/5 OS, 2-Trial PFS)",
         fontsize=9.3, fontweight="bold", color="#1B2631", ha="left", va="bottom")
axC.text(0.0, -0.155, "*Gide 2019 PFS excluded (upstream cBioPortal PFS_STATUS = 1 - DCB).",
         transform=axC.transAxes, ha="left", va="top", fontsize=6.0, style="italic", color="#566573")
axC.grid(axis="x", alpha=0.22, ls=":")

# Panel D1 & D2: Twin Stacked All-Patient ICI KM Audited PFS (n = 156) & OS (n = 304)
ic_tps = [0, 6, 12, 24, 36]
def build_km_pair(df_in, tcol, ecol, scol="TwoAxis_Full20"):
    sub = df_in.dropna(subset=[tcol, ecol, scol]).copy()
    sub = sub[sub[tcol] > 0]
    med = sub[scol].median()
    lo_df = sub[sub[scol] < med]
    hi_df = sub[sub[scol] >= med]
    lr = logrank_test(lo_df[tcol], hi_df[tcol], lo_df[ecol], hi_df[ecol])
    out = {}
    for nm, gdf in [("Low", lo_df), ("High", hi_df)]:
        kmf = KaplanMeierFitter().fit(gdf[tcol], gdf[ecol])
        sf = kmf.survival_function_
        t_c = sf.index.values.astype(float)
        s_c = sf.iloc[:, 0].values.astype(float)
        med_m = float(kmf.median_survival_time_) if np.isfinite(kmf.median_survival_time_) else np.nan
        s12 = float(kmf.predict(12.0)) * 100.0
        rt = {str(tp): int((gdf[tcol] >= tp).sum()) for tp in ic_tps}
        out[nm] = {"n": len(gdf), "t_curve": t_c, "s_curve": s_c, "median_months": med_m, "s12_pct": s12, "risk_table": rt}
    return out, float(lr.p_value)

ici_pfs_clean = ici_df[ici_df["COHORT_STD"].isin(["Liu_2019", "VanAllen_2015"])].copy()
km_p_grp, km_p_lrp = build_km_pair(ici_pfs_clean, "PFS_MONTHS", "PFS_EVENT")
km_o_grp, km_o_lrp = build_km_pair(ici_df, "OS_MONTHS", "OS_EVENT")
g_lo_p, g_hi_p = km_p_grp["Low"], km_p_grp["High"]
g_lo_o, g_hi_o = km_o_grp["Low"], km_o_grp["High"]
sub_orr = ici_df.dropna(subset=["RESPONDER", "TwoAxis_Full20"])
med_orr = sub_orr["TwoAxis_Full20"].median()
orr_hi_pct = sub_orr[sub_orr["TwoAxis_Full20"] >= med_orr]["RESPONDER"].mean() * 100.0
orr_lo_pct = sub_orr[sub_orr["TwoAxis_Full20"] < med_orr]["RESPONDER"].mean() * 100.0

axD1.step(g_lo_p["t_curve"], g_lo_p["s_curve"] * 100, where="post", color=COL_HOT, lw=2.1,
          label=f"Two-Axis Low (n={g_lo_p['n']}, med {g_lo_p['median_months']:.1f} mo)")
axD1.step(g_hi_p["t_curve"], g_hi_p["s_curve"] * 100, where="post", color=COL_MITC, lw=2.1,
          label=f"Two-Axis High (n={g_hi_p['n']}, med {g_hi_p['median_months']:.1f} mo)")
axD1.set_xlim(0, 48); axD1.set_ylim(0, 105); axD1.set_xticks(ic_tps + [48])
axD1.set_ylabel("PFS (%)")
axD1.set_title("D. All Pre-Treatment ICI Patients (2-Trial PFS n = 156, OS n = 304)", loc="left", pad=8)
axD1.text(46.8, 95,
          f"12-mo PFS: {g_hi_p['s12_pct']:.1f}% vs. {g_lo_p['s12_pct']:.1f}% (P = {km_p_lrp:.4f})\n"
          f"ORR (n = {ici_all_orr['n']}): {orr_hi_pct:.1f}% vs. {orr_lo_pct:.1f}% (adj. OR = {ici_all_orr['OR']:.2f}, P = {ici_all_orr['p']:.4f})",
          ha="right", va="top", fontsize=6.4, color="#1B2631",
          bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=COL_MITC, alpha=0.94, lw=0.8))
axD1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=6.5)
axD1.grid(alpha=0.22, ls=":")
for idx_r, (rname, rcol, rdict) in enumerate([("Low", COL_HOT, g_lo_p["risk_table"]), ("High", COL_MITC, g_hi_p["risk_table"])]):
    yp = -0.22 - idx_r * 0.115
    axD1.text(-2.2, yp, rname, transform=axD1.get_xaxis_transform(), fontsize=6.5, fontweight="bold", color=rcol, ha="right", va="center")
    for tp in ic_tps:
        axD1.text(tp, yp, str(rdict[str(tp)]), transform=axD1.get_xaxis_transform(), fontsize=6.5, color="#2C3E50", ha="center", va="center")

axD2.step(g_lo_o["t_curve"], g_lo_o["s_curve"] * 100, where="post", color=COL_HOT, lw=2.1,
          label=f"Two-Axis Low (n={g_lo_o['n']}, med NR)")
axD2.step(g_hi_o["t_curve"], g_hi_o["s_curve"] * 100, where="post", color=COL_MITC, lw=2.1,
          label=f"Two-Axis High (n={g_hi_o['n']}, med {g_hi_o['median_months']:.1f} mo)")
axD2.set_xlim(0, 48); axD2.set_ylim(0, 105); axD2.set_xticks(ic_tps + [48])
axD2.set_xlabel("Time from checkpoint blockade initiation (months)")
axD2.set_ylabel("OS (%)")
os_ptxt = f"P = {km_o_lrp:.2e}" if km_o_lrp < 1e-4 else f"P = {km_o_lrp:.4f}"
axD2.text(46.8, 95,
          f"All-patient OS log-rank {os_ptxt}\n"
          f"CD8-adj. 5-trial HR = {ici_all_os['HR']:.2f} ({ici_all_os['ci_lo']:.2f}-{ici_all_os['ci_hi']:.2f}, P = {ici_all_os['p']:.2e})",
          ha="right", va="top", fontsize=6.4, fontweight="bold", color=COL_BLUE,
          bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=COL_BLUE, alpha=0.94, lw=0.8))
axD2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=6.5)
axD2.grid(alpha=0.22, ls=":")
for idx_r, (rname, rcol, rdict) in enumerate([("Low", COL_HOT, g_lo_o["risk_table"]), ("High", COL_MITC, g_hi_o["risk_table"])]):
    yp = -0.34 - idx_r * 0.120
    axD2.text(-2.2, yp, rname, transform=axD2.get_xaxis_transform(), fontsize=6.5, fontweight="bold", color=rcol, ha="right", va="center")
    for tp in ic_tps:
        axD2.text(tp, yp, str(rdict[str(tp)]), transform=axD2.get_xaxis_transform(), fontsize=6.5, color="#2C3E50", ha="center", va="center")

save_pair(fig, "figS1_cohort_qc_and_ici_validation")


# ==============================================================================
# SUPPLEMENTARY FIGURE S2: Single-Cell Mechanism, Pan-Cancer Scope & Utility
# ==============================================================================
print("[Supp Fig S2] Building Supplementary Figure S2...")
fig = plt.figure(figsize=(16.2, 11.2))
fig.suptitle("Single-Cell States, Pan-Cancer, and Exploratory Utility", fontsize=12.6, fontweight="bold", y=0.978)

axA = fig.add_axes([0.070, 0.575, 0.395, 0.335])
axB = fig.add_axes([0.555, 0.575, 0.405, 0.335])
axC = fig.add_axes([0.070, 0.125, 0.430, 0.320])
axD = fig.add_axes([0.575, 0.125, 0.385, 0.320])

# Panel A: Single-Cell Compartment Expression Heatmap (21 genes; GSE115978)
genes_hm = ["CFI", "C1QA", "C1QB", "C1QC", "P2RY6", "DOK2", "PTPRCAP", "RNF213",
            "NFKB2", "RELB", "TRIM25", "CASP7",
            "OSTC", "ELOVL6", "MTHFD2L", "HS6ST2", "SLC4A7", "SLC30A5", "SCD5", "CLDN7", "WTAP"]
cts = ["Endo.", "Macrophage", "T.CD8", "T.CD4", "B.cell", "NK", "CAF", "Mal"]
ct_labels = ["Endo", "Macro", "CD8 T", "CD4 T", "B cell", "NK", "CAF", "Malig"]
genes_avail = [g for g in genes_hm if g in sc_mean.index]
mat_raw = sc_mean.loc[genes_avail, cts].values.astype(float)
row_mu = mat_raw.mean(axis=1, keepdims=True)
row_sd = np.where(mat_raw.std(axis=1, keepdims=True) == 0, 1.0, mat_raw.std(axis=1, keepdims=True))
mat_z = (mat_raw - row_mu) / row_sd

im = axA.imshow(mat_z, aspect="auto", cmap="RdBu_r", vmin=-1.8, vmax=2.3)
axA.set_xticks(range(len(ct_labels)))
axA.set_xticklabels(ct_labels, fontsize=7.4, fontweight="bold", rotation=25, ha="right")
axA.set_yticks(range(len(genes_avail)))
axA.set_yticklabels([f"{g}*" if g == "SCD5" else g for g in genes_avail], fontsize=6.8, fontweight="bold")
axA.axhline(11.5, color="#1B2631", lw=1.4)
axA.axhline(19.5, color="#1B2631", ls="--", lw=1.0)
axA.axhline(0.5, color="#7F8C8D", ls=":", lw=0.8)
axA.axhline(5.5, color="#7F8C8D", ls=":", lw=0.8)
axA.axhline(7.5, color="#7F8C8D", ls=":", lw=0.8)
for i in range(len(genes_avail)):
    top_j = int(np.argmax(mat_raw[i]))
    axA.text(top_j, i, f"{mat_raw[i, top_j]:.1f}", ha="center", va="center",
             fontsize=5.7, fontweight="bold", color="white")
cbar = fig.colorbar(im, ax=axA, fraction=0.036, pad=0.02)
cbar.set_label("Row-scaled expression (z across cell types)", fontsize=7.1)
axA.set_title("A. Single-Cell Lineage Specificity (GSE115978, 21 Genes)", loc="left", pad=8)
axA.text(0.0, -0.175,
         "Peak cell-type mean log2(TPM/10+1); 7,186 cells (2,987 newly added).\n"
         "*SCD5 higher in lymphoid/endothelial cells (paired P = 3.3e-6).",
         transform=axA.transAxes, fontsize=6.05, style="italic", color="#566573", va="top")

# Panel B: 5-State CD8+ T-Cell Decomposition (GSE120575, 16,291 CD45+ cells)
st5_map = {
    r["metric"]: r
    for r in w4_03["analysis4_gse120575_stratification_and_audit"]["stratified_R_vs_NR"]
    if r["compartment"] == "CD8_State5_Pct" and r["stratum"] == "All_Biopsies"
}
order_st5 = [
    ("TCF7_Quiescent_Memory", "TCF7+\nQuiescent"),
    ("Unlicensed_MITC_like",  "Unprimed\nMITC-like"),
    ("Active_Cytolytic",      "Active\nCytolytic"),
    ("Exhausted",             "Exhausted\nHAVCR2+"),
    ("Other",                 "Other\nCD8+"),
]
x_s = np.arange(len(order_st5))
w_s = 0.35
r_pcts  = [st5_map[k]["bio_mean_R"] for k, _ in order_st5]
nr_pcts = [st5_map[k]["bio_mean_NR"] for k, _ in order_st5]
ps_st   = [st5_map[k]["bio_mwu_p"] for k, _ in order_st5]

axB.bar(x_s - w_s/2, r_pcts, width=w_s, color=COL_HOT, alpha=0.90, edgecolor="#1B2631", lw=0.7, label="ICI Responders (n = 17 biopsies)")
axB.bar(x_s + w_s/2, nr_pcts, width=w_s, color=COL_MITC, alpha=0.90, edgecolor="#1B2631", lw=0.7, label="ICI Non-responders (n = 31 biopsies)")
for i in range(len(order_st5)):
    axB.text(x_s[i] - w_s/2, r_pcts[i] + 1.0, f"{r_pcts[i]:.1f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=COL_HOT)
    axB.text(x_s[i] + w_s/2, nr_pcts[i] + 1.0, f"{nr_pcts[i]:.1f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=COL_MITC)
    pt = f"P={ps_st[i]:.4f}" if ps_st[i] < 0.01 else f"P={ps_st[i]:.3f}"
    top_y = max(r_pcts[i], nr_pcts[i]) + 5.5
    axB.text(x_s[i], top_y, pt, ha="center", va="bottom", fontsize=6.4, fontweight="bold" if ps_st[i] < 0.05 else "normal",
             color="#1B2631" if ps_st[i] < 0.05 else COL_GRAY)

axB.set_xticks(x_s)
axB.set_xticklabels([l for _, l in order_st5], fontsize=7.0, fontweight="bold")
axB.set_ylim(0, 68)
axB.set_ylabel("Mean CD8+ T-cell state proportion (%)")
axB.set_title("B. Five CD8+ T-Cell States (GSE120575, 48 Biopsies)", loc="left", pad=8)
axB.text(0.03, 0.965,
         "Within-biopsy silent vs. active CD8+ licensing loss: P = 1.75e-10 (47/48)\n"
         "Responders enrich TCF7+ (40.2% vs. 25.9%, P = 0.0085) & non-exhausted\n"
         "unprimed CD8+ (15.8% vs. 7.4%, P = 0.0008; lowest lic. score 4.85 vs. 8.78);\n"
         "Non-responders shift to HAVCR2+ exhausted (21.2% vs. 9.9%, P = 0.0177)",
         transform=axB.transAxes, va="top", ha="left", fontsize=5.65, color="#1B2631",
         bbox=dict(boxstyle="round,pad=0.20", fc="#FEF9E7", ec=COL_CRYP, lw=0.85))
axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.165), ncol=2, frameon=True, facecolor="white", edgecolor="#D5D8DC", fontsize=6.9)
axB.grid(axis="y", alpha=0.22, ls=":")

# Panel C: Pan-Cancer 31-Tumor TCGA Atlas (10,239 qualifying tumors)
t31 = tcga31.sort_values("partial_r_Axis1_CYTresid", ascending=True).reset_index(drop=True)
n_qual_tumors = int(t31["n_tumors"].sum()) if "n_tumors" in t31.columns else 10239
n_a2_neg = int(((t31["partial_r_Axis2_CYTresid"] < 0) & (t31["partial_fdr_Axis2_CYTresid"] < 0.05)).sum())
n_a2_pos = int(((t31["partial_r_Axis2_CYTresid"] > 0) & (t31["partial_fdr_Axis2_CYTresid"] < 0.05)).sum())

x_p = np.arange(len(t31))
w_p = 0.38
c_a1 = [COL_MITC if c == "SKCM" else ("#E74C3C" if fdr < 0.05 else "#E6B0AA")
        for c, fdr in zip(t31["cancer_type"], t31["partial_fdr_Axis1_CYTresid"])]
c_a2 = [COL_PURP if c == "SKCM" else (COL_BLUE if fdr < 0.05 else "#AED6F1")
        for c, fdr in zip(t31["cancer_type"], t31["partial_fdr_Axis2_CYTresid"])]

axC.axhline(0, color="#2C3E50", lw=0.9)
axC.bar(x_p - w_p/2, t31["partial_r_Axis1_CYTresid"].values, width=w_p, color=c_a1, edgecolor="none")
axC.bar(x_p + w_p/2, t31["partial_r_Axis2_CYTresid"].values, width=w_p, color=c_a2, edgecolor="none")
skcm_idx = int(t31.index[t31["cancer_type"] == "SKCM"][0])
skcm_r1 = float(t31.loc[skcm_idx, "partial_r_Axis1_CYTresid"])
skcm_r2 = float(t31.loc[skcm_idx, "partial_r_Axis2_CYTresid"])
axC.annotate(f"SKCM\nAxis 1 r = {skcm_r1:.3f}\nP = 3.4e-13", xy=(skcm_idx - w_p/2, skcm_r1),
             xytext=(skcm_idx - 2.6, -0.60),
             fontsize=6.3, fontweight="bold", color=COL_MITC,
             arrowprops=dict(arrowstyle="->", color=COL_MITC, lw=1.0),
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=COL_MITC, lw=0.8))

axC.set_xticks(x_p)
axC.set_xticklabels(t31["cancer_type"].values, rotation=60, ha="right", fontsize=6.2, fontweight="bold")
axC.set_ylim(-0.86, 0.42)
axC.set_ylabel("Partial r with CYT residual | CD8/CD3")
axC.set_title(f"C. Cross-Cancer Axis 1 Conservation vs. Contextual Axis 2 ({n_qual_tumors:,} Tumors)", loc="left", pad=8)
leg_c = [
    mpatches.Patch(color="#E74C3C", label="Axis 1 vs. CYT | CD8/CD3 (dark: FDR<0.05, 28/31)"),
    mpatches.Patch(color=COL_BLUE,  label=f"Axis 2 vs. CYT | CD8/CD3 ({n_a2_neg} neg., {n_a2_pos} pos. FDR<0.05)"),
    mpatches.Patch(color=COL_PURP,  label=f"SKCM Axis 2 bulk (r = {skcm_r2:.3f}, NS; ICI-specific)"),
]
axC.legend(handles=leg_c, loc="lower right", bbox_to_anchor=(0.992, 0.025), frameon=True, facecolor="white", framealpha=0.96, edgecolor="#D5D8DC", fontsize=5.75)
axC.grid(axis="y", alpha=0.2, ls=":")

# Panel D: Exploratory Uno IPCW 12-Month PFS Decision Curve in Clean T-cell-Infiltrated ICI (n = 78)
ipcw_c = clean_pfs["clean_pfs_ipcw_12m_th_n78"]
dca_c = ipcw_c["dca"]
pts_b = sorted(float(k) for k in dca_c.keys() if 0.15 <= float(k) <= 0.80)
nb_all_b  = [dca_c[f"{p:.2f}"]["nb_all"]  for p in pts_b]
nb_base_b = [dca_c[f"{p:.2f}"]["nb_base"] for p in pts_b]
nb_full_b = [dca_c[f"{p:.2f}"]["nb_full"] for p in pts_b]

axD.plot(pts_b, nb_all_b,  color=COL_GRAY, ls=":",  lw=1.3, label="Escalate all T-cell-rich patients")
axD.axhline(0, color="#2C3E50", ls="-", lw=0.9, label="Treat none (monotherapy all)")
axD.plot(pts_b, nb_base_b, color=COL_BLUE, ls="--", lw=1.8, marker="s", markersize=3.8, label="Baseline (CD8 + PD-L1 + GEP)")
axD.plot(pts_b, nb_full_b, color=COL_MITC, ls="-",  lw=2.3, marker="o", markersize=4.5, label="Baseline + Two-Axis 20-Gene")
axD.fill_between(pts_b, nb_base_b, nb_full_b, where=np.array(nb_full_b) >= np.array(nb_base_b), color=COL_MITC, alpha=0.14)
axD.set_xlim(0.14, 0.835); axD.set_ylim(-0.08, 0.60)
axD.set_xlabel("12-month progression risk threshold probability (pt)")
axD.set_ylabel("Uno IPCW clinical net benefit")
axD.set_title("D. Exploratory Decision Curve (T-Cell-Rich 2-Trial PFS, n = 78)", loc="left", pad=8)
dnb_mid = [dca_c[f"{p:.2f}"]["dnb"] for p in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]]
pk50 = dca_c["0.50"]
idi_p_str = "P < 0.002" if ipcw_c["idi_boot_p"] == 0 else f"P = {ipcw_c['idi_boot_p']:.3f}"
axD.text(0.975, 0.965,
         f"2-trial Uno IPCW 12-mo PFS (n = {ipcw_c['n']}, 500 boots):\n"
         f"AUROC: {ipcw_c['auc_base']:.3f} -> {ipcw_c['auc_full']:.3f} (dAUROC {ipcw_c['dauc']:+.3f}, P = {ipcw_c['dauc_boot_p']:.3f})\n"
         f"cNRI: {ipcw_c['cnri']:+.3f} (P = {ipcw_c['cnri_boot_p']:.3f}); IDI: {ipcw_c['idi']:+.3f} ({idi_p_str})\n"
         f"Exploratory dNB (pt 0.30-0.60): {min(dnb_mid):+.3f} to {max(dnb_mid):+.3f}\n"
         f"Peak pt=0.50: {pk50['dnb']:+.3f} (95% CI {pk50['dnb_ci'][0]:+.3f} to {pk50['dnb_ci'][1]:+.3f}; CIs cross 0)",
         transform=axD.transAxes, ha="right", va="top", fontsize=5.55, color="#1B2631",
         bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=COL_MITC, alpha=0.94, lw=0.85))
axD.legend(loc="upper center", bbox_to_anchor=(0.50, -0.185), ncol=2, frameon=True,
           facecolor="white", edgecolor="#D5D8DC", fontsize=6.25, columnspacing=1.0)
axD.grid(alpha=0.22, ls=":")

save_pair(fig, "figS2_mechanism_pancancer_and_utility")
print("[Streamlined Supp Figs S1-S2] GENERATED SUCCESSFULLY!")
