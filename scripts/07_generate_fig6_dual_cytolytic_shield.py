#!/usr/bin/env python3
"""
Generate Main Figure 6:
The Dual Cytolytic Shield -- Tumor-Autonomous Ubiquitin-Like Silencing and
Exocyst/ESCRT Membrane-Repair Armor in Histologically Infiltrated,
Cytolytically Silent (MITC) Melanoma.

Reads exclusively verified curated datasets from disk and exports matching
300-DPI PNG and vector SVG files to assets/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = str(ROOT / "data")
FIG_IN = str(ROOT / "data" / "figure_inputs")
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
OUT_PNG = str(ASSETS / "fig6_tumor_immunology_undiscovery.png")
OUT_SVG = str(ASSETS / "fig6_tumor_immunology_undiscovery.svg")

# Load verified data files
dx = pd.read_csv(os.path.join(FIG_IN, "fig5_dx_dual_shield.csv"), index_col=0)
sc_mal = pd.read_csv(os.path.join(FIG_IN, "gse115978_pure_malignant_dual_shield.csv"), index_col=0)
atlas17 = pd.read_csv(os.path.join(DATA, "dual_cytolytic_shield_17gene_atlas.csv"))
dp = pd.read_csv(os.path.join(FIG_IN, "fig5_riaz_paired_dual_shield.csv"), index_col=0)

# Global typography
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.3,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

# Colorblind-safe Okabe-Ito palette
C_MITC = "#C0392B"     # crimson
C_HOT  = "#1F78B4"     # deep steel blue
C_CRY  = "#E69F00"     # amber
C_COLD = "#7F8C8D"     # cool slate
C_L1   = "#7B2CBF"     # royal purple (Layer 1 Ub-like/Chromatin)
C_L2   = "#D95F02"     # burnt orange (Layer 2 ESCRT/Exocyst Armor)
C_DN   = "#0077B6"     # ocean blue (Synapse/Export collapse)
C_RESP = "#1B9E77"     # emerald teal (Responders)
C_NR   = "#C0392B"     # crimson (Non-responders)

fig = plt.figure(figsize=(17.6, 11.8), facecolor="white")

# Independent top and bottom gridspecs to guarantee clean whitespace everywhere
gs_top = gridspec.GridSpec(
    1, 3,
    width_ratios=[1.48, 0.94, 0.96],
    wspace=0.28,
    left=0.045, right=0.985, top=0.915, bottom=0.562
)
gs_bot = gridspec.GridSpec(
    1, 3,
    width_ratios=[1.18, 0.90, 1.12],
    wspace=0.40,
    left=0.088, right=0.985, top=0.438, bottom=0.060
)

fig.suptitle(
    "Tumor-Intrinsic Dual Cytolytic Shield in MITC Melanoma",
    fontsize=13.5, fontweight="bold", x=0.045, ha="left", y=0.968, color="#111111"
)

# =============================================================================
# PANEL A (Top-Left): Biology-First Mechanistic Schematic
# =============================================================================
axA = fig.add_subplot(gs_top[0, 0])
axA.set_xlim(0, 10)
axA.set_ylim(0, 10)
axA.axis("off")
axA.set_title("A. Two-Layer Tumor-Intrinsic Cytolytic Shield", loc="left", pad=8, fontsize=9.8)

# CTL container
ctl_box = FancyBboxPatch((0.15, 7.15), 9.7, 2.65, boxstyle="round,pad=0.16,rounding_size=0.32",
                         facecolor="#EEF5FB", edgecolor="#2C6EA4", linewidth=1.3)
axA.add_patch(ctl_box)
axA.text(0.42, 9.42, "Physically Infiltrated, Unarmed CD8+ T Cell (High H&E TIL)",
         fontsize=8.1, fontweight="bold", color="#1A4971")
axA.text(0.42, 8.84, "Exhaustion markers (PD-1, TIM-3, LAG-3, TOX) low  |  Perforin/granzyme killing stalled",
         fontsize=7.0, color="#2D5678")

# CTL docking badges
b_tcr = FancyBboxPatch((0.42, 7.36), 4.25, 1.10, boxstyle="round,pad=0.09,rounding_size=0.18",
                       facecolor="#FFFFFF", edgecolor="#2C6EA4", linewidth=0.95)
axA.add_patch(b_tcr)
axA.text(2.54, 7.91, "TCR + LFA-1 Synapse Docking\nFails to lock \u2192 T cells stay un-exhausted",
         ha="center", va="center", fontsize=6.9, color="#1A4971", fontweight="bold", linespacing=1.25)

b_prf = FancyBboxPatch((5.18, 7.36), 4.40, 1.10, boxstyle="round,pad=0.09,rounding_size=0.18",
                       facecolor="#FFFFFF", edgecolor="#C0392B", linewidth=0.95)
axA.add_patch(b_prf)
axA.text(7.38, 7.91, "Sub-Lethal Perforin / Granzyme Firing\nPores sealed before lethal granzyme entry",
         ha="center", va="center", fontsize=6.9, color="#96281B", fontweight="bold", linespacing=1.25)

# Plasma membrane lipid bilayer strip + clean centered pill
axA.plot([0.15, 9.85], [6.22, 6.22], color="#B85D19", linewidth=2.6, solid_capstyle="round", zorder=2)
axA.plot([0.15, 9.85], [6.04, 6.04], color="#E09F3E", linewidth=1.1, linestyle="--", zorder=2)
axA.text(5.00, 6.13, "MITC Melanoma Plasma Membrane & Lytic Synapse",
         ha="center", va="center", fontsize=6.8, fontweight="bold", color="#7F3F00", zorder=5,
         bbox=dict(boxstyle="round,pad=0.22", fc="#FFF8EE", ec="#C77826", lw=0.9))

# Tumor cell body
tum_box = FancyBboxPatch((0.15, 0.18), 9.7, 5.60, boxstyle="round,pad=0.16,rounding_size=0.32",
                         facecolor="#FDF7F5", edgecolor="#A93226", linewidth=1.3)
axA.add_patch(tum_box)

# Left arm bottom: Layer 1 (Antigen & Chromatin Silencing)
l1_box = FancyBboxPatch((0.40, 0.45), 4.35, 2.25, boxstyle="round,pad=0.11,rounding_size=0.22",
                        facecolor="#F4ECF8", edgecolor=C_L1, linewidth=1.2)
axA.add_patch(l1_box)
axA.text(2.57, 2.40, "Layer 1: Antigen & Chromatin Silencing (UP)",
         ha="center", va="center", fontsize=7.1, fontweight="bold", color="#4A148C")
axA.text(2.57, 1.66, "SUMOylation: UBA2, PIAS2\nNEDD8 / COP9: NAE1, COPS2, COPS5\nRetrovirus Silencing: SMARCAD1",
         ha="center", va="center", fontsize=6.65, color="#222222", linespacing=1.30)
axA.text(2.57, 0.72, "Nongenetic (no DNA amplification); r = 0.76 with Layer 2",
         ha="center", va="center", fontsize=6.25, style="italic", color="#5B2C6F")

# Left arm top: Antigen Export & Synapse Loss
dn_box = FancyBboxPatch((0.40, 3.45), 4.35, 2.02, boxstyle="round,pad=0.11,rounding_size=0.22",
                        facecolor="#EBF5FB", edgecolor=C_DN, linewidth=1.2)
axA.add_patch(dn_box)
axA.text(2.57, 5.18, "Antigen Export & Synapse Loss (DOWN)",
         ha="center", va="center", fontsize=7.1, fontweight="bold", color="#004E7C")
axA.text(2.57, 4.44, "MHC-I Peptide Editors: TAPBP, TAPBPL (methylated)\nMHC-I Switch & Anchor: NLRC5, ICAM1\nInnate Export & Folding: RNF213, FBXO6",
         ha="center", va="center", fontsize=6.5, color="#222222", linespacing=1.28)
axA.text(2.57, 3.70, "Lost in 8-12/12 spatial slides & melanoma cells",
         ha="center", va="center", fontsize=6.35, style="italic", color="#005F8C")

# Right arm top: Layer 2 (Perforin-Pore Membrane Repair)
l2_box = FancyBboxPatch((5.18, 2.02), 4.40, 3.45, boxstyle="round,pad=0.11,rounding_size=0.22",
                        facecolor="#FEF3E8", edgecolor=C_L2, linewidth=1.2)
axA.add_patch(l2_box)
axA.text(7.38, 5.18, "Layer 2: Perforin-Pore Membrane Repair (UP)",
         ha="center", va="center", fontsize=7.1, fontweight="bold", color="#A04000")
axA.text(7.38, 4.16, "Exocyst Patching: EXOC1\nESCRT-II / ALIX Sealing: VPS36, PDCD6IP\nVesicle Recycling: RAB11A (enriched around T cells)\nGranule-Release Block: PIBF1",
         ha="center", va="center", fontsize=6.55, color="#222222", linespacing=1.34)
axA.text(7.38, 2.66, "Unadjusted T-Cell-Rich ICI Resistance:\nResponse 55.3% \u2192 38.2% (AUROC 0.625, P = 0.0078)\n(Attenuates after endo/CAF/CD8 adj., OR 1.34)",
         ha="center", va="center", fontsize=6.15, fontweight="bold", color="#873600", linespacing=1.26)

# Bottom right callout: Co-activation bridge
br_box = FancyBboxPatch((5.18, 0.45), 4.40, 1.22, boxstyle="round,pad=0.09,rounding_size=0.20",
                        facecolor="#FFF9E6", edgecolor="#B7950B", linewidth=1.0)
axA.add_patch(br_box)
axA.text(7.38, 1.06, "Co-Activated Inside the Same Melanoma Cells\nTCGA r = 0.76  |  CPTAC r = 0.83  |  Single-Cell r = 0.29\n(Confirmed in 2,018 pure melanoma cells)",
         ha="center", va="center", fontsize=6.4, color="#6E5500", linespacing=1.26)

# Arrows
axA.annotate("", xy=(2.57, 3.42), xytext=(2.57, 2.74),
             arrowprops=dict(arrowstyle="-|>", color=C_L1, lw=1.6, mutation_scale=11))
axA.text(2.72, 3.08, "represses", fontsize=6.6, color=C_L1, fontweight="bold", va="center")

axA.annotate("", xy=(1.35, 7.34), xytext=(1.35, 5.52),
             arrowprops=dict(arrowstyle="-|>", color=C_DN, lw=1.45, ls="--", mutation_scale=11), zorder=3)
axA.text(1.52, 6.72, "weak synapse", fontsize=6.5, color=C_DN, fontweight="bold", va="center")

axA.annotate("", xy=(8.65, 7.34), xytext=(8.65, 5.52),
             arrowprops=dict(arrowstyle="-|>", color=C_L2, lw=1.6, mutation_scale=11), zorder=3)
axA.text(8.48, 6.72, "seals pores", fontsize=6.5, color=C_L2, fontweight="bold", va="center", ha="right")

axA.annotate("", xy=(5.15, 2.48), xytext=(4.78, 1.98),
             arrowprops=dict(arrowstyle="<->", color="#7F6000", lw=1.4, mutation_scale=10))

# =============================================================================
# PANEL B (Top-Middle): TCGA-DX Layer 1 vs Layer 2 Co-Activation
# =============================================================================
axB = fig.add_subplot(gs_top[0, 1])
q_labels = {"Concordant_Hot": "Concordant Hot (n=78)", "Cryptic_Hot": "Cryptic Hot (n=41)",
            "Concordant_Cold": "Concordant Cold (n=77)", "MITC": "MITC (n=41)"}
q_colors = {"Concordant_Hot": C_HOT, "Cryptic_Hot": C_CRY, "Concordant_Cold": C_COLD, "MITC": C_MITC}
q_markers = {"Concordant_Hot": "o", "Cryptic_Hot": "^", "Concordant_Cold": "s", "MITC": "D"}

for q in ["Concordant_Cold", "Cryptic_Hot", "Concordant_Hot", "MITC"]:
    sub = dx[dx["MTID_QUAD"] == q]
    sz = 34 if q == "MITC" else 22
    alp = 0.90 if q == "MITC" else 0.58
    ec = "#222222" if q == "MITC" else "white"
    lw = 0.5 if q == "MITC" else 0.3
    axB.scatter(sub["L1_UbLike_Chromatin_UP"], sub["L2_ESCRT_Exocyst_Armor_UP"],
                c=q_colors[q], marker=q_markers[q], s=sz, alpha=alp,
                edgecolors=ec, linewidths=lw, label=q_labels[q], zorder=4 if q == "MITC" else 2)

x_all = dx["L1_UbLike_Chromatin_UP"].values
y_all = dx["L2_ESCRT_Exocyst_Armor_UP"].values
slope, intercept = np.polyfit(x_all, y_all, 1)
xx = np.linspace(x_all.min() - 0.1, x_all.max() + 0.1, 100)
axB.plot(xx, slope * xx + intercept, color="#222222", lw=1.3, ls="--", zorder=5)
axB.axhline(0, color="#CCCCCC", lw=0.7, ls=":")
axB.axvline(0, color="#CCCCCC", lw=0.7, ls=":")
axB.text(0.04, 0.96, "TCGA melanoma (n = 237):\nr = 0.765 (P < 1e-45)\nPurity+leuk.-adj. r = 0.762",
         transform=axB.transAxes, ha="left", va="top", fontsize=7.1,
         bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92))
axB.set_xlabel("Layer 1: Antigen & chromatin silencing (z-score)")
axB.set_ylabel("Layer 2: Perforin-pore membrane repair (z-score)")
axB.set_title("B. Co-Activation of Both Shield Layers", loc="left", pad=8)
axB.spines["top"].set_visible(False)
axB.spines["right"].set_visible(False)
axB.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor="#DDDDDD", fontsize=6.7, handletextpad=0.3)

# =============================================================================
# PANEL C (Top-Right): Selection in Pure Melanoma Cells (GSE115978)
# =============================================================================
axC = fig.add_subplot(gs_top[0, 2])
naive_v = sc_mal.loc[sc_mal["treatment.group"] == "treatment.naive", "Dual_Polar"].values
post_v  = sc_mal.loc[sc_mal["treatment.group"] == "post.treatment", "Dual_Polar"].values

vp = axC.violinplot([naive_v, post_v], positions=[0, 1], widths=0.58,
                    showmeans=False, showmedians=False, showextrema=False)
for body, col in zip(vp["bodies"], [C_HOT, C_MITC]):
    body.set_facecolor(col)
    body.set_alpha(0.26)
    body.set_edgecolor(col)
    body.set_linewidth(1.1)

bp = axC.boxplot([naive_v, post_v], positions=[0, 1], widths=0.18, patch_artist=True,
                 showfliers=False,
                 medianprops=dict(color="white", lw=1.6),
                 whiskerprops=dict(color="#444444", lw=1.0),
                 capprops=dict(color="#444444", lw=1.0))
for patch, col in zip(bp["boxes"], [C_HOT, C_MITC]):
    patch.set_facecolor(col)
    patch.set_alpha(0.85)
    patch.set_edgecolor("#222222")

pb = sc_mal.groupby(["samples", "treatment.group"])["Dual_Polar"].agg(["mean", "count"]).reset_index()
pb = pb[pb["count"] >= 10]
rng = np.random.default_rng(42)
for grp, xpos, col in [("treatment.naive", 0, "#0F4C81"), ("post.treatment", 1, "#7B1113")]:
    vals = pb.loc[pb["treatment.group"] == grp, "mean"].values
    jit = rng.uniform(-0.14, 0.14, size=len(vals))
    axC.scatter(xpos + jit, vals, s=36, c="white", edgecolors=col, linewidths=1.3, zorder=6)

axC.axhline(0, color="#CCCCCC", lw=0.7, ls=":")
axC.set_xticks([0, 1])
axC.set_xticklabels(["Treatment-Naive\n(1,193 cells; 12 tumors)", "Post-ICI Resistant\n(825 cells; 8 tumors)"])
axC.set_ylabel("Dual Cytolytic Shield score (z-score)")
axC.set_title("C. Selection in Pure Melanoma Cells (GSE115978)", loc="left", pad=8)
ymax = max(np.percentile(naive_v, 99.5), np.percentile(post_v, 99.5))
ymin = min(np.percentile(naive_v, 0.5), np.percentile(post_v, 0.5))
axC.set_xlim(-0.58, 1.58)
axC.set_ylim(ymin - 0.65, ymax + 1.90)
axC.plot([0, 0, 1, 1], [ymax + 0.35, ymax + 0.55, ymax + 0.55, ymax + 0.35], color="#222222", lw=1.0)
axC.text(0.5, ymax + 0.65, "Post-ICI vs. Naive (Dual_Polar): MW P = 1.95e-64 (Welch P = 3.9e-69)\nTumors (>=10 cells, n=20): AUROC 0.792 (P=0.031; all 23: P=0.077; std. Pol_17g P=0.032)",
         ha="center", va="bottom", fontsize=5.45, fontweight="bold", color="#111111")
axC.text(0.03, 0.03, "Pure cancer cells (zero immune RNA)\nLayer 1 vs. Layer 2 within cells:\nr = 0.294 (P = 1.81e-41; 13g DD r = 0.223)",
         transform=axC.transAxes, ha="left", va="bottom", fontsize=6.4,
         bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.93))
axC.spines["top"].set_visible(False)
axC.spines["right"].set_visible(False)

# =============================================================================
# PANEL D (Bottom-Left): 17-Gene Cross-Modal Biological Atlas
# =============================================================================
axD = fig.add_subplot(gs_bot[0, 0])
genes = atlas17["gene"].tolist()
raw_mat = np.zeros((len(genes), 5))
col_mat = np.zeros((len(genes), 5))

for i, row in atlas17.iterrows():
    v1, v2, v3, v4, v5 = row["dx_adj_mh"], row["dx_adj_mc"], row["sp_spot"], row["sc_t"], row["riaz_on_auc"]
    raw_mat[i] = [v1, v2, v3, v4, v5]
    col_mat[i] = [
        np.clip(v1, -4.5, 4.5),
        np.clip(v2, -4.5, 4.5),
        np.clip(v3, -4.5, 4.5),
        np.clip(v4 / 2.2, -4.5, 4.5),
        np.clip((v5 - 0.50) * 11.0, -4.5, 4.5)
    ]

im = axD.imshow(col_mat, cmap="RdBu_r", vmin=-4.5, vmax=4.5, aspect="auto")
axD.set_yticks(range(len(genes)))
axD.set_yticklabels(genes, fontsize=7.6, fontweight="bold")
for tick, layer in zip(axD.get_yticklabels(), atlas17["layer"]):
    if layer == "L1_UbLike_Chromatin_UP":
        tick.set_color(C_L1)
    elif layer == "L2_ESCRT_Exocyst_UP":
        tick.set_color(C_L2)
    else:
        tick.set_color(C_DN)

col_labels = [
    "TCGA\nMITC vs\nHot",
    "TCGA\nMITC vs\nCold",
    "Spatial\n12 Slides\nMITC",
    "Single-Cell\nPost-ICI\nSelection",
    "On-Treatment\nEscape\n(AUROC)"
]
axD.set_xticks(range(5))
axD.set_xticklabels(col_labels, fontsize=7.0)
axD.xaxis.tick_top()

for i in range(len(genes)):
    for j_idx in range(5):
        val = raw_mat[i, j_idx]
        cval = col_mat[i, j_idx]
        txt_col = "white" if abs(cval) > 2.55 else "#111111"
        s = f"{val:.2f}" if j_idx == 4 else f"{val:+.1f}"
        axD.text(j_idx, i, s, ha="center", va="center", fontsize=6.8, color=txt_col,
                 fontweight="bold" if abs(cval) > 2.0 else "normal")

axD.axhline(5.5, color="#111111", lw=1.6)
axD.axhline(10.5, color="#111111", lw=1.6)
axD.axvline(3.5, color="#111111", lw=1.3, ls="--")

ytrans = axD.get_yaxis_transform()
for y0, y1, lab, col in [
    (0.0, 5.1, "Layer 1\n(UP)", C_L1),
    (5.9, 10.1, "Layer 2\n(UP)", C_L2),
    (10.9, 16.0, "Synapse\n(DOWN)", C_DN),
]:
    axD.plot([-0.195, -0.195], [y0, y1], color=col, lw=3.2, solid_capstyle="round",
             transform=ytrans, clip_on=False)
    axD.text(-0.225, 0.5 * (y0 + y1), lab, ha="right", va="center", rotation=90,
             fontsize=6.9, fontweight="bold", color=col, transform=ytrans, clip_on=False)

axD.set_title("D. 17-Gene Multi-Omic & Spatial Profile", loc="left", pad=28)
cbar = fig.colorbar(im, ax=axD, orientation="horizontal", fraction=0.044, pad=0.055, aspect=30)
cbar.set_ticks([-4, -2, 0, 2, 4])
cbar.set_ticklabels(["Strong\nDepletion", "-2", "0 / 0.50", "+2", "Strong\nEnrichment"])
cbar.ax.tick_params(labelsize=6.8)

# =============================================================================
# PANEL E (Bottom-Center): MITC Specificity Across Melanoma Cohorts
# =============================================================================
axE = fig.add_subplot(gs_bot[0, 1])
q_disp = ["Concordant_Hot", "Cryptic_Hot", "Concordant_Cold", "MITC"]
q_short = ["Concordant\nHot\n(n=78)", "Cryptic\nHot\n(n=41)", "Concordant\nCold\n(n=77)", "MITC\n(n=41)"]
data_q = [dx.loc[dx["MTID_QUAD"] == q, "DualShield_Polarity_17g"].dropna().values for q in q_disp]

bpE = axE.boxplot(data_q, positions=range(4), widths=0.50, patch_artist=True, showfliers=False,
                  medianprops=dict(color="white", lw=1.8),
                  whiskerprops=dict(color="#444444", lw=1.0),
                  capprops=dict(color="#444444", lw=1.0))
for patch, q in zip(bpE["boxes"], q_disp):
    patch.set_facecolor(q_colors[q])
    patch.set_alpha(0.82)
    patch.set_edgecolor("#222222")

rng2 = np.random.default_rng(7)
for idx_q, (vals, q) in enumerate(zip(data_q, q_disp)):
    jit = rng2.uniform(-0.15, 0.15, size=len(vals))
    axE.scatter(idx_q + jit, vals, s=11, c=q_colors[q], alpha=0.45, edgecolors="none", zorder=1)

axE.axhline(0, color="#CCCCCC", lw=0.7, ls=":")
axE.set_xticks(range(4))
axE.set_xticklabels(q_short, fontsize=7.3)
axE.set_ylabel("Dual Cytolytic Shield score (z-score)")
axE.set_title("E. MITC Specificity Across Melanoma Cohorts", loc="left", pad=10)

y_top = max(np.max(v) for v in data_q)
y_bot = min(np.min(v) for v in data_q)
axE.set_ylim(y_bot - 2.05, y_top + 1.85)

axE.plot([2, 2, 3, 3], [y_top + 0.12, y_top + 0.28, y_top + 0.28, y_top + 0.12], color="#222222", lw=0.95)
axE.text(2.5, y_top + 0.34, "adj. P = 0.0004", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
axE.plot([0, 0, 3, 3], [y_top + 0.80, y_top + 0.96, y_top + 0.96, y_top + 0.80], color="#222222", lw=0.95)
axE.text(1.5, y_top + 1.04, "AUROC = 0.920, P < 0.0001", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_MITC)

axE.text(0.03, 0.025,
         "Primary melanoma (MITC vs Hot): AUROC = 0.987\n"
         "Metastatic melanoma (MITC vs Hot): AUROC = 0.896\n"
         "Independent frozen TCGA (n=68): AUROC = 0.905\n"
         "External primary CPTAC-CM (n=78): AUROC = 0.833\n"
         "Lymphocyte-rich survival: HR = 1.40 (P = 0.016)",
         transform=axE.transAxes, ha="left", va="bottom", fontsize=6.45,
         bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", alpha=0.95), linespacing=1.26)
axE.spines["top"].set_visible(False)
axE.spines["right"].set_visible(False)

# =============================================================================
# PANEL F (Bottom-Right): Immunotherapy Resistance & On-Treatment Escape
# =============================================================================
gsF = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 2], height_ratios=[1.05, 1.0], hspace=0.68)

axF1 = fig.add_subplot(gsF[0])
models = [
    ("Membrane repair (L2, 5g)", 0.625, "P = 0.0078*", C_L2),
    ("Dual Shield active (11g)", 0.609, "P = 0.0210*", C_L1),
    ("Two-Axis circuit (20g)",   0.552, "P = 0.270",   "#5D6D7E"),
    ("Low cytolytic RNA (2g)",   0.532, "P = 0.492",   "#95A5A6"),
    ("IFN-gamma GEP (18g)",      0.527, "P = 0.567",   "#BDC3C7"),
]
ypos = np.arange(len(models))[::-1]
aucs = [m[1] for m in models]
cols = [m[3] for m in models]
bars = axF1.barh(ypos, aucs, height=0.62, color=cols, edgecolor="#222222", linewidth=0.7)
axF1.axvline(0.50, color="#333333", lw=1.0, ls="--")
axF1.set_xlim(0.45, 0.765)
axF1.set_yticks(ypos)
axF1.set_yticklabels([m[0] for m in models], fontsize=7.1)
axF1.set_xlabel("Unadjusted RECIST resistance (AUROC, T-cell-rich, n = 152)")
axF1.set_title("F. Immunotherapy Resistance & On-Treatment Escape", loc="left", pad=10)
for bar, m in zip(bars, models):
    axF1.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
              f"{m[1]:.3f} ({m[2]})", va="center", ha="left", fontsize=6.8,
              fontweight="bold" if "*" in m[2] else "normal",
              color="#111111" if "*" in m[2] else "#555555")
axF1.text(0.985, 0.06, "L2 unadj. ORR: Low 55.3% vs High 38.2%\n(endo/CAF/CD8-adj. OR = 1.34, P = 0.12)", transform=axF1.transAxes,
          ha="right", va="bottom", fontsize=5.95, fontweight="bold", color="#873600",
          bbox=dict(boxstyle="round,pad=0.18", fc="#FEF3E8", ec=C_L2, alpha=0.94))
axF1.spines["top"].set_visible(False)
axF1.spines["right"].set_visible(False)

axF2 = fig.add_subplot(gsF[1])
d_r  = dp.loc[dp["NR"] == 0, "L1_UP"].values
d_nr = dp.loc[dp["NR"] == 1, "L1_UP"].values

bpF2 = axF2.boxplot([d_r, d_nr], positions=[0, 1], widths=0.40, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", lw=1.6),
                    whiskerprops=dict(color="#444444", lw=1.0),
                    capprops=dict(color="#444444", lw=1.0))
for patch, col in zip(bpF2["boxes"], [C_RESP, C_NR]):
    patch.set_facecolor(col)
    patch.set_alpha(0.82)
    patch.set_edgecolor("#222222")

rng3 = np.random.default_rng(11)
for pos, vals, col in [(0, d_r, C_RESP), (1, d_nr, C_NR)]:
    jit = rng3.uniform(-0.12, 0.12, size=len(vals))
    axF2.scatter(pos + jit, vals, s=22, c="white", edgecolors=col, linewidths=1.1, zorder=5)

axF2.axhline(0, color="#333333", lw=0.85, ls="--")
axF2.set_xticks([0, 1])
axF2.set_xticklabels([
    f"Responders\n(n = {len(d_r)}, med = {np.median(d_r):+.2f})",
    f"Non-Responders\n(n = {len(d_nr)}, med = {np.median(d_nr):+.2f})"
], fontsize=7.3)
axF2.set_xlabel("Riaz paired biopsies (n = 42)", fontsize=7.0, labelpad=3)
axF2.set_ylabel("On-Treatment Shift\nLayer 1 Silencing (z)")
ymax2 = max(np.max(d_r), np.max(d_nr))
ymin2 = min(np.min(d_r), np.min(d_nr))
axF2.set_xlim(-0.58, 1.58)
axF2.set_ylim(ymin2 - 0.35, ymax2 + 1.85)
axF2.plot([0, 0, 1, 1], [ymax2 + 0.22, ymax2 + 0.38, ymax2 + 0.38, ymax2 + 0.22], color="#222222", lw=0.95)
axF2.text(0.5, ymax2 + 0.46,
          "Riaz paired shift AUROC = 0.875 (Firth adj. OR = 6.28, P = 0.043)\nPooled n = 58 clustered shift AUROC = 0.796 (OR = 3.64, P = 0.033)",
          ha="center", va="bottom", fontsize=5.65, fontweight="bold", color=C_NR)
axF2.spines["top"].set_visible(False)
axF2.spines["right"].set_visible(False)

fig.savefig(OUT_PNG, dpi=300)
fig.savefig(OUT_SVG)
plt.close(fig)
print(f"Saved: {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")
print(f"Saved: {OUT_SVG} ({os.path.getsize(OUT_SVG):,} bytes)")
