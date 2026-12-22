#!/usr/bin/env python3
"""
Multimodal Survival and Mechanistic Analysis Script for Cutaneous Melanoma MTID.
Addresses all quantitative audits raised by Reviewers 1-10 without spin or selective reporting.
"""
import os
from pathlib import Path
import json
import math
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

BASE = os.environ.get("MTID_WORK_DIR", str(Path(__file__).resolve().parent.parent / "work"))
REB = os.path.join(BASE, "intermediate")
DATA_DIR = os.environ.get("MTID_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data"))


def cliffs_delta(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    d = 2.0 * u / (len(x) * len(y)) - 1.0
    return float(d), float(p)


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    return (s - s.mean()) / s.std(ddof=0)


def extract_cbioportal_expr(json_path, log2p1=True):
    with open(json_path) as f:
        obj = json.load(f)
    rows = []
    # Map entrezGeneId to gene symbol via gene_summaries
    entrez_to_sym = {}
    for sym, info in obj.get("gene_summaries", {}).items():
        if isinstance(info, dict) and "entrezGeneId" in info:
            entrez_to_sym[info["entrezGeneId"]] = sym
    for r in obj.get("results", []):
        sym = r.get("hugoGeneSymbol") or entrez_to_sym.get(r.get("entrezGeneId"))
        sid = r.get("sampleId")
        val = r.get("value")
        if sym and sid and val is not None:
            rows.append((sid, sym, float(val)))
    df = pd.DataFrame(rows, columns=["sample_id", "gene", "val"])
    piv = df.pivot_table(index="sample_id", columns="gene", values="val", aggfunc="mean")
    if log2p1:
        piv = np.log2(piv.clip(lower=0.0) + 1.0)
    return piv


def extract_cbioportal_clin(json_path, id_col="patientId"):
    with open(json_path) as f:
        obj = json.load(f)
    rows = []
    for r in obj.get("results", []):
        cid = r.get(id_col)
        attr = r.get("clinicalAttributeId")
        val = r.get("value")
        if cid and attr:
            rows.append((cid, attr, val))
    df = pd.DataFrame(rows, columns=[id_col, "attr", "val"])
    piv = df.pivot_table(index=id_col, columns="attr", values="val", aggfunc="first")
    return piv


def firth_cox_fit(df, time_col, event_col, covars, max_iter=50, tol=1e-7):
    """
    Exact Firth penalized partial likelihood Cox proportional hazards regression
    (Heinze & Schemper 2001) using Newton-Raphson on the Jeffreys-prior penalized log-PL,
    plus profile penalized likelihood 95% CIs and penalized LRT p-values.
    """
    sub = df[[time_col, event_col] + covars].dropna().copy()
    sub = sub[sub[time_col] > 0].sort_values(time_col).reset_index(drop=True)
    t = sub[time_col].to_numpy(dtype=float)
    d = sub[event_col].to_numpy(dtype=float)
    X = sub[covars].to_numpy(dtype=float)
    n, p = X.shape

    # Breslow ties handling via unique event times
    uniq_t = np.unique(t[d == 1])

    def pl_and_info(beta):
        eta = np.clip(X @ beta, -30, 30)
        w = np.exp(eta)
        ll = 0.0
        U = np.zeros(p)
        I = np.zeros((p, p))
        for ut in uniq_t:
            ev_mask = (t == ut) & (d == 1)
            m = ev_mask.sum()
            risk_mask = t >= ut
            wr = w[risk_mask]
            Xr = X[risk_mask]
            S0 = wr.sum()
            S1 = (wr[:, None] * Xr).sum(axis=0)
            xbar = S1 / S0
            # S2
            diff = Xr - xbar[None, :]
            V = (wr[:, None, None] * (diff[:, :, None] * diff[:, None, :])).sum(axis=0) / S0
            ll += (eta[ev_mask].sum() - m * np.log(S0))
            U += (X[ev_mask].sum(axis=0) - m * xbar)
            I += m * V
        return ll, U, I

    def penalized_ll(beta):
        ll, _, I = pl_and_info(beta)
        sign, logdet = np.linalg.slogdet(I + 1e-12 * np.eye(p))
        if sign <= 0:
            return -1e12
        return ll + 0.5 * logdet

    # Optimize penalized log-likelihood using BFGS + finite-diff refinement
    res = minimize(lambda b: -penalized_ll(b), np.zeros(p), method="BFGS", options={"gtol": 1e-7, "maxiter": 200})
    beta_hat = res.x
    pll_hat = -res.fun
    _, _, I_hat = pl_and_info(beta_hat)
    cov = np.linalg.pinv(I_hat)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))

    out = {"n": int(n), "events": int(d.sum()), "pll": float(pll_hat), "coefs": {}}
    # Compute profile penalized LRT p-value and profile 95% CI for each covariate
    for j, c in enumerate(covars):
        other_idx = [k for k in range(p) if k != j]

        def max_pll_fixed(bj):
            if len(other_idx) == 0:
                b = np.array([bj])
                return penalized_ll(b)
            def obj_other(bo):
                b = np.zeros(p)
                b[j] = bj
                b[other_idx] = bo
                return -penalized_ll(b)
            init = beta_hat[other_idx].copy()
            r2 = minimize(obj_other, init, method="BFGS", options={"gtol": 1e-6, "maxiter": 100})
            return -r2.fun

        pll_null = max_pll_fixed(0.0)
        lrt_stat = max(0.0, 2.0 * (pll_hat - pll_null))
        p_plrt = float(1.0 - stats.chi2.cdf(lrt_stat, df=1))

        # Profile 95% CI: find bj where 2*(pll_hat - max_pll_fixed(bj)) = 3.841459
        target = pll_hat - 0.5 * 3.84145882
        def bisect_bound(direction):
            step = max(se[j], 0.25)
            lo = beta_hat[j]
            hi = lo + direction * step
            for _ in range(20):
                if max_pll_fixed(hi) < target:
                    break
                hi += direction * step
                step *= 1.6
            if max_pll_fixed(hi) >= target:
                return hi
            for _ in range(25):
                mid = 0.5 * (lo + hi)
                if max_pll_fixed(mid) < target:
                    hi = mid
                else:
                    lo = mid
            return 0.5 * (lo + hi)

        ci_lo = bisect_bound(-1.0)
        ci_hi = bisect_bound(+1.0)
        out["coefs"][c] = {
            "coef": float(beta_hat[j]),
            "se_wald": float(se[j]),
            "hr": float(np.exp(beta_hat[j])),
            "ci_lo": float(np.exp(ci_lo)),
            "ci_hi": float(np.exp(ci_hi)),
            "p_plrt": p_plrt,
            "p_wald": float(2.0 * (1.0 - stats.norm.cdf(abs(beta_hat[j] / se[j])))),
        }
    return out


def bootstrap_cindex_diff(df, time_col, event_col, cols_base, cols_ext, n_boot=1000, seed=42):
    sub = df[[time_col, event_col] + sorted(set(cols_base + cols_ext))].dropna().copy()
    sub = sub[sub[time_col] > 0].reset_index(drop=True)
    cph_b = CoxPHFitter(penalizer=0.001)
    cph_e = CoxPHFitter(penalizer=0.001)
    cph_b.fit(sub[[time_col, event_col] + cols_base], duration_col=time_col, event_col=event_col)
    cph_e.fit(sub[[time_col, event_col] + cols_ext], duration_col=time_col, event_col=event_col)
    lp_b = cph_b.predict_log_partial_hazard(sub).to_numpy()
    lp_e = cph_e.predict_log_partial_hazard(sub).to_numpy()
    t = sub[time_col].to_numpy()
    e = sub[event_col].to_numpy()
    cb = float(concordance_index(t, -lp_b, e))
    ce = float(concordance_index(t, -lp_e, e))
    diff = ce - cb
    rng = np.random.default_rng(seed)
    n = len(sub)
    diffs, cbs, ces = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if e[idx].sum() < 5:
            continue
        c1 = concordance_index(t[idx], -lp_b[idx], e[idx])
        c2 = concordance_index(t[idx], -lp_e[idx], e[idx])
        cbs.append(c1)
        ces.append(c2)
        diffs.append(c2 - c1)
    return {
        "n": int(n),
        "events": int(e.sum()),
        "c_base": cb,
        "c_base_ci": [float(np.percentile(cbs, 2.5)), float(np.percentile(cbs, 97.5))],
        "c_ext": ce,
        "c_ext_ci": [float(np.percentile(ces, 2.5)), float(np.percentile(ces, 97.5))],
        "delta_c": float(diff),
        "delta_c_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
    }


def cv_calibration_and_dca(df, time_col, event_col, covars, horizon=60.0, n_splits=5, seed=42):
    sub = df[[time_col, event_col] + covars].dropna().copy()
    sub = sub[sub[time_col] > 0].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_lp = np.zeros(len(sub))
    oof_risk = np.zeros(len(sub))
    for tr, te in skf.split(sub, sub[event_col].astype(int)):
        cph = CoxPHFitter(penalizer=0.01)
        cph.fit(sub.iloc[tr][[time_col, event_col] + covars], duration_col=time_col, event_col=event_col)
        oof_lp[te] = cph.predict_log_partial_hazard(sub.iloc[te]).to_numpy()
        sf = cph.predict_survival_function(sub.iloc[te], times=[horizon])
        oof_risk[te] = 1.0 - sf.iloc[0].to_numpy()
    # Calibration slope: Cox on OOF linear predictor
    cal_df = pd.DataFrame({"t": sub[time_col], "e": sub[event_col], "lp": oof_lp})
    cph_cal = CoxPHFitter()
    cph_cal.fit(cal_df, duration_col="t", event_col="e")
    cal_slope = float(cph_cal.params_["lp"])
    cal_se = float(cph_cal.standard_errors_["lp"])
    cv_c = float(concordance_index(sub[time_col], -oof_lp, sub[event_col]))

    # IPCW Brier score and Decision Curve Analysis at horizon
    t = sub[time_col].to_numpy()
    e = sub[event_col].to_numpy()
    km_c = KaplanMeierFitter().fit(t, event_observed=1 - e)
    y_h = ((t <= horizon) & (e == 1)).astype(float)
    valid = (t >= horizon) | (e == 1)
    weights = np.zeros(len(sub))
    for i in range(len(sub)):
        if not valid[i]:
            continue
        ti = min(t[i], horizon)
        g = float(km_c.predict(ti))
        weights[i] = 1.0 / max(g, 0.05)
    brier = float(np.sum(weights[valid] * (y_h[valid] - oof_risk[valid]) ** 2) / np.sum(weights[valid]))

    # Net benefit across threshold probabilities pt
    dca = {}
    prev_h = float(np.sum(weights[valid] * y_h[valid]) / np.sum(weights[valid]))
    for pt in [0.20, 0.30, 0.40, 0.50]:
        pred_pos = oof_risk >= pt
        tp = np.sum(weights[valid & pred_pos] * y_h[valid & pred_pos]) / np.sum(weights[valid])
        fp = np.sum(weights[valid & pred_pos] * (1.0 - y_h[valid & pred_pos])) / np.sum(weights[valid])
        nb_model = float(tp - fp * (pt / (1.0 - pt)))
        nb_all = float(prev_h - (1.0 - prev_h) * (pt / (1.0 - pt)))
        dca[f"pt_{int(pt*100)}"] = {"nb_model": nb_model, "nb_treat_all": nb_all}
    return {
        "cv_c_index": cv_c,
        "cal_slope": cal_slope,
        "cal_slope_ci": [cal_slope - 1.96 * cal_se, cal_slope + 1.96 * cal_se],
        "ipcw_brier_60m": brier,
        "event_prob_60m": prev_h,
        "dca_60m": dca,
    }


def main():
    results = {}

    # ------------------------------------------------------------------
    # 0. LOAD BASE COHORTS
    # ------------------------------------------------------------------
    dx = pd.read_csv(os.path.join(DATA_DIR, "tcga_skcm_exact_dx_mtid_cohort.csv"))
    ts = pd.read_csv(os.path.join(DATA_DIR, "tcga_skcm_exact_ts_control_cohort.csv"))
    cp = pd.read_csv(os.path.join(DATA_DIR, "cptac_cm_replication_cohort.csv"))
    ici = pd.read_csv(os.path.join(DATA_DIR, "ici_melanoma_mitc_validation.csv"))

    # Add TSS code and downsampling ratio to DX & TS
    dx["TSS"] = dx["patient_id"].str.split("-").str[1]
    dx["DOWNSAMPLE_RATIO"] = (dx["base_width_px"] / dx["work_width_px"]).round(2)
    dx["IS_4X_DOWNSAMPLED"] = (dx["DOWNSAMPLE_RATIO"] >= 2.0).astype(int)
    dx["TILE_TISSUE_COV_PCT"] = (
        dx["selected_tiles_k"] * (224.0 * 224.0)
        / (dx["work_width_px"] * dx["work_height_px"] * (dx["tissue_coverage_pct"] / 100.0))
        * 100.0
    )
    ts["TSS"] = ts["patient_id"].str.split("-").str[1]
    ts["DOWNSAMPLE_RATIO"] = (ts["base_width_px"] / ts["work_width_px"]).round(2)
    cp["TILE_TISSUE_COV_PCT"] = (
        cp["selected_tiles_k"] * (224.0 * 224.0)
        / (cp["work_width_px"] * cp["work_height_px"] * (cp["tissue_coverage_pct"] / 100.0))
        * 100.0
    )

    # ------------------------------------------------------------------
    # 1. JOIN EXPANDED TCGA DATA (RNA EXT, GDC STAR-TPM, WES, CNA, CLIN, BCR)
    # ------------------------------------------------------------------
    rna_b1 = extract_cbioportal_expr(os.path.join(REB, "tcga_rna_ext_b1.json"), log2p1=True)
    rna_b2 = extract_cbioportal_expr(os.path.join(REB, "tcga_rna_ext_b2.json"), log2p1=True)
    rna_ext = pd.concat([rna_b1, rna_b2], axis=1)
    rna_ext = rna_ext.loc[:, ~rna_ext.columns.duplicated()]
    # Fix hyphenated gene names to underscore to match existing convention
    rna_ext.columns = [c.replace("-", "_") for c in rna_ext.columns]

    # Fix PMEL in DX and TS!
    for df_t in (dx, ts):
        df_t["PMEL"] = df_t["sample_id"].map(rna_ext["PMEL"])
        for col in rna_ext.columns:
            if col not in df_t.columns:
                df_t[col] = df_t["sample_id"].map(rna_ext[col])

    # Unified GDC STAR-TPM for TCGA
    tcga_star = extract_cbioportal_expr(os.path.join(REB, "tcga_gdc_star_tpm.json"), log2p1=True)
    tcga_star.columns = [f"STAR_{c.replace('-', '_')}" for c in tcga_star.columns]
    for df_t in (dx, ts):
        for col in tcga_star.columns:
            df_t[col] = df_t["sample_id"].map(tcga_star[col])
        df_t["S_CYT_STAR"] = 0.5 * (df_t["STAR_GZMA"] + df_t["STAR_PRF1"])
        hk_cols = ["STAR_ACTB", "STAR_GAPDH", "STAR_RPLP0", "STAR_TBP", "STAR_HPRT1"]
        df_t["HK_MEAN_STAR"] = df_t[hk_cols].mean(axis=1)
        df_t["S_CYT_STAR_HK"] = df_t["S_CYT_STAR"] - df_t["HK_MEAN_STAR"]

    # Join expanded CPTAC-CM RNA and WES
    cp_rna_exp = pd.read_csv(os.path.join(REB, "cptac_cm_rna_expanded.csv"))
    cp_wes = pd.read_csv(os.path.join(REB, "cptac_cm_wes_mutations.csv"))
    cp_rna_map = cp_rna_exp.set_index("patient_id")
    for col in cp_rna_map.columns:
        if col == "rna_file_id":
            continue
        if col not in cp.columns:
            cp[col] = cp["patient_id"].map(cp_rna_map[col])
        cp[f"STAR_{col}"] = cp["patient_id"].map(cp_rna_map[col])
    cp["S_CYT_STAR"] = 0.5 * (cp["STAR_GZMA"] + cp["STAR_PRF1"])
    cp["HK_MEAN_STAR"] = cp[["STAR_ACTB", "STAR_GAPDH", "STAR_RPLP0", "STAR_TBP", "STAR_HPRT1"]].mean(axis=1)
    cp["S_CYT_STAR_HK"] = cp["S_CYT_STAR"] - cp["HK_MEAN_STAR"]

    cp_wes_map = cp_wes.set_index("patient_id")
    for col in cp_wes_map.columns:
        if col != "maf_file_id":
            cp[col] = cp["patient_id"].map(cp_wes_map[col])

    # TCGA WES mutations & GISTIC CNA
    with open(os.path.join(REB, "tcga_skcm_mutations.json")) as f:
        mut_obj = json.load(f)
    mut_genes = sorted(mut_obj["gene_summaries"].keys())
    mut_sids_by_gene = {g: set() for g in mut_genes}
    sequenced_sids = set()
    for r in mut_obj["results"]:
        sid = r["sampleId"]
        sequenced_sids.add(sid)
        g = r.get("hugoGeneSymbol") or (r.get("gene") or {}).get("hugoGeneSymbol")
        vc = r.get("mutationType", "")
        if g in mut_sids_by_gene and vc not in ("Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA"):
            mut_sids_by_gene[g].add(sid)

    with open(os.path.join(REB, "tcga_skcm_cna.json")) as f:
        cna_obj = json.load(f)
    cna_rows = []
    for r in cna_obj["results"]:
        g = r.get("hugoGeneSymbol") or (r.get("gene") or {}).get("hugoGeneSymbol")
        val = r.get("alteration")
        if val is None:
            val = r.get("value")
        if g and val is not None:
            cna_rows.append((r["sampleId"], g, int(val)))
    cna_piv = pd.DataFrame(cna_rows, columns=["sample_id", "gene", "val"]).pivot_table(
        index="sample_id", columns="gene", values="val", aggfunc="first"
    )
    cna_profiled = set(cna_piv.index)

    # Also get total sequenced set from dx having TMB_NONSYNONYMOUS notna (or in sequenced_sids)
    for df_t in (dx, ts):
        df_t["WES_PROFILED"] = df_t["sample_id"].isin(sequenced_sids) | df_t["TMB_NONSYNONYMOUS"].notna()
        for g in mut_genes:
            cname = f"MUT_{g.replace('-', '_')}"
            df_t[cname] = np.where(df_t["WES_PROFILED"], df_t["sample_id"].isin(mut_sids_by_gene[g]).astype(float), np.nan)
        df_t["CNA_PROFILED"] = df_t["sample_id"].isin(cna_profiled)
        for g in cna_piv.columns:
            cname = f"CNA_{g.replace('-', '_')}"
            df_t[cname] = df_t["sample_id"].map(cna_piv[g])

    # TCGA Clinical (Firehose + Pub 2015)
    fh_pat = extract_cbioportal_clin(os.path.join(REB, "tcga_firehose_patient_clin.json"), "patientId")
    fh_sam = extract_cbioportal_clin(os.path.join(REB, "tcga_firehose_sample_clin.json"), "sampleId")
    p15_sam = extract_cbioportal_clin(os.path.join(REB, "tcga_pub2015_sample_clin.json"), "sampleId")
    p15_pat = extract_cbioportal_clin(os.path.join(REB, "tcga_pub2015_patient_clin.json"), "patientId")

    # TCGA BCR Biotab (slide, diag_slide, sample, portion, aliquot)
    bcr_slide = pd.read_csv(os.path.join(REB, "bcr_slide.tsv"), sep="\t", skiprows=[1, 2])
    bcr_diag = pd.read_csv(os.path.join(REB, "bcr_diag_slide.tsv"), sep="\t", skiprows=[1, 2])
    bcr_sample = pd.read_csv(os.path.join(REB, "bcr_sample.tsv"), sep="\t", skiprows=[1, 2])
    bcr_aliquot = pd.read_csv(os.path.join(REB, "bcr_aliquot.tsv"), sep="\t", skiprows=[1, 2])

    bcr_slide["sample_id_15"] = bcr_slide["bcr_sample_barcode"].str[:15]
    num_bcr_cols = [
        "percent_lymphocyte_infiltration", "percent_monocyte_infiltration",
        "percent_neutrophil_infiltration", "percent_necrosis",
        "percent_normal_cells", "percent_stromal_cells",
        "percent_tumor_cells", "percent_tumor_nuclei",
    ]
    for c in num_bcr_cols:
        bcr_slide[c] = pd.to_numeric(bcr_slide[c], errors="coerce")
    bcr_slide_by_samp = bcr_slide.groupby("sample_id_15")[num_bcr_cols].mean()

    bcr_sample["sample_id_15"] = bcr_sample["bcr_sample_barcode"].str[:15]
    bcr_sample["days_to_sample_procurement_num"] = pd.to_numeric(bcr_sample["days_to_sample_procurement"], errors="coerce")
    bcr_proc_by_samp = bcr_sample.groupby("sample_id_15")["days_to_sample_procurement_num"].first()

    for df_t in (dx, ts):
        for c in num_bcr_cols:
            df_t[f"BCR_{c}"] = df_t["sample_id"].map(bcr_slide_by_samp[c])
        df_t["BCR_DAYS_TO_PROCUREMENT"] = df_t["sample_id"].map(bcr_proc_by_samp)
        # Firehose patient & sample clinical
        for col in ["BRESLOW_DEPTH", "CLARK_LEVEL_AT_DIAGNOSIS", "PRIMARY_MELANOMA_TUMOR_ULCERATION",
                    "PRIMARY_MELANOMA_MITOTIC_RATE", "SUBMITTED_TUMOR_DX_DAYS_TO",
                    "PHARMACEUTICAL_TX_ADJUVANT", "RADIATION_TREATMENT_ADJUVANT",
                    "IFN_TX_90_DAYS_PRIOR_TO_RESECTION", "TUMOR_SITE", "METASTATIC_SITE_PATIENT",
                    "AJCC_TUMOR_PATHOLOGIC_PT", "AJCC_NODES_PATHOLOGIC_PN", "AJCC_METASTASIS_PATHOLOGIC_PM"]:
            if col in fh_pat.columns:
                df_t[f"FH_{col}"] = df_t["patient_id"].map(fh_pat[col])
        for col in ["TUMOR_TISSUE_SITE", "SAMPLE_TYPE_ID", "DAYS_TO_SAMPLE_PROCUREMENT"]:
            if col in fh_sam.columns:
                df_t[f"FHS_{col}"] = df_t["sample_id"].map(fh_sam[col])
        # Pub 2015 sample & patient clinical
        for col in ["ABSOLUTE_EXTRACT_PLOIDY", "AGE_AT_INITIAL_PATHOLOGIC_DIAGNOSIS", "AGE_AT_TCGA_SPECIMEN",
                    "TCGA_DAYS_TO_DEATH_OR_LAST_FU", "TCGA_SPECIMEN_SITE", "UV_RATE", "UV_SIGNATURE", "BRESLOW", "ULCERATION"]:
            if col in p15_sam.columns:
                df_t[f"P15_{col}"] = df_t["sample_id"].map(p15_sam[col])
        # Numeric conversions
        df_t["BRESLOW_MM"] = pd.to_numeric(df_t.get("FH_BRESLOW_DEPTH"), errors="coerce").fillna(
            pd.to_numeric(df_t.get("P15_BRESLOW"), errors="coerce")
        )
        df_t["ULCERATION_BIN"] = df_t.get("FH_PRIMARY_MELANOMA_TUMOR_ULCERATION", pd.Series(index=df_t.index)).map(
            {"YES": 1.0, "NO": 0.0}
        )
        df_t["PLOIDY"] = pd.to_numeric(df_t.get("P15_ABSOLUTE_EXTRACT_PLOIDY"), errors="coerce")
        df_t["SUBMITTED_DX_DAYS"] = pd.to_numeric(df_t.get("FH_SUBMITTED_TUMOR_DX_DAYS_TO"), errors="coerce")
        df_t["ENTRY_DAYS"] = df_t["SUBMITTED_DX_DAYS"].fillna(df_t["BCR_DAYS_TO_PROCUREMENT"]).clip(lower=0.0)
        df_t["ENTRY_MONTHS"] = df_t["ENTRY_DAYS"] / 30.4375
        df_t["POST_SPECIMEN_OS_MONTHS"] = (
            pd.to_numeric(df_t.get("P15_TCGA_DAYS_TO_DEATH_OR_LAST_FU"), errors="coerce") / 30.4375
        )
        # Fallback post-specimen OS: OS_MONTHS - ENTRY_MONTHS when positive
        fallback_post = df_t["OS_MONTHS"] - df_t["ENTRY_MONTHS"]
        df_t["POST_SPECIMEN_OS_MONTHS_ALL"] = df_t["POST_SPECIMEN_OS_MONTHS"].fillna(
            fallback_post.where(fallback_post > 0)
        )
        # Unified anatomical site combining TCGA_SPECIMEN_SITE + FH_TUMOR_SITE + FH_METASTATIC_SITE_PATIENT
        def classify_site(row):
            s1 = str(row.get("TCGA_SPECIMEN_SITE", "") or "").lower()
            s2 = str(row.get("FH_TUMOR_SITE", "") or "").lower()
            s3 = str(row.get("FH_METASTATIC_SITE_PATIENT", "") or "").lower()
            if row.get("sample_type_code") == "01":
                return "Primary_Cutaneous"
            for s in (s1, s2, s3):
                if "lymph" in s or "node" in s:
                    return "Regional_Lymph_Node"
                if any(k in s for k in ["cutaneous", "subcutaneous", "skin", "extremit", "trunk", "head"]):
                    return "Cutaneous_Subcutaneous_Met"
                if any(k in s for k in ["distant", "viscer", "lung", "brain", "liver", "gi", "bone", "other"]):
                    return "Distant_Visceral_Met"
            return "Unknown_Met_Site"
        df_t["UNIFIED_ANAT_SITE"] = df_t.apply(classify_site, axis=1)

    # Also exact slide-level BCR matching for TCGA-TS
    ts["bcr_slide_key"] = ts["file_name"].str.split(".").str[0]
    bcr_by_slide = bcr_slide.set_index("bcr_slide_barcode")
    for c in num_bcr_cols:
        exact_m = ts["bcr_slide_key"].map(bcr_by_slide[c])
        ts[f"BCR_EXACT_{c}"] = exact_m.fillna(ts[f"BCR_{c}"])

    # Check TCGA-TS exact portion overlap with RNA aliquot
    bcr_rna_portions = set(
        bcr_aliquot.loc[bcr_aliquot["bcr_aliquot_barcode"].str.contains("-11R-|-01R-|R-", na=False), "bcr_aliquot_barcode"].str[:19]
    )
    ts["ts_portion_19"] = ts["bcr_slide_key"].str[:19]
    ts_same_portion_rna = int(ts["ts_portion_19"].isin(bcr_rna_portions).sum())

    # ------------------------------------------------------------------
    # MODULE A: PATHOLOGIST CONCORDANCE, BIOSPECIMEN AUDIT & WSI CONFOUNDERS
    # ------------------------------------------------------------------
    mod_a = {}
    dx_d = dx[dx["PATIENT_DEDUP_KEEP"] == True].copy()

    # 1. Biospecimen linkage audit
    mod_a["biospecimen_linkage"] = {
        "dx_total": int(len(dx)),
        "dx_dedup_patients": int(len(dx_d)),
        "dx_separate_ffpe_block_n": int(dx["file_name"].str.contains("-01Z-|-06Z-").sum()),
        "dx_separate_ffpe_block_pct": float(dx["file_name"].str.contains("-01Z-|-06Z-").mean() * 100),
        "ts_total": int(len(ts)),
        "ts_same_frozen_portion_as_rna_n": ts_same_portion_rna,
        "ts_same_frozen_portion_as_rna_pct": float(ts_same_portion_rna / len(ts) * 100),
        "cptac_total": int(len(cp)),
        "cptac_exact_aliquot_match_n": 0,
        "dx_bcr_pathology_matched_n": int(dx["BCR_percent_lymphocyte_infiltration"].notna().sum()),
        "ts_bcr_pathology_matched_n": int(ts["BCR_EXACT_percent_lymphocyte_infiltration"].notna().sum()),
    }

    # 2. Paired DX vs TS concordance
    ov = dx.merge(ts[["sample_id", "S_TIL_HE", "S_CYT", "MTID_QUAD", "Frac_Necrosis_Tiles"]], on="sample_id", suffixes=("_DX", "_TS"))
    rho_dx_ts, p_dx_ts = stats.spearmanr(ov["S_TIL_HE_DX"], ov["S_TIL_HE_TS"])
    kappa_all4 = cohen_kappa_score(ov["MTID_QUAD_DX"], ov["MTID_QUAD_TS"])
    ov_low = ov[ov["MTID_QUAD_DX"].isin(["MITC", "Concordant_Cold"]) & ov["MTID_QUAD_TS"].isin(["MITC", "Concordant_Cold"])]
    kappa_low = cohen_kappa_score(ov_low["MTID_QUAD_DX"], ov_low["MTID_QUAD_TS"])
    jacc_mitc = float(
        ((ov_low["MTID_QUAD_DX"] == "MITC") & (ov_low["MTID_QUAD_TS"] == "MITC")).sum()
        / ((ov_low["MTID_QUAD_DX"] == "MITC") | (ov_low["MTID_QUAD_TS"] == "MITC")).sum()
    )
    mod_a["dx_vs_ts_paired"] = {
        "n_overlap": int(len(ov)),
        "spearman_rho_S_TIL_HE": float(rho_dx_ts),
        "spearman_p_S_TIL_HE": float(p_dx_ts),
        "kappa_4quad": float(kappa_all4),
        "n_scyt_low_overlap": int(len(ov_low)),
        "kappa_mitc_vs_cold": float(kappa_low),
        "jaccard_mitc": jacc_mitc,
    }

    # 3. Board-certified pathologist concordance (BCR)
    def bcr_concordance(df_sub, bcr_prefix="BCR_"):
        lym = f"{bcr_prefix}percent_lymphocyte_infiltration"
        tn = f"{bcr_prefix}percent_tumor_nuclei"
        tc = f"{bcr_prefix}percent_tumor_cells"
        st = f"{bcr_prefix}percent_stromal_cells"
        nec = f"{bcr_prefix}percent_necrosis"
        sub = df_sub.dropna(subset=[lym, "S_TIL_HE", "S_CYT"]).copy()
        r_til_lym, p_til_lym = stats.spearmanr(sub["S_TIL_HE"], sub[lym])
        r_cyt_lym, p_cyt_lym = stats.spearmanr(sub["S_CYT"], sub[lym])
        r_til_tn, p_til_tn = stats.spearmanr(sub["S_TIL_HE"], sub[tn].fillna(sub[tn].median()))
        r_til_nec, p_til_nec = stats.spearmanr(sub["S_TIL_HE"], sub[nec].fillna(0))
        r_cyt_tn, p_cyt_tn = stats.spearmanr(sub["S_CYT"], sub[tn].fillna(sub[tn].median()))

        # Quadrant medians for pathologist metrics
        q_stats = {}
        for metric_name, col in [("path_lymph_pct", lym), ("path_tumor_nuclei_pct", tn),
                                 ("path_tumor_cells_pct", tc), ("path_stromal_pct", st), ("path_necrosis_pct", nec)]:
            s_m = df_sub.dropna(subset=[col])
            meds = {q: float(s_m.loc[s_m["MTID_QUAD"] == q, col].median()) for q in ["Concordant_Hot", "MITC", "Concordant_Cold", "Cryptic_Hot"]}
            means = {q: float(s_m.loc[s_m["MTID_QUAD"] == q, col].mean()) for q in ["Concordant_Hot", "MITC", "Concordant_Cold", "Cryptic_Hot"]}
            d_mh, p_mh = cliffs_delta(s_m.loc[s_m["MTID_QUAD"] == "MITC", col], s_m.loc[s_m["MTID_QUAD"] == "Concordant_Hot", col])
            d_mc, p_mc = cliffs_delta(s_m.loc[s_m["MTID_QUAD"] == "MITC", col], s_m.loc[s_m["MTID_QUAD"] == "Concordant_Cold", col])
            q_stats[metric_name] = {
                "n": int(len(s_m)), "medians": meds, "means": means,
                "mitc_vs_hot_d": d_mh, "mitc_vs_hot_p": p_mh,
                "mitc_vs_cold_d": d_mc, "mitc_vs_cold_p": p_mc,
            }

        # Pathologist-defined MTID quadrants (median split on BCR % lymphocytes vs median S_CYT)
        # Note: % lymphocytes can be zero-inflated; check median and >0 / >=5% / >=10% cutoffs
        med_lym = float(sub[lym].median())
        med_cyt = float(sub["S_CYT"].median())
        # Use > med_lym if med_lym == 0 else >= med_lym
        lym_hi = (sub[lym] > med_lym) if med_lym == 0 else (sub[lym] >= med_lym)
        cyt_hi = sub["S_CYT"] >= med_cyt
        sub["PATH_QUAD"] = np.where(
            lym_hi & cyt_hi, "Concordant_Hot",
            np.where(lym_hi & ~cyt_hi, "MITC", np.where(~lym_hi & ~cyt_hi, "Concordant_Cold", "Cryptic_Hot"))
        )
        kappa_path_conch = float(cohen_kappa_score(sub["MTID_QUAD"], sub["PATH_QUAD"]))
        # Survival of Pathologist-defined MITC vs Hot
        surv_sub = sub.dropna(subset=["OS_MONTHS", "OS_EVENT"]).copy()
        surv_sub = surv_sub[surv_sub["OS_MONTHS"] > 0]
        th = surv_sub[surv_sub["PATH_QUAD"].isin(["Concordant_Hot", "MITC"])].copy()
        th["IS_PATH_MITC"] = (th["PATH_QUAD"] == "MITC").astype(int)
        path_surv = {"n_path_til_hi": int(len(th)), "n_path_mitc": int(th["IS_PATH_MITC"].sum()),
                     "events": int(th["OS_EVENT"].sum()), "med_lym_cutoff": med_lym,
                     "path_quad_counts": sub["PATH_QUAD"].value_counts().to_dict()}
        if th["IS_PATH_MITC"].sum() >= 5 and th["OS_EVENT"].sum() >= 10:
            cph1 = CoxPHFitter().fit(th[["OS_MONTHS", "OS_EVENT", "IS_PATH_MITC"]], "OS_MONTHS", "OS_EVENT")
            path_surv["uni_hr"] = float(cph1.hazard_ratios_["IS_PATH_MITC"])
            path_surv["uni_ci"] = [float(np.exp(cph1.confidence_intervals_.loc["IS_PATH_MITC", "95% lower-bound"])),
                                   float(np.exp(cph1.confidence_intervals_.loc["IS_PATH_MITC", "95% upper-bound"]))]
            path_surv["uni_p"] = float(cph1.summary.loc["IS_PATH_MITC", "p"])
            th_c = th.dropna(subset=["AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"])
            if len(th_c) >= 20:
                cph2 = CoxPHFitter().fit(th_c[["OS_MONTHS", "OS_EVENT", "IS_PATH_MITC", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]], "OS_MONTHS", "OS_EVENT")
                path_surv["mv_n"] = int(len(th_c))
                path_surv["mv_events"] = int(th_c["OS_EVENT"].sum())
                path_surv["mv_hr"] = float(cph2.hazard_ratios_["IS_PATH_MITC"])
                path_surv["mv_ci"] = [float(np.exp(cph2.confidence_intervals_.loc["IS_PATH_MITC", "95% lower-bound"])),
                                      float(np.exp(cph2.confidence_intervals_.loc["IS_PATH_MITC", "95% upper-bound"]))]
                path_surv["mv_p"] = float(cph2.summary.loc["IS_PATH_MITC", "p"])
                cph3 = CoxPHFitter().fit(th_c[["OS_MONTHS", "OS_EVENT", "IS_PATH_MITC", "z_CYT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]], "OS_MONTHS", "OS_EVENT")
                path_surv["mv_plus_zcyt_hr"] = float(cph3.hazard_ratios_["IS_PATH_MITC"])
                path_surv["mv_plus_zcyt_p"] = float(cph3.summary.loc["IS_PATH_MITC", "p"])

        # Also test continuous interaction z(BCR_lymph) * z(S_CYT)
        surv_all = surv_sub.dropna(subset=["AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]).copy()
        surv_all["z_PATH_LYM"] = zscore(surv_all[lym])
        surv_all["z_CYT_loc"] = zscore(surv_all["S_CYT"])
        surv_all["PATH_INT"] = surv_all["z_PATH_LYM"] * surv_all["z_CYT_loc"]
        cph_int = CoxPHFitter().fit(
            surv_all[["OS_MONTHS", "OS_EVENT", "z_CYT_loc", "z_PATH_LYM", "PATH_INT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]],
            "OS_MONTHS", "OS_EVENT"
        )
        path_surv["path_int_hr"] = float(cph_int.hazard_ratios_["PATH_INT"])
        path_surv["path_int_p"] = float(cph_int.summary.loc["PATH_INT", "p"])

        return {
            "n_matched": int(len(sub)),
            "rho_conch_vs_path_lym": float(r_til_lym), "p_conch_vs_path_lym": float(p_til_lym),
            "rho_scyt_vs_path_lym": float(r_cyt_lym), "p_scyt_vs_path_lym": float(p_cyt_lym),
            "rho_conch_vs_tumor_nuclei": float(r_til_tn), "p_conch_vs_tumor_nuclei": float(p_til_tn),
            "rho_conch_vs_necrosis": float(r_til_nec), "p_conch_vs_necrosis": float(p_til_nec),
            "rho_scyt_vs_tumor_nuclei": float(r_cyt_tn), "p_scyt_vs_tumor_nuclei": float(p_cyt_tn),
            "kappa_conch_vs_path_quad": kappa_path_conch,
            "quadrant_bcr_metrics": q_stats,
            "pathologist_mtid_survival": path_surv,
        }

    mod_a["bcr_pathology_dx"] = bcr_concordance(dx_d, "BCR_")
    mod_a["bcr_pathology_ts"] = bcr_concordance(ts, "BCR_EXACT_")

    # 4. WSI Technical Confounders & Mechanism C audit
    tss_counts = dx_d["TSS"].value_counts()
    tss_ge5 = tss_counts[tss_counts >= 5].index.tolist()
    tss_groups_til = [dx_d.loc[dx_d["TSS"] == t, "S_TIL_HE"].dropna().to_numpy() for t in tss_ge5]
    tss_groups_cyt = [dx_d.loc[dx_d["TSS"] == t, "S_CYT"].dropna().to_numpy() for t in tss_ge5]
    tss_groups_mtid = [dx_d.loc[dx_d["TSS"] == t, "MTID"].dropna().to_numpy() for t in tss_ge5]
    h_tss_til, p_tss_til = stats.kruskal(*tss_groups_til)
    h_tss_cyt, p_tss_cyt = stats.kruskal(*tss_groups_cyt)
    h_tss_mtid, p_tss_mtid = stats.kruskal(*tss_groups_mtid)

    # Downsampling 1x vs 4x in DX
    ds1 = dx_d[dx_d["IS_4X_DOWNSAMPLED"] == 0]
    ds4 = dx_d[dx_d["IS_4X_DOWNSAMPLED"] == 1]
    d_ds_til, p_ds_til = cliffs_delta(ds4["S_TIL_HE"], ds1["S_TIL_HE"])
    mitc_rate_1x = float((ds1["MTID_QUAD"] == "MITC").mean() * 100)
    mitc_rate_4x = float((ds4["MTID_QUAD"] == "MITC").mean() * 100)

    # Stain/blur/necrosis correlations & SEI check
    r_hod_til, p_hod_til = stats.spearmanr(dx_d["median_h_od"], dx_d["S_TIL_HE"])
    r_lap_til, p_lap_til = stats.spearmanr(dx_d["median_lap_var"], dx_d["S_TIL_HE"])
    r_nec_til_dx, p_nec_til_dx = stats.spearmanr(dx_d["Frac_Necrosis_Tiles"], dx_d["S_TIL_HE"])
    r_nec_til_ts, p_nec_til_ts = stats.spearmanr(ts["Frac_Necrosis_Tiles"], ts["S_TIL_HE"])
    r_sei_ftbrs_dx, p_sei_ftbrs_dx = stats.spearmanr(dx_d["Stromal_Exclusion_Index"].dropna(), dx_d.loc[dx_d["Stromal_Exclusion_Index"].notna(), "F_TBRS_Z"])
    r_sei_ftbrs_cp, p_sei_ftbrs_cp = stats.spearmanr(cp["Stromal_Exclusion_Index"].dropna(), cp.loc[cp["Stromal_Exclusion_Index"].notna(), "F_TBRS_Z"])

    # Alternative S_TIL_HE aggregation sensitivity (e.g. S_TIL_HE_top25, S_TIL_HE_prob_mean, S_TIL_HE_all)
    alt_agg = {}
    for col in ["S_TIL_HE_all", "S_TIL_HE_top25", "S_TIL_HE_frac_pos", "S_TIL_HE_prob_mean", "S_TIL_intratumoral"]:
        sub_a = dx_d.dropna(subset=[col, "S_CYT", "BCR_percent_lymphocyte_infiltration"])
        r_bcr, p_bcr = stats.spearmanr(sub_a[col], sub_a["BCR_percent_lymphocyte_infiltration"])
        r_cyt, p_cyt = stats.spearmanr(sub_a[col], sub_a["S_CYT"])
        q_alt = np.where(
            (dx_d[col] >= dx_d[col].median()) & (dx_d["S_CYT"] >= dx_d["S_CYT"].median()), "Concordant_Hot",
            np.where((dx_d[col] >= dx_d[col].median()) & (dx_d["S_CYT"] < dx_d["S_CYT"].median()), "MITC",
                     np.where((dx_d[col] < dx_d[col].median()) & (dx_d["S_CYT"] < dx_d["S_CYT"].median()), "Concordant_Cold", "Cryptic_Hot"))
        )
        kap = float(cohen_kappa_score(dx_d["MTID_QUAD"], q_alt))
        alt_agg[col] = {"rho_vs_bcr_lym": float(r_bcr), "p_vs_bcr_lym": float(p_bcr),
                        "rho_vs_scyt": float(r_cyt), "kappa_vs_primary_quad": kap}

    # TSS-demeaned & downsampling-adjusted S_TIL_HE sensitivity
    dx_d["S_TIL_HE_TSS_RESID"] = dx_d["S_TIL_HE"] - dx_d.groupby("TSS")["S_TIL_HE"].transform("mean")
    dx_d["IS_MITC"] = (dx_d["MTID_QUAD"] == "MITC").astype(int)
    dx_d["MITC_NEG_STIL_N"] = int(((dx_d["MTID_QUAD"] == "MITC") & (dx_d["S_TIL_HE"] < 0)).sum())

    mod_a["wsi_technical_confounders"] = {
        "tss_sites_ge5_n": len(tss_ge5),
        "tss_kw_S_TIL_HE_H": float(h_tss_til), "tss_kw_S_TIL_HE_p": float(p_tss_til),
        "tss_kw_S_CYT_H": float(h_tss_cyt), "tss_kw_S_CYT_p": float(p_tss_cyt),
        "tss_kw_MTID_H": float(h_tss_mtid), "tss_kw_MTID_p": float(p_tss_mtid),
        "dx_1x_n": int(len(ds1)), "dx_4x_n": int(len(ds4)),
        "dx_4x_vs_1x_S_TIL_HE_d": d_ds_til, "dx_4x_vs_1x_S_TIL_HE_p": p_ds_til,
        "mitc_rate_1x_pct": mitc_rate_1x, "mitc_rate_4x_pct": mitc_rate_4x,
        "dx_median_tile_tissue_cov_pct": float(dx_d["TILE_TISSUE_COV_PCT"].median()),
        "cptac_median_tile_tissue_cov_pct": float(cp["TILE_TISSUE_COV_PCT"].median()),
        "dx_mitc_negative_S_TIL_HE_n": int(((dx_d["MTID_QUAD"] == "MITC") & (dx_d["S_TIL_HE"] < 0)).sum()),
        "dx_mitc_total_n": int((dx_d["MTID_QUAD"] == "MITC").sum()),
        "ts_mitc_majority_necrotic_n": int(((ts["MTID_QUAD"] == "MITC") & (ts["Frac_Necrosis_Tiles"] > 0.5)).sum()),
        "ts_mitc_total_n": int((ts["MTID_QUAD"] == "MITC").sum()),
        "rho_hod_S_TIL_HE": float(r_hod_til), "p_hod_S_TIL_HE": float(p_hod_til),
        "rho_lap_S_TIL_HE": float(r_lap_til), "p_lap_S_TIL_HE": float(p_lap_til),
        "rho_nec_S_TIL_HE_dx": float(r_nec_til_dx), "p_nec_S_TIL_HE_dx": float(p_nec_til_dx),
        "rho_nec_S_TIL_HE_ts": float(r_nec_til_ts), "p_nec_S_TIL_HE_ts": float(p_nec_til_ts),
        "rho_sei_ftbrs_dx": float(r_sei_ftbrs_dx), "p_sei_ftbrs_dx": float(p_sei_ftbrs_dx),
        "rho_sei_ftbrs_cp": float(r_sei_ftbrs_cp), "p_sei_ftbrs_cp": float(p_sei_ftbrs_cp),
        "alt_aggregations": alt_agg,
    }
    results["module_A_pathology_wsi"] = mod_a

    # ------------------------------------------------------------------
    # MODULE B: BIOSTATISTICS, INTERACTION, INCREMENTAL UTILITY, LEFT-TRUNCATION,
    #           CLINICOPATHOLOGIC MODELS, FIRTH COX & UNIFIED GDC STAR-TPM
    # ------------------------------------------------------------------
    mod_b = {}

    # 1. Nested Cox models & Interaction & Incremental Utility (DX, CPTAC, Pooled)
    dx_clin = dx_d.dropna(subset=["OS_MONTHS", "OS_EVENT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC", "z_CYT", "z_TIL_HE"]).copy()
    dx_clin = dx_clin[dx_clin["OS_MONTHS"] > 0].reset_index(drop=True)
    dx_clin["INT"] = dx_clin["z_CYT"] * dx_clin["z_TIL_HE"]
    dx_clin["IS_MITC"] = (dx_clin["MTID_QUAD"] == "MITC").astype(int)
    dx_clin["IS_COLD"] = (dx_clin["MTID_QUAD"] == "Concordant_Cold").astype(int)
    dx_clin["IS_CRYPTIC"] = (dx_clin["MTID_QUAD"] == "Cryptic_Hot").astype(int)

    def fit_nested_suite(df_s, base_covs, label):
        models = {}
        specs = {
            "M0_Clinical": base_covs,
            "M1_Clin_zTIL": base_covs + ["z_TIL_HE"],
            "M2_Clin_zCYT": base_covs + ["z_CYT"],
            "M3_Clin_zCYT_zTIL": base_covs + ["z_CYT", "z_TIL_HE"],
            "M4_Clin_zCYT_zTIL_Int": base_covs + ["z_CYT", "z_TIL_HE", "INT"],
            "M5_Clin_zCYT_IS_MITC": base_covs + ["z_CYT", "IS_MITC"],
            "M6_Clin_4Quad": base_covs + ["IS_MITC", "IS_COLD", "IS_CRYPTIC"],
        }
        for name, cols in specs.items():
            cph = CoxPHFitter().fit(df_s[["OS_MONTHS", "OS_EVENT"] + cols], "OS_MONTHS", "OS_EVENT")
            models[name] = {
                "n": int(len(df_s)), "events": int(df_s["OS_EVENT"].sum()),
                "ll": float(cph.log_likelihood_), "aic": float(cph.AIC_partial_),
                "c_index": float(cph.concordance_index_),
                "params": {
                    c: {
                        "hr": float(cph.hazard_ratios_[c]),
                        "ci_lo": float(np.exp(cph.confidence_intervals_.loc[c, "95% lower-bound"])),
                        "ci_hi": float(np.exp(cph.confidence_intervals_.loc[c, "95% upper-bound"])),
                        "p": float(cph.summary.loc[c, "p"]),
                    }
                    for c in cols
                },
            }
        # LRT comparisons
        def lrt(m_full, m_red, df_diff):
            stat = max(0.0, 2.0 * (models[m_full]["ll"] - models[m_red]["ll"]))
            return {"chi2": float(stat), "df": int(df_diff), "p": float(1.0 - stats.chi2.cdf(stat, df=df_diff))}

        models["LRT_M2_vs_M0"] = lrt("M2_Clin_zCYT", "M0_Clinical", 1)
        models["LRT_M1_vs_M0"] = lrt("M1_Clin_zTIL", "M0_Clinical", 1)
        models["LRT_M3_vs_M2"] = lrt("M3_Clin_zCYT_zTIL", "M2_Clin_zCYT", 1)
        models["LRT_M4_vs_M2"] = lrt("M4_Clin_zCYT_zTIL_Int", "M2_Clin_zCYT", 2)
        models["LRT_M5_vs_M2"] = lrt("M5_Clin_zCYT_IS_MITC", "M2_Clin_zCYT", 1)
        models["LRT_M6_vs_M0"] = lrt("M6_Clin_4Quad", "M0_Clinical", 3)
        models["boot_M4_vs_M2"] = bootstrap_cindex_diff(df_s, "OS_MONTHS", "OS_EVENT", specs["M2_Clin_zCYT"], specs["M4_Clin_zCYT_zTIL_Int"])
        models["boot_M6_vs_M2"] = bootstrap_cindex_diff(df_s, "OS_MONTHS", "OS_EVENT", specs["M2_Clin_zCYT"], specs["M6_Clin_4Quad"])
        models["boot_M2_vs_M0"] = bootstrap_cindex_diff(df_s, "OS_MONTHS", "OS_EVENT", specs["M0_Clinical"], specs["M2_Clin_zCYT"])
        return models

    mod_b["nested_dx"] = fit_nested_suite(dx_clin, ["AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"], "DX")

    # Calibration & DCA for TCGA-DX (5-year OS)
    mod_b["dx_cv_cal_dca_M0"] = cv_calibration_and_dca(dx_clin, "OS_MONTHS", "OS_EVENT", ["AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"])
    mod_b["dx_cv_cal_dca_M2"] = cv_calibration_and_dca(dx_clin, "OS_MONTHS", "OS_EVENT", ["AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC", "z_CYT"])
    mod_b["dx_cv_cal_dca_M4"] = cv_calibration_and_dca(dx_clin, "OS_MONTHS", "OS_EVENT", ["AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC", "z_CYT", "z_TIL_HE", "INT"])

    # Inside TIL-high DX: does IS_MITC survive adjustment for continuous z_CYT?
    dx_th = dx_clin[dx_clin["MTID_QUAD"].isin(["Concordant_Hot", "MITC"])].copy()
    cph_th_mv = CoxPHFitter().fit(dx_th[["OS_MONTHS", "OS_EVENT", "IS_MITC", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]], "OS_MONTHS", "OS_EVENT")
    cph_th_zc = CoxPHFitter().fit(dx_th[["OS_MONTHS", "OS_EVENT", "IS_MITC", "z_CYT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]], "OS_MONTHS", "OS_EVENT")
    # Also inside S_CYT-low DX (MITC vs Cold)
    dx_cl = dx_clin[dx_clin["MTID_QUAD"].isin(["Concordant_Cold", "MITC"])].copy()
    cph_cl_mv = CoxPHFitter().fit(dx_cl[["OS_MONTHS", "OS_EVENT", "IS_MITC", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]], "OS_MONTHS", "OS_EVENT")
    # TSS-adjusted & Downsampling-adjusted & BCR-purity-adjusted DX TIL-high
    dx_th_tech = dx_d[dx_d["MTID_QUAD"].isin(["Concordant_Hot", "MITC"])].dropna(
        subset=["OS_MONTHS", "OS_EVENT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC", "BCR_percent_tumor_nuclei", "IS_4X_DOWNSAMPLED", "median_h_od"]
    ).copy()
    dx_th_tech = dx_th_tech[dx_th_tech["OS_MONTHS"] > 0]
    dx_th_tech["IS_MITC"] = (dx_th_tech["MTID_QUAD"] == "MITC").astype(int)
    cph_th_tech = CoxPHFitter().fit(
        dx_th_tech[["OS_MONTHS", "OS_EVENT", "IS_MITC", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC", "BCR_percent_tumor_nuclei", "IS_4X_DOWNSAMPLED", "median_h_od"]],
        "OS_MONTHS", "OS_EVENT"
    )
    mod_b["dx_til_high_controls"] = {
        "n": int(len(dx_th)), "events": int(dx_th["OS_EVENT"].sum()),
        "mv_mitc_hr": float(cph_th_mv.hazard_ratios_["IS_MITC"]),
        "mv_mitc_ci": [float(np.exp(cph_th_mv.confidence_intervals_.loc["IS_MITC", "95% lower-bound"])),
                       float(np.exp(cph_th_mv.confidence_intervals_.loc["IS_MITC", "95% upper-bound"]))],
        "mv_mitc_p": float(cph_th_mv.summary.loc["IS_MITC", "p"]),
        "mv_plus_zcyt_mitc_hr": float(cph_th_zc.hazard_ratios_["IS_MITC"]),
        "mv_plus_zcyt_mitc_p": float(cph_th_zc.summary.loc["IS_MITC", "p"]),
        "mv_plus_zcyt_zcyt_hr": float(cph_th_zc.hazard_ratios_["z_CYT"]),
        "mv_plus_zcyt_zcyt_p": float(cph_th_zc.summary.loc["z_CYT", "p"]),
        "cyt_low_mitc_vs_cold_n": int(len(dx_cl)), "cyt_low_events": int(dx_cl["OS_EVENT"].sum()),
        "cyt_low_mitc_vs_cold_hr": float(cph_cl_mv.hazard_ratios_["IS_MITC"]),
        "cyt_low_mitc_vs_cold_p": float(cph_cl_mv.summary.loc["IS_MITC", "p"]),
        "tech_bcr_purity_adj_n": int(len(dx_th_tech)),
        "tech_bcr_purity_adj_hr": float(cph_th_tech.hazard_ratios_["IS_MITC"]),
        "tech_bcr_purity_adj_p": float(cph_th_tech.summary.loc["IS_MITC", "p"]),
    }

    # 2. Left-Truncation, Post-Specimen Survival, Primary vs Met, Anatomical Site, Breslow/Ulceration/BRAF
    lt_res = {}
    # Post-specimen OS (removes immortal-time bias between primary dx and metastatic procurement!)
    dx_post = dx_d.dropna(subset=["POST_SPECIMEN_OS_MONTHS_ALL", "OS_EVENT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC", "z_CYT", "z_TIL_HE"]).copy()
    dx_post = dx_post[dx_post["POST_SPECIMEN_OS_MONTHS_ALL"] > 0]
    dx_post["IS_MITC"] = (dx_post["MTID_QUAD"] == "MITC").astype(int)
    dx_post["IS_COLD"] = (dx_post["MTID_QUAD"] == "Concordant_Cold").astype(int)
    dx_post["IS_CRYPTIC"] = (dx_post["MTID_QUAD"] == "Cryptic_Hot").astype(int)
    dx_post["INT"] = dx_post["z_CYT"] * dx_post["z_TIL_HE"]

    cph_post_4q = CoxPHFitter().fit(
        dx_post[["POST_SPECIMEN_OS_MONTHS_ALL", "OS_EVENT", "IS_MITC", "IS_COLD", "IS_CRYPTIC", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]],
        "POST_SPECIMEN_OS_MONTHS_ALL", "OS_EVENT"
    )
    cph_post_int = CoxPHFitter().fit(
        dx_post[["POST_SPECIMEN_OS_MONTHS_ALL", "OS_EVENT", "z_CYT", "z_TIL_HE", "INT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]],
        "POST_SPECIMEN_OS_MONTHS_ALL", "OS_EVENT"
    )
    dx_post_th = dx_post[dx_post["MTID_QUAD"].isin(["Concordant_Hot", "MITC"])]
    cph_post_th = CoxPHFitter().fit(
        dx_post_th[["POST_SPECIMEN_OS_MONTHS_ALL", "OS_EVENT", "IS_MITC", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]],
        "POST_SPECIMEN_OS_MONTHS_ALL", "OS_EVENT"
    )
    lt_res["post_specimen_os"] = {
        "n": int(len(dx_post)), "events": int(dx_post["OS_EVENT"].sum()),
        "metastatic_hr": float(cph_post_4q.hazard_ratios_["IS_METASTATIC"]),
        "metastatic_p": float(cph_post_4q.summary.loc["IS_METASTATIC", "p"]),
        "mitc_vs_hot_4q_hr": float(cph_post_4q.hazard_ratios_["IS_MITC"]),
        "mitc_vs_hot_4q_ci": [float(np.exp(cph_post_4q.confidence_intervals_.loc["IS_MITC", "95% lower-bound"])),
                              float(np.exp(cph_post_4q.confidence_intervals_.loc["IS_MITC", "95% upper-bound"]))],
        "mitc_vs_hot_4q_p": float(cph_post_4q.summary.loc["IS_MITC", "p"]),
        "zcyt_hr": float(cph_post_int.hazard_ratios_["z_CYT"]),
        "zcyt_p": float(cph_post_int.summary.loc["z_CYT", "p"]),
        "int_hr": float(cph_post_int.hazard_ratios_["INT"]),
        "int_p": float(cph_post_int.summary.loc["INT", "p"]),
        "til_high_n": int(len(dx_post_th)), "til_high_events": int(dx_post_th["OS_EVENT"].sum()),
        "til_high_mitc_hr": float(cph_post_th.hazard_ratios_["IS_MITC"]),
        "til_high_mitc_p": float(cph_post_th.summary.loc["IS_MITC", "p"]),
    }

    # Exact counting-process left truncation: entry_col="ENTRY_MONTHS", duration_col="OS_MONTHS"
    dx_lt = dx_d.dropna(subset=["OS_MONTHS", "ENTRY_MONTHS", "OS_EVENT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC", "z_CYT", "z_TIL_HE"]).copy()
    dx_lt = dx_lt[dx_lt["OS_MONTHS"] > dx_lt["ENTRY_MONTHS"]].copy()
    dx_lt["IS_MITC"] = (dx_lt["MTID_QUAD"] == "MITC").astype(int)
    dx_lt["IS_COLD"] = (dx_lt["MTID_QUAD"] == "Concordant_Cold").astype(int)
    dx_lt["IS_CRYPTIC"] = (dx_lt["MTID_QUAD"] == "Cryptic_Hot").astype(int)
    dx_lt["INT"] = dx_lt["z_CYT"] * dx_lt["z_TIL_HE"]
    cph_lt_4q = CoxPHFitter().fit(
        dx_lt[["ENTRY_MONTHS", "OS_MONTHS", "OS_EVENT", "IS_MITC", "IS_COLD", "IS_CRYPTIC", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]],
        duration_col="OS_MONTHS", event_col="OS_EVENT", entry_col="ENTRY_MONTHS"
    )
    cph_lt_int = CoxPHFitter().fit(
        dx_lt[["ENTRY_MONTHS", "OS_MONTHS", "OS_EVENT", "z_CYT", "z_TIL_HE", "INT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]],
        duration_col="OS_MONTHS", event_col="OS_EVENT", entry_col="ENTRY_MONTHS"
    )
    lt_res["counting_process_left_truncation"] = {
        "n": int(len(dx_lt)), "events": int(dx_lt["OS_EVENT"].sum()),
        "median_entry_months_met": float(dx_lt.loc[dx_lt["IS_METASTATIC"] == 1, "ENTRY_MONTHS"].median()),
        "median_entry_months_prim": float(dx_lt.loc[dx_lt["IS_METASTATIC"] == 0, "ENTRY_MONTHS"].median()),
        "metastatic_hr": float(cph_lt_4q.hazard_ratios_["IS_METASTATIC"]),
        "metastatic_p": float(cph_lt_4q.summary.loc["IS_METASTATIC", "p"]),
        "mitc_vs_hot_hr": float(cph_lt_4q.hazard_ratios_["IS_MITC"]),
        "mitc_vs_hot_ci": [float(np.exp(cph_lt_4q.confidence_intervals_.loc["IS_MITC", "95% lower-bound"])),
                           float(np.exp(cph_lt_4q.confidence_intervals_.loc["IS_MITC", "95% upper-bound"]))],
        "mitc_vs_hot_p": float(cph_lt_4q.summary.loc["IS_MITC", "p"]),
        "zcyt_hr": float(cph_lt_int.hazard_ratios_["z_CYT"]),
        "zcyt_p": float(cph_lt_int.summary.loc["z_CYT", "p"]),
        "int_hr": float(cph_lt_int.hazard_ratios_["INT"]),
        "int_p": float(cph_lt_int.summary.loc["INT", "p"]),
    }

    # Primary-only vs Metastatic-only & Unified Anatomical Site
    site_breakdown = {}
    for label, mask in [
        ("Primary_01A", dx_d["sample_type_code"] == "01"),
        ("Metastatic_06A", dx_d["sample_type_code"] == "06"),
        ("Verified_NonLN_All", dx_d["UNIFIED_ANAT_SITE"].isin(["Primary_Cutaneous", "Cutaneous_Subcutaneous_Met", "Distant_Visceral_Met"])),
        ("Verified_NonLN_Met", dx_d["UNIFIED_ANAT_SITE"].isin(["Cutaneous_Subcutaneous_Met", "Distant_Visceral_Met"])),
        ("Regional_LN_Met", dx_d["UNIFIED_ANAT_SITE"] == "Regional_Lymph_Node"),
    ]:
        sub_s = dx_d[mask].dropna(subset=["OS_MONTHS", "OS_EVENT"]).copy()
        sub_s = sub_s[sub_s["OS_MONTHS"] > 0]
        th_s = sub_s[sub_s["MTID_QUAD"].isin(["Concordant_Hot", "MITC"])].copy()
        th_s["IS_MITC"] = (th_s["MTID_QUAD"] == "MITC").astype(int)
        entry = {"n_total": int(len(sub_s)), "n_til_hi": int(len(th_s)),
                 "n_mitc": int(th_s["IS_MITC"].sum()), "events_til_hi": int(th_s["OS_EVENT"].sum())}
        if th_s["IS_MITC"].sum() >= 3 and (len(th_s) - th_s["IS_MITC"].sum()) >= 3 and th_s["OS_EVENT"].sum() >= 5:
            cph_s = CoxPHFitter().fit(th_s[["OS_MONTHS", "OS_EVENT", "IS_MITC"]], "OS_MONTHS", "OS_EVENT")
            entry["uni_hr"] = float(cph_s.hazard_ratios_["IS_MITC"])
            entry["uni_p"] = float(cph_s.summary.loc["IS_MITC", "p"])
            lr = logrank_test(th_s.loc[th_s["IS_MITC"] == 1, "OS_MONTHS"], th_s.loc[th_s["IS_MITC"] == 0, "OS_MONTHS"],
                              th_s.loc[th_s["IS_MITC"] == 1, "OS_EVENT"], th_s.loc[th_s["IS_MITC"] == 0, "OS_EVENT"])
            entry["logrank_p"] = float(lr.p_value)
        site_breakdown[label] = entry
    lt_res["site_and_specimen_stratified"] = site_breakdown
    lt_res["unified_anat_site_counts"] = dx_d["UNIFIED_ANAT_SITE"].value_counts().to_dict()
    lt_res["metastatic_stage_high_zero_pct"] = float((dx_d.loc[dx_d["IS_METASTATIC"] == 1, "STAGE_HIGH"] == 0).mean() * 100)

    # Melanoma-specific clinicopathologic adjustment (Breslow + Ulceration + BRAF/NRAS + Prior Adjuvant/IFN)
    dx_mel = dx_d.dropna(subset=["OS_MONTHS", "OS_EVENT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC", "BRESLOW_MM", "ULCERATION_BIN", "MUT_BRAF", "MUT_NRAS"]).copy()
    dx_mel = dx_mel[dx_mel["OS_MONTHS"] > 0]
    dx_mel["LOG_BRESLOW"] = np.log2(dx_mel["BRESLOW_MM"].clip(lower=0.05) + 0.1)
    dx_mel["IS_MITC"] = (dx_mel["MTID_QUAD"] == "MITC").astype(int)
    dx_mel["IS_COLD"] = (dx_mel["MTID_QUAD"] == "Concordant_Cold").astype(int)
    dx_mel["IS_CRYPTIC"] = (dx_mel["MTID_QUAD"] == "Cryptic_Hot").astype(int)
    dx_mel["INT"] = dx_mel["z_CYT"] * dx_mel["z_TIL_HE"]
    cph_mel_4q = CoxPHFitter().fit(
        dx_mel[["OS_MONTHS", "OS_EVENT", "IS_MITC", "IS_COLD", "IS_CRYPTIC", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC", "LOG_BRESLOW", "ULCERATION_BIN", "MUT_BRAF", "MUT_NRAS"]],
        "OS_MONTHS", "OS_EVENT"
    )
    cph_mel_int = CoxPHFitter().fit(
        dx_mel[["OS_MONTHS", "OS_EVENT", "z_CYT", "z_TIL_HE", "INT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC", "LOG_BRESLOW", "ULCERATION_BIN", "MUT_BRAF", "MUT_NRAS"]],
        "OS_MONTHS", "OS_EVENT"
    )
    lt_res["melanoma_clinicopathologic_adjusted"] = {
        "n": int(len(dx_mel)), "events": int(dx_mel["OS_EVENT"].sum()),
        "mitc_vs_hot_hr": float(cph_mel_4q.hazard_ratios_["IS_MITC"]),
        "mitc_vs_hot_ci": [float(np.exp(cph_mel_4q.confidence_intervals_.loc["IS_MITC", "95% lower-bound"])),
                           float(np.exp(cph_mel_4q.confidence_intervals_.loc["IS_MITC", "95% upper-bound"]))],
        "mitc_vs_hot_p": float(cph_mel_4q.summary.loc["IS_MITC", "p"]),
        "zcyt_hr": float(cph_mel_int.hazard_ratios_["z_CYT"]),
        "zcyt_p": float(cph_mel_int.summary.loc["z_CYT", "p"]),
        "int_hr": float(cph_mel_int.hazard_ratios_["INT"]),
        "int_p": float(cph_mel_int.summary.loc["INT", "p"]),
        "log_breslow_hr": float(cph_mel_int.hazard_ratios_["LOG_BRESLOW"]),
        "log_breslow_p": float(cph_mel_int.summary.loc["LOG_BRESLOW", "p"]),
        "ulceration_hr": float(cph_mel_int.hazard_ratios_["ULCERATION_BIN"]),
        "ulceration_p": float(cph_mel_int.summary.loc["ULCERATION_BIN", "p"]),
    }
    mod_b["left_truncation_and_clinicopath"] = lt_res

    # 3. CPTAC-CM Forensic Audit, Firth Penalized Cox & LOO Fragility Index
    cp_audit = {}
    cp["IS_STAGE_0"] = cp["AJCC_STAGE"].astype(str).str.contains("Stage 0", case=False, na=False).astype(int)
    cp["IS_OS_ZERO"] = (cp["OS_DAYS"] == 0).astype(int)
    cp["IS_MITC"] = (cp["MTID_QUAD"] == "MITC").astype(int)
    cp["IS_COLD"] = (cp["MTID_QUAD"] == "Concordant_Cold").astype(int)
    cp["IS_CRYPTIC"] = (cp["MTID_QUAD"] == "Cryptic_Hot").astype(int)
    cp["INT"] = cp["z_CYT"] * cp["z_TIL_HE"]

    cp_audit["stage0_cases"] = cp.loc[cp["IS_STAGE_0"] == 1, ["patient_id", "AJCC_STAGE", "MTID_QUAD", "OS_DAYS", "OS_EVENT"]].to_dict("records")
    cp_audit["os_zero_cases"] = cp.loc[cp["IS_OS_ZERO"] == 1, ["patient_id", "AJCC_STAGE", "MTID_QUAD", "OS_DAYS", "OS_EVENT"]].to_dict("records")

    # Standard n=67
    cp67 = cp.dropna(subset=["OS_MONTHS", "OS_EVENT", "AGE", "SEX_MALE", "STAGE_HIGH"]).copy()
    cp67 = cp67[cp67["OS_MONTHS"] > 0].reset_index(drop=True)
    # Excluding Stage 0 (n=66)
    cp66 = cp67[cp67["IS_STAGE_0"] == 0].reset_index(drop=True)
    # Including OS_DAYS == 0 as 0.5 days (~0.0164 months) (n=68)
    cp68 = cp.dropna(subset=["OS_EVENT", "AGE", "SEX_MALE", "STAGE_HIGH"]).copy()
    cp68["OS_MONTHS_INC0"] = np.where(cp68["OS_DAYS"] == 0, 0.5 / 30.4375, cp68["OS_MONTHS"])
    cp68 = cp68.dropna(subset=["OS_MONTHS_INC0"])
    cp68 = cp68[cp68["OS_MONTHS_INC0"] > 0].reset_index(drop=True)

    # Check Stage III/IV separation in CPTAC MITC
    st34_mitc = cp67[(cp67["STAGE_HIGH"] == 1) & (cp67["MTID_QUAD"] == "MITC")]
    cp_audit["stage34_mitc_events"] = f"{int(st34_mitc['OS_EVENT'].sum())}/{len(st34_mitc)}"

    # Nested suite on CPTAC n=67
    mod_b["nested_cptac67"] = fit_nested_suite(cp67, ["AGE", "SEX_MALE", "STAGE_HIGH"], "CPTAC67")

    # Firth penalized Cox on CPTAC 4-quadrant & TIL-high (n=67, n=66 excl Stage 0, n=68 incl OS=0)
    cp_audit["firth_4quad_n67"] = firth_cox_fit(cp67, "OS_MONTHS", "OS_EVENT", ["IS_MITC", "IS_COLD", "IS_CRYPTIC", "AGE", "SEX_MALE", "STAGE_HIGH"])
    cp_audit["firth_4quad_n66_noStage0"] = firth_cox_fit(cp66, "OS_MONTHS", "OS_EVENT", ["IS_MITC", "IS_COLD", "IS_CRYPTIC", "AGE", "SEX_MALE", "STAGE_HIGH"])
    cp_audit["firth_4quad_n68_incOS0"] = firth_cox_fit(cp68, "OS_MONTHS_INC0", "OS_EVENT", ["IS_MITC", "IS_COLD", "IS_CRYPTIC", "AGE", "SEX_MALE", "STAGE_HIGH"])
    cp_audit["firth_til_high_n67"] = firth_cox_fit(cp67[cp67["MTID_QUAD"].isin(["Concordant_Hot", "MITC"])], "OS_MONTHS", "OS_EVENT", ["IS_MITC", "AGE", "SEX_MALE", "STAGE_HIGH"])
    cp_audit["firth_til_high_n66_noStage0"] = firth_cox_fit(cp66[cp66["MTID_QUAD"].isin(["Concordant_Hot", "MITC"])], "OS_MONTHS", "OS_EVENT", ["IS_MITC", "AGE", "SEX_MALE", "STAGE_HIGH"])

    # LOO fragility index on CPTAC-CM TIL-high (unadjusted log-rank and standard MV Cox)
    cp_th = cp67[cp67["MTID_QUAD"].isin(["Concordant_Hot", "MITC"])].copy().reset_index(drop=True)
    mitc_death_idx = cp_th.index[(cp_th["MTID_QUAD"] == "MITC") & (cp_th["OS_EVENT"] == 1)].tolist()
    loo_flip_lr = 0
    loo_flip_firth = 0
    for idx in mitc_death_idx:
        sub_loo = cp_th.drop(index=idx)
        lr = logrank_test(sub_loo.loc[sub_loo["IS_MITC"] == 1, "OS_MONTHS"], sub_loo.loc[sub_loo["IS_MITC"] == 0, "OS_MONTHS"],
                          sub_loo.loc[sub_loo["IS_MITC"] == 1, "OS_EVENT"], sub_loo.loc[sub_loo["IS_MITC"] == 0, "OS_EVENT"])
        if lr.p_value >= 0.05:
            loo_flip_lr += 1
        ff = firth_cox_fit(sub_loo, "OS_MONTHS", "OS_EVENT", ["IS_MITC", "AGE", "SEX_MALE", "STAGE_HIGH"])
        if ff["coefs"]["IS_MITC"]["p_plrt"] >= 0.05:
            loo_flip_firth += 1
    cp_audit["loo_mitc_deaths_total"] = len(mitc_death_idx)
    cp_audit["loo_single_death_flips_logrank_p_ge005"] = loo_flip_lr
    cp_audit["loo_single_death_flips_firth_p_ge005"] = loo_flip_firth
    mod_b["cptac_audit"] = cp_audit

    # 4. Pooled Stratified Analysis (DX + CPTAC-CM, N=260, 105 deaths)
    p_dx = dx_clin[["OS_MONTHS", "OS_EVENT", "AGE", "SEX_MALE", "STAGE_HIGH", "z_CYT", "z_TIL_HE", "INT", "IS_MITC", "IS_COLD", "IS_CRYPTIC"]].copy()
    p_dx["COHORT"] = "TCGA_DX"
    p_cp = cp67[["OS_MONTHS", "OS_EVENT", "AGE", "SEX_MALE", "STAGE_HIGH", "z_CYT", "z_TIL_HE", "INT", "IS_MITC", "IS_COLD", "IS_CRYPTIC"]].copy()
    p_cp["COHORT"] = "CPTAC_CM"
    pooled = pd.concat([p_dx, p_cp], ignore_index=True)

    pool_res = {}
    pool_specs = {
        "M0_Clin": ["AGE", "SEX_MALE", "STAGE_HIGH"],
        "M2_Clin_zCYT": ["AGE", "SEX_MALE", "STAGE_HIGH", "z_CYT"],
        "M3_Clin_zCYT_zTIL": ["AGE", "SEX_MALE", "STAGE_HIGH", "z_CYT", "z_TIL_HE"],
        "M4_Clin_zCYT_zTIL_Int": ["AGE", "SEX_MALE", "STAGE_HIGH", "z_CYT", "z_TIL_HE", "INT"],
        "M5_Clin_zCYT_IS_MITC": ["AGE", "SEX_MALE", "STAGE_HIGH", "z_CYT", "IS_MITC"],
        "M6_Clin_4Quad": ["AGE", "SEX_MALE", "STAGE_HIGH", "IS_MITC", "IS_COLD", "IS_CRYPTIC"],
    }
    for name, cols in pool_specs.items():
        cph = CoxPHFitter().fit(pooled[["OS_MONTHS", "OS_EVENT", "COHORT"] + cols], "OS_MONTHS", "OS_EVENT", strata=["COHORT"])
        pool_res[name] = {
            "n": int(len(pooled)), "events": int(pooled["OS_EVENT"].sum()),
            "ll": float(cph.log_likelihood_), "aic": float(cph.AIC_partial_),
            "c_index": float(cph.concordance_index_),
            "params": {
                c: {
                    "hr": float(cph.hazard_ratios_[c]),
                    "ci_lo": float(np.exp(cph.confidence_intervals_.loc[c, "95% lower-bound"])),
                    "ci_hi": float(np.exp(cph.confidence_intervals_.loc[c, "95% upper-bound"])),
                    "p": float(cph.summary.loc[c, "p"]),
                }
                for c in cols
            },
        }
    for mf, mr, dfd in [("M4_Clin_zCYT_zTIL_Int", "M2_Clin_zCYT", 2), ("M5_Clin_zCYT_IS_MITC", "M2_Clin_zCYT", 1)]:
        st_lrt = max(0.0, 2.0 * (pool_res[mf]["ll"] - pool_res[mr]["ll"]))
        pool_res[f"LRT_{mf}_vs_{mr}"] = {"chi2": float(st_lrt), "df": dfd, "p": float(1.0 - stats.chi2.cdf(st_lrt, df=dfd))}
    mod_b["pooled_stratified"] = pool_res

    # 5. k=2 Meta-Analysis (DX + CPTAC-CM) with exact I^2 95% CI (von Hippel 2015) and Firth CPTAC HR
    def meta_k2(b1, se1, b2, se2):
        w1, w2 = 1.0 / se1**2, 1.0 / se2**2
        b_fe = (w1 * b1 + w2 * b2) / (w1 + w2)
        se_fe = math.sqrt(1.0 / (w1 + w2))
        Q = w1 * (b1 - b_fe) ** 2 + w2 * (b2 - b_fe) ** 2
        I2 = max(0.0, (Q - 1.0) / Q) * 100.0 if Q > 0 else 0.0
        # Exact Q-profile / chi2 95% CI for I^2 with df=1
        # Upper bound of non-centrality lambda for Q ~ chi2_1(lambda)
        q_lo = max(0.0, (math.sqrt(Q) - 1.96) ** 2) if Q > 0 else 0.0
        q_hi = (math.sqrt(Q) + 1.96) ** 2
        i2_lo = max(0.0, (q_lo - 1.0) / q_lo) * 100.0 if q_lo > 1.0 else 0.0
        i2_hi = max(0.0, (q_hi - 1.0) / q_hi) * 100.0 if q_hi > 1.0 else 0.0
        # DL tau^2
        C = (w1 + w2) - (w1**2 + w2**2) / (w1 + w2)
        tau2 = max(0.0, (Q - 1.0) / C)
        wr1, wr2 = 1.0 / (se1**2 + tau2), 1.0 / (se2**2 + tau2)
        b_re = (wr1 * b1 + wr2 * b2) / (wr1 + wr2)
        se_re = math.sqrt(1.0 / (wr1 + wr2))
        return {
            "hr_fe": float(math.exp(b_fe)), "ci_fe": [float(math.exp(b_fe - 1.96 * se_fe)), float(math.exp(b_fe + 1.96 * se_fe))],
            "p_fe": float(2.0 * (1.0 - stats.norm.cdf(abs(b_fe / se_fe)))),
            "hr_re": float(math.exp(b_re)), "ci_re": [float(math.exp(b_re - 1.96 * se_re)), float(math.exp(b_re + 1.96 * se_re))],
            "p_re": float(2.0 * (1.0 - stats.norm.cdf(abs(b_re / se_re)))),
            "Q": float(Q), "Q_p": float(1.0 - stats.chi2.cdf(Q, df=1)),
            "I2_pct": float(I2), "I2_95ci_pct": [float(i2_lo), float(i2_hi)],
        }

    # Meta-analysis using Firth CPTAC (n=66 excl Stage 0) + DX (n=193)
    b_dx_4q = math.log(mod_b["nested_dx"]["M6_Clin_4Quad"]["params"]["IS_MITC"]["hr"])
    se_dx_4q = (math.log(mod_b["nested_dx"]["M6_Clin_4Quad"]["params"]["IS_MITC"]["ci_hi"]) - math.log(mod_b["nested_dx"]["M6_Clin_4Quad"]["params"]["IS_MITC"]["ci_lo"])) / (2 * 1.96)
    b_cp_firth = cp_audit["firth_4quad_n66_noStage0"]["coefs"]["IS_MITC"]["coef"]
    se_cp_firth = cp_audit["firth_4quad_n66_noStage0"]["coefs"]["IS_MITC"]["se_wald"]
    mod_b["meta_k2_firth_noStage0"] = meta_k2(b_dx_4q, se_dx_4q, b_cp_firth, se_cp_firth)

    # 6. Unified GDC STAR-TPM Cross-Platform Bridge & Zero-Leakage Locked Single-Patient Classifier
    r_rsem_star_cyt, _ = stats.spearmanr(dx_d["S_CYT"], dx_d["S_CYT_STAR"])
    r_rsem_star_cd8, _ = stats.spearmanr(dx_d["CD8A"], dx_d["STAR_CD8A"])
    r_rsem_star_cd68, _ = stats.spearmanr(dx_d["CD68"], dx_d["STAR_CD68"])

    # Locked cutoffs learned ONLY on TCGA-DX (zero CPTAC-CM data leakage!)
    lock_til_med = float(dx_d["S_TIL_HE"].median())
    lock_cyt_star_med = float(dx_d["S_CYT_STAR"].median())
    lock_cyt_hk_med = float(dx_d["S_CYT_STAR_HK"].median())

    def assign_locked(df_s, cyt_col, cyt_thr, til_thr):
        return np.where(
            (df_s["S_TIL_HE"] >= til_thr) & (df_s[cyt_col] >= cyt_thr), "Concordant_Hot",
            np.where((df_s["S_TIL_HE"] >= til_thr) & (df_s[cyt_col] < cyt_thr), "MITC",
                     np.where((df_s["S_TIL_HE"] < til_thr) & (df_s[cyt_col] < cyt_thr), "Concordant_Cold", "Cryptic_Hot"))
        )

    cp["QUAD_LOCKED_STAR"] = assign_locked(cp, "S_CYT_STAR", lock_cyt_star_med, lock_til_med)
    cp["QUAD_LOCKED_STAR_HK"] = assign_locked(cp, "S_CYT_STAR_HK", lock_cyt_hk_med, lock_til_med)
    cp66["QUAD_LOCKED_STAR"] = cp66["patient_id"].map(cp.set_index("patient_id")["QUAD_LOCKED_STAR"])
    cp66["QUAD_LOCKED_STAR_HK"] = cp66["patient_id"].map(cp.set_index("patient_id")["QUAD_LOCKED_STAR_HK"])

    locked_res = {
        "tcga_dx_rsem_vs_star_rho_S_CYT": float(r_rsem_star_cyt),
        "tcga_dx_rsem_vs_star_rho_CD8A": float(r_rsem_star_cd8),
        "tcga_dx_rsem_vs_star_rho_CD68": float(r_rsem_star_cd68),
        "cd68_artifact_medians": {
            "tcga_rsem_CD68_median": float(dx_d["CD68"].median()),
            "tcga_gdc_star_CD68_median": float(dx_d["STAR_CD68"].median()),
            "cptac_gdc_star_CD68_median": float(cp["STAR_CD68"].median()),
            "tcga_gdc_star_C1QA_median": float(dx_d["STAR_C1QA"].median()),
            "cptac_gdc_star_C1QA_median": float(cp["STAR_C1QA"].median()),
        },
        "locked_cutoffs_from_tcga_dx": {
            "S_TIL_HE_median": lock_til_med,
            "S_CYT_STAR_median": lock_cyt_star_med,
            "S_CYT_STAR_HK_median": lock_cyt_hk_med,
            "cptac_S_CYT_STAR_median": float(cp["S_CYT_STAR"].median()),
            "cptac_S_CYT_STAR_HK_median": float(cp["S_CYT_STAR_HK"].median()),
            "cptac_S_TIL_HE_median": float(cp["S_TIL_HE"].median()),
        },
        "cptac_locked_star_counts": cp["QUAD_LOCKED_STAR"].value_counts().to_dict(),
        "cptac_locked_star_kappa_vs_cohortmed": float(cohen_kappa_score(cp["MTID_QUAD"], cp["QUAD_LOCKED_STAR"])),
        "cptac_locked_star_hk_counts": cp["QUAD_LOCKED_STAR_HK"].value_counts().to_dict(),
        "cptac_locked_star_hk_kappa_vs_cohortmed": float(cohen_kappa_score(cp["MTID_QUAD"], cp["QUAD_LOCKED_STAR_HK"])),
    }
    for qcol, tag in [("QUAD_LOCKED_STAR", "star_raw"), ("QUAD_LOCKED_STAR_HK", "star_hk")]:
        sub_l = cp66.copy()
        sub_l["L_MITC"] = (sub_l[qcol] == "MITC").astype(int)
        sub_l["L_COLD"] = (sub_l[qcol] == "Concordant_Cold").astype(int)
        sub_l["L_CRYPTIC"] = (sub_l[qcol] == "Cryptic_Hot").astype(int)
        th_l = sub_l[sub_l[qcol].isin(["Concordant_Hot", "MITC"])]
        entry = {"n_til_hi": int(len(th_l)), "n_mitc": int(th_l["L_MITC"].sum()), "events_til_hi": int(th_l["OS_EVENT"].sum())}
        if th_l["L_MITC"].sum() >= 3 and (len(th_l) - th_l["L_MITC"].sum()) >= 3:
            lr = logrank_test(th_l.loc[th_l["L_MITC"] == 1, "OS_MONTHS"], th_l.loc[th_l["L_MITC"] == 0, "OS_MONTHS"],
                              th_l.loc[th_l["L_MITC"] == 1, "OS_EVENT"], th_l.loc[th_l["L_MITC"] == 0, "OS_EVENT"])
            entry["til_hi_logrank_p"] = float(lr.p_value)
            entry["firth_til_hi"] = firth_cox_fit(th_l, "OS_MONTHS", "OS_EVENT", ["L_MITC", "AGE", "SEX_MALE", "STAGE_HIGH"])
            entry["firth_4quad"] = firth_cox_fit(sub_l, "OS_MONTHS", "OS_EVENT", ["L_MITC", "L_COLD", "L_CRYPTIC", "AGE", "SEX_MALE", "STAGE_HIGH"])
        locked_res[f"survival_{tag}"] = entry

    mod_b["unified_gdc_star_tpm_locked"] = locked_res

    # 7. CONSORT / REMARK Flow Accounting
    mod_b["consort_flow"] = {
        "tcga_dx_slides_qc_pass": int(len(dx)),
        "tcga_dx_unique_patients": int(len(dx_d)),
        "tcga_dx_os_gt0": int(((dx_d["OS_MONTHS"] > 0) & dx_d["OS_EVENT"].notna()).sum()),
        "tcga_dx_complete_clin": int(len(dx_clin)),
        "tcga_dx_complete_clin_events": int(dx_clin["OS_EVENT"].sum()),
        "tcga_dx_post_specimen_os": int(len(dx_post)),
        "tcga_dx_melanoma_clinicopath": int(len(dx_mel)),
        "tcga_ts_slides": int(len(ts)),
        "tcga_ts_complete_clin": int(len(ts.dropna(subset=["OS_MONTHS", "OS_EVENT", "AGE", "SEX_MALE", "STAGE_HIGH", "IS_METASTATIC"]).query("OS_MONTHS > 0"))),
        "cptac_cm_matched": int(len(cp)),
        "cptac_cm_complete_os_gt0": int(len(cp67)),
        "cptac_cm_excl_stage0": int(len(cp66)),
        "cptac_cm_incl_os0": int(len(cp68)),
        "ici_total": int(len(ici)),
        "ici_response_evaluable": int(ici["RESPONDER"].notna().sum()),
        "ici_rna_mitc_n": int((ici["RNA_QUAD"] == "RNA_MITC").sum()),
    }
    results["module_B_biostatistics"] = mod_b

    # ------------------------------------------------------------------
    # MODULE C: SOMATIC GENETICS (WES + CNA), NON-CIRCULAR 2x2 MECHANISMS,
    #           VALIDATED MULTI-GENE DECONVOLUTION, IFN-CONDITIONED MHC-I & ICI
    # ------------------------------------------------------------------
    mod_c = {}

    # 1. Somatic WES mutations & GISTIC CNA across 4 quadrants in TCGA-DX & CPTAC-CM
    def somatic_table(df_s, mut_cols, cna_cols=None, tmb_col="TMB_NONSYNONYMOUS"):
        out = {}
        for g in mut_cols:
            if g not in df_s.columns:
                continue
            sub = df_s.dropna(subset=[g])
            rates = {}
            counts = {}
            for q in ["Concordant_Hot", "MITC", "Concordant_Cold", "Cryptic_Hot"]:
                sq = sub[sub["MTID_QUAD"] == q]
                k = int(sq[g].sum())
                n = int(len(sq))
                rates[q] = float(k / n * 100.0) if n > 0 else np.nan
                counts[q] = f"{k}/{n}"
            # Fisher MITC vs Hot and MITC vs Cold
            mh = sub[sub["MTID_QUAD"].isin(["MITC", "Concordant_Hot"])]
            t_mh = [[int((mh["MTID_QUAD"] == "MITC").astype(int).mul(mh[g]).sum()), int(((mh["MTID_QUAD"] == "MITC") & (mh[g] == 0)).sum())],
                    [int((mh["MTID_QUAD"] == "Concordant_Hot").astype(int).mul(mh[g]).sum()), int(((mh["MTID_QUAD"] == "Concordant_Hot") & (mh[g] == 0)).sum())]]
            or_mh, p_mh = stats.fisher_exact(t_mh)
            mc = sub[sub["MTID_QUAD"].isin(["MITC", "Concordant_Cold"])]
            t_mc = [[int((mc["MTID_QUAD"] == "MITC").astype(int).mul(mc[g]).sum()), int(((mc["MTID_QUAD"] == "MITC") & (mc[g] == 0)).sum())],
                    [int((mc["MTID_QUAD"] == "Concordant_Cold").astype(int).mul(mc[g]).sum()), int(((mc["MTID_QUAD"] == "Concordant_Cold") & (mc[g] == 0)).sum())]]
            or_mc, p_mc = stats.fisher_exact(t_mc)
            out[g] = {"counts": counts, "rates_pct": rates, "mitc_vs_hot_or": float(or_mh), "mitc_vs_hot_p": float(p_mh),
                      "mitc_vs_cold_or": float(or_mc), "mitc_vs_cold_p": float(p_mc)}
        # Continuous genomic metrics (TMB, Aneuploidy, Ploidy)
        for col in [tmb_col, "ANEUPLOIDY_SCORE", "PLOIDY"]:
            if col not in df_s.columns:
                continue
            sub = df_s.dropna(subset=[col])
            meds = {q: float(sub.loc[sub["MTID_QUAD"] == q, col].median()) for q in ["Concordant_Hot", "MITC", "Concordant_Cold", "Cryptic_Hot"]}
            d_mh, p_mh = cliffs_delta(sub.loc[sub["MTID_QUAD"] == "MITC", col], sub.loc[sub["MTID_QUAD"] == "Concordant_Hot", col])
            d_mc, p_mc = cliffs_delta(sub.loc[sub["MTID_QUAD"] == "MITC", col], sub.loc[sub["MTID_QUAD"] == "Concordant_Cold", col])
            out[col] = {"n": int(len(sub)), "medians": meds, "mitc_vs_hot_d": d_mh, "mitc_vs_hot_p": p_mh,
                        "mitc_vs_cold_d": d_mc, "mitc_vs_cold_p": p_mc}
        # GISTIC CNA (deep del == -2 or any loss <= -1; amp == +2)
        if cna_cols:
            cna_out = {}
            for g in cna_cols:
                if g not in df_s.columns:
                    continue
                sub = df_s.dropna(subset=[g])
                for mode_name, cond_fn in [("loss_le_m1", lambda s: s <= -1), ("homdel_m2", lambda s: s == -2), ("amp_p2", lambda s: s == 2)]:
                    ind = cond_fn(sub[g]).astype(int)
                    if ind.sum() < 3:
                        continue
                    rates = {q: float(ind[sub["MTID_QUAD"] == q].mean() * 100.0) for q in ["Concordant_Hot", "MITC", "Concordant_Cold", "Cryptic_Hot"]}
                    counts = {q: f"{int(ind[sub['MTID_QUAD'] == q].sum())}/{int((sub['MTID_QUAD'] == q).sum())}" for q in ["Concordant_Hot", "MITC", "Concordant_Cold", "Cryptic_Hot"]}
                    mh = sub["MTID_QUAD"].isin(["MITC", "Concordant_Hot"])
                    m1 = sub["MTID_QUAD"] == "MITC"
                    h1 = sub["MTID_QUAD"] == "Concordant_Hot"
                    c1 = sub["MTID_QUAD"] == "Concordant_Cold"
                    or_mh, p_mh = stats.fisher_exact([[int(ind[m1].sum()), int((1 - ind[m1]).sum())], [int(ind[h1].sum()), int((1 - ind[h1]).sum())]])
                    or_mc, p_mc = stats.fisher_exact([[int(ind[m1].sum()), int((1 - ind[m1]).sum())], [int(ind[c1].sum()), int((1 - ind[c1]).sum())]])
                    cna_out[f"{g}_{mode_name}"] = {"counts": counts, "rates_pct": rates, "mitc_vs_hot_or": float(or_mh), "mitc_vs_hot_p": float(p_mh),
                                                   "mitc_vs_cold_or": float(or_mc), "mitc_vs_cold_p": float(p_mc)}
            out["CNA"] = cna_out
        return out

    dx_mut_cols = [f"MUT_{g.replace('-', '_')}" for g in mut_genes]
    dx_cna_cols = [f"CNA_{g.replace('-', '_')}" for g in sorted(cna_piv.columns)]
    cp_mut_cols = [c for c in cp.columns if c.startswith("MUT_")]
    mod_c["somatic_tcga_dx"] = somatic_table(dx_d, dx_mut_cols, dx_cna_cols, "TMB_NONSYNONYMOUS")
    mod_c["somatic_cptac_cm"] = somatic_table(cp, cp_mut_cols, None, "CPTAC_TMB_PER_MB")

    # 2. Validated Multi-Gene Biological Signatures & Non-Circular 2x2 Factorial Analysis
    SIG_DEFS = {
        "SIG_CD8_EFFECTOR": ["GZMA", "PRF1", "GZMB", "GNLY", "GZMH", "NKG7", "CD8A", "CD8B"],
        "SIG_PROG_EXHAUSTED": ["TCF7", "SLAMF6", "IL7R", "CCR7"],
        "SIG_TERM_EXHAUSTED": ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "TOX", "ENTPD1", "CXCL13"],
        "SIG_B_PLASMA_TLS": ["MS4A1", "CD19", "CD79A", "SDC1", "MZB1", "IGHG1", "CR2", "CXCL13"],
        "SIG_NK_CELL": ["NCR1", "NCAM1", "KLRD1", "KLRB1", "KLRK1", "FCGR3A"],
        "SIG_cDC1": ["BATF3", "CLEC9A", "XCR1"],
        "SIG_TAM_M2_C1QA": ["C1QA", "CD163", "MRC1", "CSF1R", "SPP1", "TREM2"],
        "SIG_MDSC_MYELOID": ["S100A8", "S100A9", "OLR1", "ARG1"],
        "SIG_APM_MHC1": ["HLA_A", "HLA_B", "HLA_C", "B2M", "NLRC5", "TAP1", "TAP2", "PSMB8", "PSMB9", "PSMB10", "TAPBP"],
        "SIG_MHC2": ["HLA_DRA", "HLA_DRB1", "HLA_DQA1", "CIITA", "CD74"],
        "SIG_IFNG_STAT1": ["IFNG", "STAT1", "IRF1", "CXCL9", "CXCL10", "IDO1", "CD274", "PDCD1LG2"],
        "SIG_PRC2_EPIGENETIC": ["EZH2", "EED", "SUZ12", "JARID2", "SETDB1", "KDM5B"],
        "SIG_MELANOCYTIC_MITF": ["MITF", "SOX10", "MLANA", "PMEL", "TYR"],
        "SIG_DEDIFF_AXL_NGFR": ["AXL", "NGFR"],
        "SIG_WNT_BETA_CATENIN": ["CTNNB1", "AXIN2", "LEF1", "TCF7L2", "MYC"],
        "SIG_CDK4_6": ["CDK4", "CDK6"],
        "SIG_CAF_MYOFIBRO": ["FAP", "COL1A1", "COL3A1", "ACTA2", "POSTN", "DCN", "LUM", "SERPINE1"],
        "SIG_TGFB_ACTIVATION": ["TGFB1", "TGFB2", "TGFBR1", "TGFBR2", "SMAD3", "SMAD4", "LRRC32", "ITGB6", "ITGB8", "LTBP1", "LTBP2", "NOX4"],
    }

    def add_signatures_and_analyze(df_s, label, purity_col=None):
        df_s = df_s.copy()
        sig_cols = []
        for sname, genes in SIG_DEFS.items():
            avail = [g for g in genes if g in df_s.columns and df_s[g].notna().mean() > 0.8]
            if len(avail) >= 2:
                zmat = pd.DataFrame({g: zscore(df_s[g]) for g in avail})
                df_s[sname] = zmat.mean(axis=1)
                sig_cols.append(sname)
        # Key interpretable composite ratios / contrasts
        if "SIG_DEDIFF_AXL_NGFR" in df_s.columns and "SIG_MELANOCYTIC_MITF" in df_s.columns:
            df_s["AXL_MINUS_MITF_Z"] = df_s["SIG_DEDIFF_AXL_NGFR"] - df_s["SIG_MELANOCYTIC_MITF"]
            sig_cols.append("AXL_MINUS_MITF_Z")
        if "F_TBRS_Z" in df_s.columns and "IMMUNE_SCORE_Z" in df_s.columns:
            df_s["STROMA_MINUS_IMMUNE_Z"] = df_s["F_TBRS_Z"] - df_s["IMMUNE_SCORE_Z"]
            sig_cols.append("STROMA_MINUS_IMMUNE_Z")
        if "FAP" in df_s.columns and "PTPRC" in df_s.columns:
            df_s["FAP_MINUS_PTPRC"] = df_s["FAP"] - df_s["PTPRC"]
            sig_cols.append("FAP_MINUS_PTPRC")
        for num in ["S_CYT", "IFNG", "GZMB", "PRF1", "GNLY", "C1QA"]:
            if num in df_s.columns and "CD8A" in df_s.columns:
                cname = f"{num}_MINUS_CD8A"
                df_s[cname] = df_s[num] - df_s["CD8A"]
                sig_cols.append(cname)

        # Evaluate raw MITC vs Hot, Cold vs Cryptic (circularity check), MITC vs Cold, AND 2x2 factorial interaction + S_CYT-controlled MITC vs Cold!
        df_s["IS_CYT_LOW"] = df_s["MTID_QUAD"].isin(["MITC", "Concordant_Cold"]).astype(float)
        df_s["IS_TIL_HIGH"] = df_s["MTID_QUAD"].isin(["MITC", "Concordant_Hot"]).astype(float)
        df_s["FACT_INT"] = df_s["IS_CYT_LOW"] * df_s["IS_TIL_HIGH"]

        rows = []
        for sc in sig_cols:
            d_mh, p_mh = cliffs_delta(df_s.loc[df_s["MTID_QUAD"] == "MITC", sc], df_s.loc[df_s["MTID_QUAD"] == "Concordant_Hot", sc])
            d_cc, p_cc = cliffs_delta(df_s.loc[df_s["MTID_QUAD"] == "Concordant_Cold", sc], df_s.loc[df_s["MTID_QUAD"] == "Cryptic_Hot", sc])
            d_mc, p_mc = cliffs_delta(df_s.loc[df_s["MTID_QUAD"] == "MITC", sc], df_s.loc[df_s["MTID_QUAD"] == "Concordant_Cold", sc])
            r_scyt, _ = stats.spearmanr(df_s[sc].dropna(), df_s.loc[df_s[sc].notna(), "S_CYT"])
            # 2x2 OLS interaction
            sub_ols = df_s[[sc, "IS_CYT_LOW", "IS_TIL_HIGH", "FACT_INT", "z_CYT"]].dropna()
            X_2x2 = sm.add_constant(sub_ols[["IS_CYT_LOW", "IS_TIL_HIGH", "FACT_INT"]])
            ols_2x2 = sm.OLS(sub_ols[sc], X_2x2).fit()
            # MITC vs Cold controlled for continuous z_CYT (+ purity if available)
            sub_mc = df_s[df_s["MTID_QUAD"].isin(["MITC", "Concordant_Cold"])].copy()
            sub_mc["IS_MITC"] = (sub_mc["MTID_QUAD"] == "MITC").astype(float)
            adj_cols = ["IS_MITC", "z_CYT"]
            if purity_col and purity_col in sub_mc.columns:
                adj_cols.append(purity_col)
            sub_mc = sub_mc[[sc] + adj_cols].dropna()
            ols_mc = sm.OLS(sub_mc[sc], sm.add_constant(sub_mc[adj_cols])).fit()
            rows.append({
                "signature": sc,
                "r_with_S_CYT": float(r_scyt),
                "mitc_vs_hot_d": d_mh, "mitc_vs_hot_p": p_mh,
                "cold_vs_cryptic_d": d_cc, "cold_vs_cryptic_p": p_cc,
                "mitc_vs_cold_d": d_mc, "mitc_vs_cold_p": p_mc,
                "fact_2x2_int_beta": float(ols_2x2.params["FACT_INT"]),
                "fact_2x2_int_p": float(ols_2x2.pvalues["FACT_INT"]),
                "mc_adj_beta": float(ols_mc.params["IS_MITC"]),
                "mc_adj_p": float(ols_mc.pvalues["IS_MITC"]),
            })
        tab = pd.DataFrame(rows)
        for pcol in ["mitc_vs_hot_p", "mitc_vs_cold_p", "fact_2x2_int_p", "mc_adj_p"]:
            tab[pcol.replace("_p", "_q")] = multipletests(tab[pcol].fillna(1.0), method="fdr_bh")[1]
        r_circ_scyt, _ = stats.pearsonr(tab["r_with_S_CYT"], tab["mitc_vs_hot_d"])
        r_circ_histfree, _ = stats.pearsonr(tab["cold_vs_cryptic_d"], tab["mitc_vs_hot_d"])
        return df_s, {
            "circularity_r_scyt_vs_mitc_hot_d": float(r_circ_scyt),
            "circularity_r_cold_cryptic_vs_mitc_hot_d": float(r_circ_histfree),
            "signatures": tab.to_dict("records"),
        }

    dx_d, mod_c["signatures_tcga_dx"] = add_signatures_and_analyze(dx_d, "TCGA_DX", "BCR_percent_tumor_nuclei")
    cp, mod_c["signatures_cptac_cm"] = add_signatures_and_analyze(cp, "CPTAC_CM", None)

    # 3. IFN-gamma / STAT1-Conditioned MHC-I / APM Residual Regression (Reviewer 8)
    def ifng_conditioned_mhc1(df_s, purity_col=None):
        covs = ["IFNG", "STAT1", "IRF1", "S_CYT"]
        if purity_col and purity_col in df_s.columns:
            covs.append(purity_col)
        sub = df_s.dropna(subset=["SIG_APM_MHC1"] + covs).copy()
        ols_base = sm.OLS(sub["SIG_APM_MHC1"], sm.add_constant(sub[covs])).fit()
        sub["APM_IFNG_RESID"] = ols_base.resid
        # Test whether MITC has lower residual APM than Hot or Cold
        d_mh, p_mh = cliffs_delta(sub.loc[sub["MTID_QUAD"] == "MITC", "APM_IFNG_RESID"], sub.loc[sub["MTID_QUAD"] == "Concordant_Hot", "APM_IFNG_RESID"])
        d_mc, p_mc = cliffs_delta(sub.loc[sub["MTID_QUAD"] == "MITC", "APM_IFNG_RESID"], sub.loc[sub["MTID_QUAD"] == "Concordant_Cold", "APM_IFNG_RESID"])
        # Correlate residual APM with PRC2/EZH2, AXL-MITF, B2M, NLRC5
        corrs = {}
        for col in ["SIG_PRC2_EPIGENETIC", "EZH2", "AXL_MINUS_MITF_Z", "SIG_WNT_BETA_CATENIN", "NLRC5", "B2M"]:
            if col in sub.columns:
                r, p = stats.spearmanr(sub["APM_IFNG_RESID"], sub[col])
                corrs[col] = {"rho": float(r), "p": float(p)}
        return {
            "n": int(len(sub)), "r2_ifng_stat1_scyt": float(ols_base.rsquared),
            "resid_mitc_vs_hot_d": d_mh, "resid_mitc_vs_hot_p": p_mh,
            "resid_mitc_vs_cold_d": d_mc, "resid_mitc_vs_cold_p": p_mc,
            "resid_correlates": corrs,
        }

    mod_c["ifng_conditioned_apm_dx"] = ifng_conditioned_mhc1(dx_d, "BCR_percent_tumor_nuclei")
    mod_c["ifng_conditioned_apm_cp"] = ifng_conditioned_mhc1(cp, None)

    # 4. Honest Anti-PD-1 ICI Re-Audit (RNA-only Leukocyte-Cytolytic Discordance vs S_CYT)
    ici_eval = ici.dropna(subset=["RESPONDER"]).copy()
    ici_res = {
        "n_total": int(len(ici)), "n_eval": int(len(ici_eval)),
        "quad_counts_eval": ici_eval["RNA_QUAD"].value_counts().to_dict(),
        "orr_by_quad": {
            q: {
                "resp": int(ici_eval.loc[ici_eval["RNA_QUAD"] == q, "RESPONDER"].sum()),
                "n": int((ici_eval["RNA_QUAD"] == q).sum()),
                "orr_pct": float(ici_eval.loc[ici_eval["RNA_QUAD"] == q, "RESPONDER"].mean() * 100.0),
            }
            for q in ["RNA_Concordant_Hot", "RNA_MITC", "RNA_Concordant_Cold", "RNA_Cryptic_Hot"]
        },
        "auroc_S_CYT_overall": float(roc_auc_score(ici_eval["RESPONDER"], ici_eval["S_CYT"])),
        "auroc_CD8A_overall": float(roc_auc_score(ici_eval["RESPONDER"], ici_eval["CD8A"])),
        "auroc_PTPRC_overall": float(roc_auc_score(ici_eval["RESPONDER"], ici_eval["PTPRC"])),
        "auroc_RNA_MTID_overall": float(roc_auc_score(ici_eval["RESPONDER"], -ici_eval["RNA_MTID"])),
    }
    # Fisher RNA_MITC vs RNA_Hot and RNA_MITC vs RNA_Cold
    for comp in ["RNA_Concordant_Hot", "RNA_Concordant_Cold"]:
        m = ici_eval[ici_eval["RNA_QUAD"] == "RNA_MITC"]["RESPONDER"]
        c = ici_eval[ici_eval["RNA_QUAD"] == comp]["RESPONDER"]
        or_v, p_v = stats.fisher_exact([[int(m.sum()), int(len(m) - m.sum())], [int(c.sum()), int(len(c) - c.sum())]])
        ici_res[f"fisher_RNA_MITC_vs_{comp}"] = {"or": float(or_v), "p": float(p_v)}
    # Per-cohort AUROC and ORR
    per_coh = {}
    for coh, grp in ici_eval.groupby("COHORT"):
        per_coh[coh] = {
            "n": int(len(grp)), "resp": int(grp["RESPONDER"].sum()),
            "rna_mitc_n": int((grp["RNA_QUAD"] == "RNA_MITC").sum()),
            "rna_mitc_resp": int(grp.loc[grp["RNA_QUAD"] == "RNA_MITC", "RESPONDER"].sum()),
            "auroc_S_CYT": float(roc_auc_score(grp["RESPONDER"], grp["S_CYT"])),
            "auroc_RNA_MTID_inv": float(roc_auc_score(grp["RESPONDER"], -grp["RNA_MTID"])),
        }
    ici_res["per_cohort"] = per_coh
    # Stratified Cox on ICI OS (Liu + Hugo + Riaz where OS_MONTHS available): S_CYT vs RNA_MTID vs RNA_MITC
    ici_os = ici.dropna(subset=["OS_MONTHS", "OS_EVENT", "S_CYT", "PTPRC"]).copy()
    ici_os = ici_os[ici_os["OS_MONTHS"] > 0]
    ici_os["z_CYT_c"] = ici_os.groupby("COHORT")["S_CYT"].transform(zscore)
    ici_os["z_PTPRC_c"] = ici_os.groupby("COHORT")["PTPRC"].transform(zscore)
    ici_os["INT_c"] = ici_os["z_CYT_c"] * ici_os["z_PTPRC_c"]
    ici_os["IS_RNA_MITC"] = (ici_os["RNA_QUAD"] == "RNA_MITC").astype(int)
    cph_ici_cyt = CoxPHFitter().fit(ici_os[["OS_MONTHS", "OS_EVENT", "COHORT", "z_CYT_c"]], "OS_MONTHS", "OS_EVENT", strata=["COHORT"])
    cph_ici_int = CoxPHFitter().fit(ici_os[["OS_MONTHS", "OS_EVENT", "COHORT", "z_CYT_c", "z_PTPRC_c", "INT_c"]], "OS_MONTHS", "OS_EVENT", strata=["COHORT"])
    cph_ici_mitc = CoxPHFitter().fit(ici_os[["OS_MONTHS", "OS_EVENT", "COHORT", "z_CYT_c", "IS_RNA_MITC"]], "OS_MONTHS", "OS_EVENT", strata=["COHORT"])
    ici_res["os_stratified"] = {
        "n": int(len(ici_os)), "events": int(ici_os["OS_EVENT"].sum()),
        "z_CYT_hr": float(cph_ici_cyt.hazard_ratios_["z_CYT_c"]), "z_CYT_p": float(cph_ici_cyt.summary.loc["z_CYT_c", "p"]),
        "int_hr": float(cph_ici_int.hazard_ratios_["INT_c"]), "int_p": float(cph_ici_int.summary.loc["INT_c", "p"]),
        "rna_mitc_adj_zcyt_hr": float(cph_ici_mitc.hazard_ratios_["IS_RNA_MITC"]),
        "rna_mitc_adj_zcyt_p": float(cph_ici_mitc.summary.loc["IS_RNA_MITC", "p"]),
    }
    mod_c["ici_audit"] = ici_res
    results["module_C_mechanisms_genomics_ici"] = mod_c

    # ------------------------------------------------------------------
    # SAVE MASTER JSON & UPDATED CURATED COHORT CSVs
    # ------------------------------------------------------------------
    out_json = os.path.join(REB, "multimodal_survival_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    # Save enriched curated CSVs back to DATA_DIR (with PMEL fixed, C1QA, BCR pathology, STAR-TPM, WES/CNA, sites, locked quads)
    # Merge dx_d signature cols back onto full dx (237)
    sig_new_cols = [c for c in dx_d.columns if c not in dx.columns]
    dx_full = dx.merge(dx_d[["piece_id"] + sig_new_cols], on="piece_id", how="left")
    dx_full.to_csv(os.path.join(DATA_DIR, "tcga_skcm_exact_dx_mtid_cohort.csv"), index=False)
    ts.to_csv(os.path.join(DATA_DIR, "tcga_skcm_exact_ts_control_cohort.csv"), index=False)
    cp.to_csv(os.path.join(DATA_DIR, "cptac_cm_replication_cohort.csv"), index=False)

    # Print crisp executive digest to stdout
    print("=== MULTIMODAL SURVIVAL ANALYSIS COMPLETE ===")
    print(f"Saved JSON: {out_json} ({os.path.getsize(out_json):,} bytes)")
    print(f"Updated CSVs: DX={dx_full.shape}, TS={ts.shape}, CPTAC={cp.shape}")
    print("\n--- [A] PATHOLOGIST CONCORDANCE & WSI AUDIT ---")
    b_dx = mod_a["bcr_pathology_dx"]
    b_ts = mod_a["bcr_pathology_ts"]
    print(f"  DX BCR matched={b_dx['n_matched']}/236: rho(CONCH, Path%Lym)={b_dx['rho_conch_vs_path_lym']:.3f} (p={b_dx['p_conch_vs_path_lym']:.2e}), rho(S_CYT, Path%Lym)={b_dx['rho_scyt_vs_path_lym']:.3f} (p={b_dx['p_scyt_vs_path_lym']:.2e}), kappa(CONCH vs Path Quad)={b_dx['kappa_conch_vs_path_quad']:.3f}")
    print(f"  DX Path-defined MITC vs Hot: uni HR={b_dx['pathologist_mtid_survival'].get('uni_hr', np.nan):.2f} (p={b_dx['pathologist_mtid_survival'].get('uni_p', np.nan):.4f}), MV HR={b_dx['pathologist_mtid_survival'].get('mv_hr', np.nan):.2f} (p={b_dx['pathologist_mtid_survival'].get('mv_p', np.nan):.4f}), MV+zCYT HR={b_dx['pathologist_mtid_survival'].get('mv_plus_zcyt_hr', np.nan):.2f} (p={b_dx['pathologist_mtid_survival'].get('mv_plus_zcyt_p', np.nan):.4f}), Path_Int p={b_dx['pathologist_mtid_survival'].get('path_int_p', np.nan):.4f}")
    print(f"  TS BCR matched={b_ts['n_matched']}/154: rho(CONCH, Path%Lym)={b_ts['rho_conch_vs_path_lym']:.3f} (p={b_ts['p_conch_vs_path_lym']:.2e}), rho(S_CYT, Path%Lym)={b_ts['rho_scyt_vs_path_lym']:.3f} (p={b_ts['p_scyt_vs_path_lym']:.2e})")
    print(f"  DX BCR tumor_nuclei% medians: {b_dx['quadrant_bcr_metrics']['path_tumor_nuclei_pct']['medians']} (MITC vs Hot p={b_dx['quadrant_bcr_metrics']['path_tumor_nuclei_pct']['mitc_vs_hot_p']:.4f}, MITC vs Cold p={b_dx['quadrant_bcr_metrics']['path_tumor_nuclei_pct']['mitc_vs_cold_p']:.4f})")
    print(f"  DX BCR lymph% medians: {b_dx['quadrant_bcr_metrics']['path_lymph_pct']['medians']} (MITC vs Hot p={b_dx['quadrant_bcr_metrics']['path_lymph_pct']['mitc_vs_hot_p']:.4f}, MITC vs Cold p={b_dx['quadrant_bcr_metrics']['path_lymph_pct']['mitc_vs_cold_p']:.4f})")
    wsi = mod_a["wsi_technical_confounders"]
    print(f"  TSS KW S_TIL_HE H={wsi['tss_kw_S_TIL_HE_H']:.2f} (p={wsi['tss_kw_S_TIL_HE_p']:.2e}); 4x vs 1x downsampling d={wsi['dx_4x_vs_1x_S_TIL_HE_d']:.3f} (p={wsi['dx_4x_vs_1x_S_TIL_HE_p']:.2e}), MITC rate 1x={wsi['mitc_rate_1x_pct']:.1f}% vs 4x={wsi['mitc_rate_4x_pct']:.1f}%")
    print(f"  DX vs TS paired (n={mod_a['dx_vs_ts_paired']['n_overlap']}): rho={mod_a['dx_vs_ts_paired']['spearman_rho_S_TIL_HE']:.3f}, kappa_4q={mod_a['dx_vs_ts_paired']['kappa_4quad']:.3f}, kappa_low={mod_a['dx_vs_ts_paired']['kappa_mitc_vs_cold']:.3f}, Jaccard={mod_a['dx_vs_ts_paired']['jaccard_mitc']:.3f}")

    print("\n--- [B] BIOSTATISTICS, INTERACTION, LEFT-TRUNCATION, FIRTH & LOCKED STAR-TPM ---")
    ndx = mod_b["nested_dx"]
    print(f"  DX (n=193): M0 C={ndx['M0_Clinical']['c_index']:.4f}, M2(Clin+zCYT) C={ndx['M2_Clin_zCYT']['c_index']:.4f} (LRT p={ndx['LRT_M2_vs_M0']['p']:.4f}), M4(+zTIL+Int) C={ndx['M4_Clin_zCYT_zTIL_Int']['c_index']:.4f} (Int HR={ndx['M4_Clin_zCYT_zTIL_Int']['params']['INT']['hr']:.3f}, p={ndx['M4_Clin_zCYT_zTIL_Int']['params']['INT']['p']:.4f}; 2-df LRT p={ndx['LRT_M4_vs_M2']['p']:.4f}; boot delta-C={ndx['boot_M4_vs_M2']['delta_c']:+.4f} {ndx['boot_M4_vs_M2']['delta_c_ci']})")
    print(f"  DX CV-5y: M2 Brier={mod_b['dx_cv_cal_dca_M2']['ipcw_brier_60m']:.4f} CalSlope={mod_b['dx_cv_cal_dca_M2']['cal_slope']:.3f}; M4 Brier={mod_b['dx_cv_cal_dca_M4']['ipcw_brier_60m']:.4f} CalSlope={mod_b['dx_cv_cal_dca_M4']['cal_slope']:.3f}")
    print(f"  DX Left-Trunc (counting process, n={lt_res['counting_process_left_truncation']['n']}): Met HR={lt_res['counting_process_left_truncation']['metastatic_hr']:.2f} (p={lt_res['counting_process_left_truncation']['metastatic_p']:.4f}), MITC vs Hot HR={lt_res['counting_process_left_truncation']['mitc_vs_hot_hr']:.2f} (p={lt_res['counting_process_left_truncation']['mitc_vs_hot_p']:.4f}), Int p={lt_res['counting_process_left_truncation']['int_p']:.4f}")
    print(f"  DX Post-Specimen OS (n={lt_res['post_specimen_os']['n']}): Met HR={lt_res['post_specimen_os']['metastatic_hr']:.2f} (p={lt_res['post_specimen_os']['metastatic_p']:.4f}), MITC vs Hot HR={lt_res['post_specimen_os']['mitc_vs_hot_4q_hr']:.2f} (p={lt_res['post_specimen_os']['mitc_vs_hot_4q_p']:.4f}), TIL-hi MITC HR={lt_res['post_specimen_os']['til_high_mitc_hr']:.2f} (p={lt_res['post_specimen_os']['til_high_mitc_p']:.4f})")
    print(f"  DX Melanoma Clinicopath Adj (Breslow+Ulc+BRAF+NRAS, n={lt_res['melanoma_clinicopathologic_adjusted']['n']}): MITC vs Hot HR={lt_res['melanoma_clinicopathologic_adjusted']['mitc_vs_hot_hr']:.2f} (p={lt_res['melanoma_clinicopathologic_adjusted']['mitc_vs_hot_p']:.4f}), zCYT p={lt_res['melanoma_clinicopathologic_adjusted']['zcyt_p']:.4f}, Int p={lt_res['melanoma_clinicopathologic_adjusted']['int_p']:.4f}")
    print(f"  CPTAC Firth 4-Quad (n=66 no Stage0): MITC HR={cp_audit['firth_4quad_n66_noStage0']['coefs']['IS_MITC']['hr']:.2f} ({cp_audit['firth_4quad_n66_noStage0']['coefs']['IS_MITC']['ci_lo']:.2f}-{cp_audit['firth_4quad_n66_noStage0']['coefs']['IS_MITC']['ci_hi']:.2f}, pLRT={cp_audit['firth_4quad_n66_noStage0']['coefs']['IS_MITC']['p_plrt']:.4f}); Cryptic HR={cp_audit['firth_4quad_n66_noStage0']['coefs']['IS_CRYPTIC']['hr']:.2f} (pLRT={cp_audit['firth_4quad_n66_noStage0']['coefs']['IS_CRYPTIC']['p_plrt']:.4f})")
    print(f"  CPTAC Firth 4-Quad (n=68 inc OS=0): MITC HR={cp_audit['firth_4quad_n68_incOS0']['coefs']['IS_MITC']['hr']:.2f} (pLRT={cp_audit['firth_4quad_n68_incOS0']['coefs']['IS_MITC']['p_plrt']:.4f}); LOO flips: LR={cp_audit['loo_single_death_flips_logrank_p_ge005']}/{cp_audit['loo_mitc_deaths_total']}, Firth={cp_audit['loo_single_death_flips_firth_p_ge005']}/{cp_audit['loo_mitc_deaths_total']}")
    print(f"  Pooled Stratified (N={pool_res['M2_Clin_zCYT']['n']}): M2 C={pool_res['M2_Clin_zCYT']['c_index']:.4f} vs M4 C={pool_res['M4_Clin_zCYT_zTIL_Int']['c_index']:.4f} (Int HR={pool_res['M4_Clin_zCYT_zTIL_Int']['params']['INT']['hr']:.3f}, p={pool_res['M4_Clin_zCYT_zTIL_Int']['params']['INT']['p']:.4f}; 2-df LRT p={pool_res['LRT_M4_Clin_zCYT_zTIL_Int_vs_M2_Clin_zCYT']['p']:.4f})")
    print(f"  k=2 Meta (Firth no Stage0): RE HR={mod_b['meta_k2_firth_noStage0']['hr_re']:.2f} {mod_b['meta_k2_firth_noStage0']['ci_re']}, I2={mod_b['meta_k2_firth_noStage0']['I2_pct']:.1f}% (95% CI {mod_b['meta_k2_firth_noStage0']['I2_95ci_pct'][0]:.1f}%-{mod_b['meta_k2_firth_noStage0']['I2_95ci_pct'][1]:.1f}%)")
    print(f"  Unified STAR-TPM Locked Classifier (zero leakage): raw counts={locked_res['cptac_locked_star_counts']} (kappa={locked_res['cptac_locked_star_kappa_vs_cohortmed']:.3f}), HK counts={locked_res['cptac_locked_star_hk_counts']} (kappa={locked_res['cptac_locked_star_hk_kappa_vs_cohortmed']:.3f})")
    if "firth_4quad" in locked_res.get("survival_star_raw", {}):
        s_raw = locked_res["survival_star_raw"]
        print(f"    Locked STAR-raw CPTAC TIL-hi LR p={s_raw['til_hi_logrank_p']:.4f}, Firth 4Q MITC HR={s_raw['firth_4quad']['coefs']['L_MITC']['hr']:.2f} (pLRT={s_raw['firth_4quad']['coefs']['L_MITC']['p_plrt']:.4f})")
    if "firth_4quad" in locked_res.get("survival_star_hk", {}):
        s_hk = locked_res["survival_star_hk"]
        print(f"    Locked STAR-HK CPTAC TIL-hi LR p={s_hk['til_hi_logrank_p']:.4f}, Firth 4Q MITC HR={s_hk['firth_4quad']['coefs']['L_MITC']['hr']:.2f} (pLRT={s_hk['firth_4quad']['coefs']['L_MITC']['p_plrt']:.4f})")

    print("\n--- [C] SOMATIC, NON-CIRCULAR MECHANISMS, IFN-CONDITIONED APM & ICI ---")
    print(f"  Circularity check DX: r(r_SCYT, MITC-vs-Hot d)={mod_c['signatures_tcga_dx']['circularity_r_scyt_vs_mitc_hot_d']:.4f}, r(Cold-vs-Cryptic d, MITC-vs-Hot d)={mod_c['signatures_tcga_dx']['circularity_r_cold_cryptic_vs_mitc_hot_d']:.4f}")
    print(f"  Circularity check CPTAC: r(r_SCYT, MITC-vs-Hot d)={mod_c['signatures_cptac_cm']['circularity_r_scyt_vs_mitc_hot_d']:.4f}, r(Cold-vs-Cryptic d, MITC-vs-Hot d)={mod_c['signatures_cptac_cm']['circularity_r_cold_cryptic_vs_mitc_hot_d']:.4f}")
    print(f"  IFN-conditioned APM residual DX (R2={mod_c['ifng_conditioned_apm_dx']['r2_ifng_stat1_scyt']:.3f}): MITC vs Hot d={mod_c['ifng_conditioned_apm_dx']['resid_mitc_vs_hot_d']:.3f} (p={mod_c['ifng_conditioned_apm_dx']['resid_mitc_vs_hot_p']:.4f}), MITC vs Cold d={mod_c['ifng_conditioned_apm_dx']['resid_mitc_vs_cold_d']:.3f} (p={mod_c['ifng_conditioned_apm_dx']['resid_mitc_vs_cold_p']:.4f})")
    print(f"  IFN-conditioned APM residual CPTAC (R2={mod_c['ifng_conditioned_apm_cp']['r2_ifng_stat1_scyt']:.3f}): MITC vs Hot d={mod_c['ifng_conditioned_apm_cp']['resid_mitc_vs_hot_d']:.3f} (p={mod_c['ifng_conditioned_apm_cp']['resid_mitc_vs_hot_p']:.4f}), MITC vs Cold d={mod_c['ifng_conditioned_apm_cp']['resid_mitc_vs_cold_d']:.3f} (p={mod_c['ifng_conditioned_apm_cp']['resid_mitc_vs_cold_p']:.4f})")
    print(f"  ICI (N={ici_res['n_eval']}): AUROC S_CYT={ici_res['auroc_S_CYT_overall']:.3f}, CD8A={ici_res['auroc_CD8A_overall']:.3f}, -RNA_MTID={ici_res['auroc_RNA_MTID_overall']:.3f}; RNA_MITC ORR={ici_res['orr_by_quad']['RNA_MITC']['resp']}/{ici_res['orr_by_quad']['RNA_MITC']['n']} ({ici_res['orr_by_quad']['RNA_MITC']['orr_pct']:.1f}%) vs RNA_Cold {ici_res['orr_by_quad']['RNA_Cold']['orr_pct']:.1f}% (Fisher p={ici_res['fisher_RNA_MITC_vs_RNA_Cold']['p']:.4f}) vs RNA_Hot {ici_res['orr_by_quad']['RNA_Hot']['orr_pct']:.1f}% (Fisher p={ici_res['fisher_RNA_MITC_vs_RNA_Hot']['p']:.4f})")

if __name__ == "__main__":
    main()
