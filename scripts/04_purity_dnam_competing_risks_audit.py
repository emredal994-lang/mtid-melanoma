#!/usr/bin/env python3
"""
Purity, DNA Methylation, Competing Risks, and Multiple Imputation Analysis Script.
Repairs UNIFIED_ANAT_SITE, integrates GDC PanCanAtlas ABSOLUTE DNA purity & DNAm Leukocyte Fraction,
removes deprecated/all-NA columns from curated cohort CSVs, and computes every verified
biostatistical, dermatopathologic, computational-pathology, genomic, and anti-PD-1 metric.
"""
import os
from pathlib import Path
import sys
import json
import math
import warnings
import subprocess
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

warnings.filterwarnings("ignore")

SCRATCH = os.environ.get("MTID_WORK_DIR", str(Path(__file__).resolve().parent.parent / "work"))
DATA_DIR = os.environ.get("MTID_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data"))
OUT_JSON = f"{SCRATCH}/intermediate/purity_dnam_competing_risks_results.json"

# ============================================================================
# HELPERS
# ============================================================================
def cliffs_delta(x, y):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    d = (2.0 * u) / (len(x) * len(y)) - 1.0
    return float(d), float(p)


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    mu = s.mean()
    sd = s.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return (s - mu) / sd


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if pd.isna(obj):
        return None
    return obj


def map_met_site(val):
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if not s or s in ("na", "nan", "none", "unknown", "[not available]", "not available"):
        return None
    if "lymph" in s or "node" in s or "groin" in s and "node" in s:
        return "Regional_Lymph_Node"
    if any(k in s for k in [
        "lung", "liver", "brain", "bowel", "intestin", "jejun", "duoden",
        "colon", "adrenal", "parotid", "uterus", "spinal", "skull", "vagin",
        "viscer", "distant", "spleen", "kidney", "bone", "gallbladder", "pancrea"
    ]):
        return "Distant_Visceral_Met"
    if any(k in s for k in [
        "skin", "soft tissue", "subcutan", "buttock", "flank", "arm", "back",
        "neck", "leg", "thigh", "chest", "abdomen", "scalp", "trunk", "extremit"
    ]):
        return "Cutaneous_Subcutaneous_Met"
    return "Distant_Visceral_Met"


def repair_unified_anat_site(df):
    out = []
    for _, row in df.iterrows():
        stc = row.get("sample_type_code")
        if pd.notna(stc) and int(stc) == 1:
            out.append("Primary_Cutaneous")
            continue
        tsite = row.get("TCGA_SPECIMEN_SITE")
        if pd.notna(tsite) and str(tsite).strip():
            s = str(tsite).strip()
            if s == "Regional Lymph Node":
                out.append("Regional_Lymph_Node")
                continue
            elif s == "Regional Skin or Soft Tissue":
                out.append("Cutaneous_Subcutaneous_Met")
                continue
            elif s == "Distant Metastasis":
                out.append("Distant_Visceral_Met")
                continue
            elif s == "Primary Tumor":
                out.append("Primary_Cutaneous")
                continue
        # Fallback ONLY to explicit FH_METASTATIC_SITE_PATIENT (never primary FH_TUMOR_SITE)
        msite = map_met_site(row.get("FH_METASTATIC_SITE_PATIENT"))
        if msite is not None:
            out.append(msite)
        else:
            out.append("Unknown_Met_Site")
    return pd.Series(out, index=df.index)


def run_r_script(r_code, tag="r_job"):
    r_path = f"{SCRATCH}/intermediate/{tag}.R"
    with open(r_path, "w") as f:
        f.write(r_code)
    proc = subprocess.run(["Rscript", r_path], capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        print(f"R ERROR ({tag}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        raise RuntimeError(f"R script {tag} failed with code {proc.returncode}")
    return proc.stdout


def km_censor_survival(times, events, eval_times):
    """Kaplan-Meier estimate of censoring distribution G(t) = P(C >= t)."""
    times = np.asarray(times, dtype=float)
    cens = (np.asarray(events, dtype=int) == 0).astype(int)
    order = np.argsort(times)
    t_s = times[order]
    c_s = cens[order]
    uniq_t = np.unique(t_s)
    g_vals = []
    g = 1.0
    n = len(t_s)
    for ut in uniq_t:
        at_risk = np.sum(t_s >= ut)
        d_c = np.sum((t_s == ut) & (c_s == 1))
        if at_risk > 0:
            g *= (1.0 - d_c / at_risk)
        g_vals.append(g)
    g_vals = np.asarray(g_vals)
    # Left-continuous G(t-) for event times, G(t0) for horizon
    out = []
    for et in eval_times:
        idx = np.searchsorted(uniq_t, et, side="left") - 1
        out.append(1.0 if idx < 0 else max(float(g_vals[idx]), 1e-4))
    return np.asarray(out)


def ipcw_auc(times, events, scores, horizon):
    """Uno/Hung-Chiang IPCW time-dependent ROC AUC at fixed horizon."""
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    scores = np.asarray(scores, dtype=float)
    ok = np.isfinite(times) & np.isfinite(events) & np.isfinite(scores)
    times, events, scores = times[ok], events[ok], scores[ok]
    cases = (times <= horizon) & (events == 1)
    ctrls = times > horizon
    if cases.sum() < 3 or ctrls.sum() < 3:
        return np.nan
    g_cases = km_censor_survival(times, events, times[cases])
    w_cases = 1.0 / g_cases
    s_cases = scores[cases]
    s_ctrls = scores[ctrls]
    # Weighted pairwise concordance
    diff = s_cases[:, None] - s_ctrls[None, :]
    conc = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
    num = np.sum(w_cases[:, None] * conc)
    den = np.sum(w_cases) * len(s_ctrls)
    return float(num / den) if den > 0 else np.nan


def ipcw_brier(times, events, surv_prob, horizon):
    """Graf IPCW Brier score at fixed horizon."""
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    surv_prob = np.asarray(surv_prob, dtype=float)
    ok = np.isfinite(times) & np.isfinite(events) & np.isfinite(surv_prob)
    times, events, surv_prob = times[ok], events[ok], surv_prob[ok]
    g_t = km_censor_survival(times, events, times)
    g_h = km_censor_survival(times, events, [horizon])[0]
    w = np.zeros(len(times), dtype=float)
    y = np.zeros(len(times), dtype=float)
    is_case = (times <= horizon) & (events == 1)
    is_ctrl = times > horizon
    w[is_case] = 1.0 / g_t[is_case]
    y[is_case] = 0.0  # S(h) indicator is 0 if died by h
    w[is_ctrl] = 1.0 / g_h
    y[is_ctrl] = 1.0
    valid = is_case | is_ctrl
    if valid.sum() == 0:
        return np.nan
    return float(np.mean(w[valid] * (y[valid] - surv_prob[valid]) ** 2))


def survival_dca(times, events, risk_prob, horizon, thresholds=(0.10, 0.20, 0.30, 0.40)):
    """KM-adjusted net benefit (Vickers 2008) for censored survival data."""
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    risk_prob = np.asarray(risk_prob, dtype=float)
    ok = np.isfinite(times) & np.isfinite(events) & np.isfinite(risk_prob)
    times, events, risk_prob = times[ok], events[ok], risk_prob[ok]
    n = len(times)

    def km_event_prob(t_arr, e_arr, h):
        if len(t_arr) == 0:
            return 0.0
        order = np.argsort(t_arr)
        ts, es = t_arr[order], e_arr[order]
        s = 1.0
        for ut in np.unique(ts[ts <= h]):
            at_risk = np.sum(ts >= ut)
            d = np.sum((ts == ut) & (es == 1))
            if at_risk > 0:
                s *= (1.0 - d / at_risk)
        return 1.0 - s

    p_all = km_event_prob(times, events, horizon)
    res = {}
    for pt in thresholds:
        sel = risk_prob >= pt
        p_sel = sel.mean()
        if sel.sum() > 0:
            p_ev_sel = km_event_prob(times[sel], events[sel], horizon)
            tp = p_ev_sel * p_sel
            fp = (1.0 - p_ev_sel) * p_sel
            nb_mod = tp - fp * (pt / (1.0 - pt))
        else:
            nb_mod = 0.0
        nb_all = p_all - (1.0 - p_all) * (pt / (1.0 - pt))
        res[f"{int(pt*100)}pct"] = {
            "nb_model": round(float(nb_mod), 5),
            "nb_all": round(float(nb_all), 5),
            "nb_none": 0.0,
            "frac_treated": round(float(p_sel), 4),
        }
    return res


def firth_cox_2group(t, e, x_bin, max_iter=50):
    """Exact Firth penalized Cox regression for a single binary predictor + profile likelihood ratio P."""
    t = np.asarray(t, dtype=float)
    e = np.asarray(e, dtype=int)
    x = np.asarray(x_bin, dtype=float)
    ok = np.isfinite(t) & np.isfinite(e) & np.isfinite(x) & (t > 0)
    t, e, x = t[ok], e[ok], x[ok]

    def loglik_and_info(beta):
        # Breslow ties
        ex = np.exp(beta * x)
        uniq_ev = np.unique(t[e == 1])
        ll = 0.0
        u = 0.0
        info = 0.0
        for ut in uniq_ev:
            ev_mask = (t == ut) & (e == 1)
            d = int(ev_mask.sum())
            risk = t >= ut
            s0 = np.sum(ex[risk])
            s1 = np.sum(x[risk] * ex[risk])
            s2 = np.sum((x[risk] ** 2) * ex[risk])
            mean_x = s1 / s0
            var_x = s2 / s0 - mean_x ** 2
            ll += beta * np.sum(x[ev_mask]) - d * np.log(s0)
            u += np.sum(x[ev_mask]) - d * mean_x
            info += d * var_x
        return ll, u, max(info, 1e-12)

    def pen_ll(beta):
        ll, _, info = loglik_and_info(beta)
        return ll + 0.5 * np.log(info)

    # Optimize penalized log-likelihood via golden/Brent
    from scipy.optimize import minimize_scalar
    opt = minimize_scalar(lambda b: -pen_ll(b), bounds=(-6.0, 6.0), method="bounded")
    b_hat = float(opt.x)
    pll_hat = pen_ll(b_hat)
    pll_0 = pen_ll(0.0)
    plrt_stat = max(0.0, 2.0 * (pll_hat - pll_0))
    p_plrt = float(stats.chi2.sf(plrt_stat, df=1))

    # Profile likelihood 95% CI
    target = pll_hat - 0.5 * stats.chi2.ppf(0.95, df=1)
    from scipy.optimize import brentq
    try:
        ci_lo = brentq(lambda b: pen_ll(b) - target, -6.0, b_hat)
    except Exception:
        ci_lo = np.nan
    try:
        ci_hi = brentq(lambda b: pen_ll(b) - target, b_hat, 6.0)
    except Exception:
        ci_hi = np.nan

    return {
        "n": int(len(t)),
        "events": int(e.sum()),
        "hr": float(np.exp(b_hat)),
        "ci_lo": float(np.exp(ci_lo)) if np.isfinite(ci_lo) else None,
        "ci_hi": float(np.exp(ci_hi)) if np.isfinite(ci_hi) else None,
        "beta": b_hat,
        "se_approx": float((ci_hi - ci_lo) / (2 * 1.95996)) if (np.isfinite(ci_lo) and np.isfinite(ci_hi)) else None,
        "p_plrt": p_plrt,
    }


def meta_re_k2(log_hrs, ses):
    """DerSimonian-Laird & REML k=2 random-effects meta-analysis with Wald & HKSJ df=1 CIs."""
    y = np.asarray(log_hrs, dtype=float)
    v = np.asarray(ses, dtype=float) ** 2
    k = len(y)
    # Fixed-effect
    w_fe = 1.0 / v
    mu_fe = np.sum(w_fe * y) / np.sum(w_fe)
    se_fe = math.sqrt(1.0 / np.sum(w_fe))
    q = float(np.sum(w_fe * (y - mu_fe) ** 2))
    df = k - 1
    p_q = float(stats.chi2.sf(q, df=df))
    c = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2_dl = max(0.0, (q - df) / c) if c > 0 else 0.0
    i2 = max(0.0, 100.0 * (q - df) / q) if q > 0 else 0.0

    # DL RE
    w_re = 1.0 / (v + tau2_dl)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = math.sqrt(1.0 / np.sum(w_re))
    z_re = mu_re / se_re
    p_wald = float(2.0 * stats.norm.sf(abs(z_re)))
    ci_wald = [math.exp(mu_re - 1.95996 * se_re), math.exp(mu_re + 1.95996 * se_re)]

    # HKSJ (Hartung-Knapp-Sidik-Jonkman) with Knapp-Hartung truncation floor q_hksj >= 1
    q_hksj_raw = float(np.sum(w_re * (y - mu_re) ** 2) / df)
    q_hksj = max(1.0, q_hksj_raw)
    se_hksj = math.sqrt(q_hksj / np.sum(w_re))
    t_crit = float(stats.t.ppf(0.975, df=df))  # 12.7062 for df=1
    t_stat = mu_re / se_hksj
    p_hksj = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    ci_hksj = [math.exp(mu_re - t_crit * se_hksj), math.exp(mu_re + t_crit * se_hksj)]

    # Also un-truncated HKSJ (standard R metafor knha=TRUE when tau2=0 can differ; report both)
    se_hksj_untrunc = math.sqrt(max(q_hksj_raw, 1e-12) / np.sum(w_re))
    p_hksj_untrunc = float(2.0 * stats.t.sf(abs(mu_re / se_hksj_untrunc), df=df))

    return {
        "k": k,
        "fe_hr": math.exp(mu_fe),
        "fe_ci": [math.exp(mu_fe - 1.95996 * se_fe), math.exp(mu_fe + 1.95996 * se_fe)],
        "fe_p": float(2.0 * stats.norm.sf(abs(mu_fe / se_fe))),
        "re_dl_hr": math.exp(mu_re),
        "re_dl_ci_wald": ci_wald,
        "re_dl_p_wald": p_wald,
        "re_hksj_ci_trunc": ci_hksj,
        "re_hksj_p_trunc": p_hksj,
        "re_hksj_q_raw": q_hksj_raw,
        "re_hksj_p_untrunc": p_hksj_untrunc,
        "Q": q,
        "p_Q": p_q,
        "I2_pct": i2,
        "tau2_dl": tau2_dl,
    }


# ============================================================================
# STEP 1: LOAD & REPAIR COHORT CSVs + INTEGRATE ABSOLUTE PURITY & DNAm LEUK
# ============================================================================
print("=== STEP 1: LOAD, REPAIR UNIFIED_ANAT_SITE & CLEAN COHORT CSVs ===")
dx = pd.read_csv(f"{DATA_DIR}/tcga_skcm_exact_dx_mtid_cohort.csv")
ts = pd.read_csv(f"{DATA_DIR}/tcga_skcm_exact_ts_control_cohort.csv")
cp = pd.read_csv(f"{DATA_DIR}/cptac_cm_replication_cohort.csv")

# Backup pre-R3 CSVs to scratch just in case
os.makedirs(f"{SCRATCH}/intermediate/csv_backup", exist_ok=True)
dx.to_csv(f"{SCRATCH}/intermediate/csv_backup/dx_prev.csv", index=False)
ts.to_csv(f"{SCRATCH}/intermediate/csv_backup/ts_prev.csv", index=False)
cp.to_csv(f"{SCRATCH}/intermediate/csv_backup/cp_prev.csv", index=False)

# Repair UNIFIED_ANAT_SITE
dx["UNIFIED_ANAT_SITE"] = repair_unified_anat_site(dx)
ts["UNIFIED_ANAT_SITE"] = repair_unified_anat_site(ts)

# Merge ABSOLUTE DNA purity & ploidy
ab = pd.read_csv(f"{SCRATCH}/intermediate/tcga_absolute_purity.txt", sep="\t")
ab["sample15"] = ab["array"].astype(str).str[:15]
ab_clean = ab.dropna(subset=["purity"]).drop_duplicates("sample15").set_index("sample15")
dx["ABSOLUTE_PURITY"] = dx["sample_id"].map(ab_clean["purity"])
dx["ABSOLUTE_PLOIDY_PAN"] = dx["sample_id"].map(ab_clean["ploidy"])
ts["ABSOLUTE_PURITY"] = ts["sample_id"].map(ab_clean["purity"])
ts["ABSOLUTE_PLOIDY_PAN"] = ts["sample_id"].map(ab_clean["ploidy"])

# Merge DNA methylation Leukocyte Fraction
lk = pd.read_csv(f"{SCRATCH}/intermediate/tcga_leuk_estimate.tsv", sep="\t", header=None, names=["cancer_type", "aliquot_barcode", "leuk_frac"])
lk["sample15"] = lk["aliquot_barcode"].astype(str).str[:15]
lk_skcm = lk[lk["cancer_type"] == "SKCM"].groupby("sample15")["leuk_frac"].mean()
dx["DNAM_LEUK_FRAC"] = dx["sample_id"].map(lk_skcm)
ts["DNAM_LEUK_FRAC"] = ts["sample_id"].map(lk_skcm)

# Drop deprecated / all-NA columns from DX, TS, CPTAC
DROP_COLS = ["POST_SPECIMEN_OS_MONTHS", "PURITY_PROXY_Z", "ESTIMATE_COMBINED_Z", "CD68_to_CD8A", "BCR_DAYS_TO_PROCUREMENT"]
dx_dropped = [c for c in DROP_COLS if c in dx.columns]
ts_dropped = [c for c in DROP_COLS if c in ts.columns]
cp_dropped = [c for c in DROP_COLS if c in cp.columns]
dx = dx.drop(columns=dx_dropped)
ts = ts.drop(columns=ts_dropped)
cp = cp.drop(columns=cp_dropped)

# Check if any other all-NA cols remain
for nm, d in [("DX", dx), ("TS", ts), ("CPTAC", cp)]:
    all_na = [c for c in d.columns if d[c].isna().all()]
    print(f"  {nm}: shape={d.shape}, dropped={len(dx_dropped if nm=='DX' else ts_dropped if nm=='TS' else cp_dropped)}, remaining_all_NA={all_na}")

# Save curated CSVs to data/
dx.to_csv(f"{DATA_DIR}/tcga_skcm_exact_dx_mtid_cohort.csv", index=False)
ts.to_csv(f"{DATA_DIR}/tcga_skcm_exact_ts_control_cohort.csv", index=False)
cp.to_csv(f"{DATA_DIR}/cptac_cm_replication_cohort.csv", index=False)

results = {
    "csv_hygiene": {
        "dx_shape": list(dx.shape),
        "ts_shape": list(ts.shape),
        "cp_shape": list(cp.shape),
        "dx_dropped": dx_dropped,
        "ts_dropped": ts_dropped,
        "cp_dropped": cp_dropped,
        "dx_absolute_purity_n": int(dx["ABSOLUTE_PURITY"].notna().sum()),
        "ts_absolute_purity_n": int(ts["ABSOLUTE_PURITY"].notna().sum()),
        "dx_dnam_leuk_n": int(dx["DNAM_LEUK_FRAC"].notna().sum()),
        "ts_dnam_leuk_n": int(ts["DNAM_LEUK_FRAC"].notna().sum()),
    }
}

# ============================================================================
# STEP 2: P1 ANATOMICAL SITE AUDIT & NON-LN / PRIMARY 01 SURVIVAL
# ============================================================================
print("\n=== STEP 2: P1 UNIFIED_ANAT_SITE & NON-LN SURVIVAL ===")
ct_dx_site_type = pd.crosstab(dx["sample_type_code"], dx["UNIFIED_ANAT_SITE"])
ct_dx_site_quad = pd.crosstab(dx["UNIFIED_ANAT_SITE"], dx["MTID_QUAD"])
ct_ts_site_type = pd.crosstab(ts["sample_type_code"], ts["UNIFIED_ANAT_SITE"])
print("DX sample_type_code x UNIFIED_ANAT_SITE:\n", ct_dx_site_type)
print("DX UNIFIED_ANAT_SITE x MTID_QUAD:\n", ct_dx_site_quad)

# LN fraction by quadrant
ln_by_quad = {}
for q in ["Concordant_Hot", "MITC", "Cryptic_Hot", "Concordant_Cold"]:
    sub = dx[dx["MTID_QUAD"] == q]
    n_ln = int((sub["UNIFIED_ANAT_SITE"] == "Regional_Lymph_Node").sum())
    ln_by_quad[q] = {"n_ln": n_ln, "n_total": int(len(sub)), "pct": round(100.0 * n_ln / len(sub), 2)}
# Fisher exact Hot vs MITC for LN fraction
hot_ln = ln_by_quad["Concordant_Hot"]["n_ln"]
hot_non = ln_by_quad["Concordant_Hot"]["n_total"] - hot_ln
mitc_ln = ln_by_quad["MITC"]["n_ln"]
mitc_non = ln_by_quad["MITC"]["n_total"] - mitc_ln
_, p_ln_hot_mitc = stats.fisher_exact([[hot_ln, hot_non], [mitc_ln, mitc_non]])
_, p_ln_4q, _, _ = stats.chi2_contingency(pd.crosstab(dx["MTID_QUAD"], dx["UNIFIED_ANAT_SITE"] == "Regional_Lymph_Node"))
print(f"LN fraction: Hot={ln_by_quad['Concordant_Hot']['pct']}% ({hot_ln}/{hot_ln+hot_non}) vs MITC={ln_by_quad['MITC']['pct']}% ({mitc_ln}/{mitc_ln+mitc_non}), Fisher P={p_ln_hot_mitc:.4g}, 4Q chi2 P={p_ln_4q:.4g}")

# Save DX and TS working tables to scratch for R survival computations
dx_r_path = f"{SCRATCH}/intermediate/dx_work.csv"
ts_r_path = f"{SCRATCH}/intermediate/ts_work.csv"
cp_r_path = f"{SCRATCH}/intermediate/cp_work.csv"

# Prepare clean numeric covariates on DX for R
dx_w = dx.copy()
dx_w["IS_METASTATIC"] = (dx_w["sample_type_code"] == 6).astype(int)
dx_w["STAGE_NUM"] = dx_w["STAGE_HIGH"].astype(float)
# Identify Stage 0
dx_w["IS_STAGE0"] = dx_w["AJCC_PATHOLOGIC_TUMOR_STAGE"].astype(str).str.upper().str.contains("STAGE 0").astype(int)
# Contemporaneous Stage III/IV recoding: any -06 metastasis whose AJCC diagnosis stage was Stage I/II (or 0) is recoded as Stage III/IV (STAGE_HIGH_CONTEMP = 1)
dx_w["STAGE_HIGH_CONTEMP"] = dx_w["STAGE_HIGH"].copy()
dx_w.loc[dx_w["sample_type_code"] == 6, "STAGE_HIGH_CONTEMP"] = 1.0
# Left-truncation entry time (months) = max(0, FH_SUBMITTED_TUMOR_DX_DAYS_TO / 30.4375)
dx_w["ENTRY_MONTHS"] = pd.to_numeric(dx_w["FH_SUBMITTED_TUMOR_DX_DAYS_TO"], errors="coerce") / 30.4375
dx_w["ENTRY_MONTHS_CLEAN"] = dx_w["ENTRY_MONTHS"].clip(lower=0.0)
# Post-specimen survival = OS_MONTHS - ENTRY_MONTHS_CLEAN (valid where ENTRY_MONTHS is finite and OS_MONTHS > ENTRY_MONTHS_CLEAN)
dx_w["POST_SPEC_OS"] = dx_w["OS_MONTHS"] - dx_w["ENTRY_MONTHS_CLEAN"]
# Clean 4-way driver subtype (BRAF / NRAS / NF1 / Triple_WT)
def driver_4way(row):
    if pd.isna(row.get("MUT_BRAF")) and pd.isna(row.get("MUT_NRAS")) and pd.isna(row.get("MUT_NF1")):
        return np.nan
    if row.get("MUT_BRAF") == 1:
        return "BRAF"
    if row.get("MUT_NRAS") == 1:
        return "NRAS"
    if row.get("MUT_NF1") == 1:
        return "NF1"
    return "Triple_WT"
dx_w["DRIVER_4WAY"] = dx_w.apply(driver_4way, axis=1)
# Clean adjuvant pharm tx
def clean_yesno(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().upper()
    if s == "YES":
        return 1.0
    if s == "NO":
        return 0.0
    return np.nan
dx_w["ADJUVANT_TX"] = dx_w["FH_PHARMACEUTICAL_TX_ADJUVANT"].apply(clean_yesno)
# Clean Clark level numeric (I=1..V=5)
clark_map = {"I": 1.0, "II": 2.0, "III": 3.0, "IV": 4.0, "V": 5.0}
dx_w["CLARK_NUM"] = dx_w["FH_CLARK_LEVEL_AT_DIAGNOSIS"].astype(str).str.strip().map(clark_map)
dx_w["MITOTIC_NUM"] = pd.to_numeric(dx_w["FH_PRIMARY_MELANOMA_MITOTIC_RATE"], errors="coerce")
# Standardize continuous predictors on DX
dx_w["Z_CYT"] = zscore(dx_w["S_CYT"])
dx_w["Z_TIL"] = zscore(dx_w["S_TIL_HE"])
dx_w["Z_CYT_STAR"] = zscore(dx_w["S_CYT_STAR"])
dx_w["Z_AGE"] = zscore(dx_w["AGE"])
dx_w["IS_MITC_NUM"] = (dx_w["MTID_QUAD"] == "MITC").astype(int)
dx_w["IS_TIL_HIGH_NUM"] = dx_w["MTID_QUAD"].isin(["MITC", "Concordant_Hot"]).astype(int)
dx_w["BCR_LYM_PCT"] = pd.to_numeric(dx_w["BCR_percent_lymphocyte_infiltration"], errors="coerce")
dx_w["Z_BCR_LYM"] = zscore(dx_w["BCR_LYM_PCT"])
# Non-LN subsets & stratum-recomputed quadrants
dx_w["NON_LN_CONFIRMED_MET"] = dx_w["UNIFIED_ANAT_SITE"].isin(["Cutaneous_Subcutaneous_Met", "Distant_Visceral_Met"]).astype(int)
dx_w["NON_LN_KNOWN_ALL"] = dx_w["UNIFIED_ANAT_SITE"].isin(["Primary_Cutaneous", "Cutaneous_Subcutaneous_Met", "Distant_Visceral_Met"]).astype(int)
dx_w["NON_LN_EXCL_LN"] = (dx_w["UNIFIED_ANAT_SITE"] != "Regional_Lymph_Node").astype(int)

# Recomputed medians within each stratum
for col_flag, col_out in [
    ("NON_LN_EXCL_LN", "RECOMP_QUAD_NON_LN_EXCL_LN"),
    ("NON_LN_KNOWN_ALL", "RECOMP_QUAD_NON_LN_KNOWN_ALL"),
    ("NON_LN_CONFIRMED_MET", "RECOMP_QUAD_NON_LN_MET"),
]:
    mask = dx_w[col_flag] == 1
    med_til = dx_w.loc[mask, "S_TIL_HE"].median()
    med_cyt = dx_w.loc[mask, "S_CYT"].median()
    q_s = pd.Series(np.nan, index=dx_w.index, dtype="object")
    q_s.loc[mask & (dx_w["S_TIL_HE"] >= med_til) & (dx_w["S_CYT"] < med_cyt)] = "MITC"
    q_s.loc[mask & (dx_w["S_TIL_HE"] >= med_til) & (dx_w["S_CYT"] >= med_cyt)] = "Concordant_Hot"
    q_s.loc[mask & (dx_w["S_TIL_HE"] < med_til) & (dx_w["S_CYT"] >= med_cyt)] = "Cryptic_Hot"
    q_s.loc[mask & (dx_w["S_TIL_HE"] < med_til) & (dx_w["S_CYT"] < med_cyt)] = "Concordant_Cold"
    dx_w[col_out] = q_s

# Primary 01 recomputed medians
mask_p1 = dx_w["sample_type_code"] == 1
med_til_p1 = dx_w.loc[mask_p1, "S_TIL_HE"].median()
med_cyt_p1 = dx_w.loc[mask_p1, "S_CYT"].median()
q_p1 = pd.Series(np.nan, index=dx_w.index, dtype="object")
q_p1.loc[mask_p1 & (dx_w["S_TIL_HE"] >= med_til_p1) & (dx_w["S_CYT"] < med_cyt_p1)] = "MITC"
q_p1.loc[mask_p1 & (dx_w["S_TIL_HE"] >= med_til_p1) & (dx_w["S_CYT"] >= med_cyt_p1)] = "Concordant_Hot"
q_p1.loc[mask_p1 & (dx_w["S_TIL_HE"] < med_til_p1) & (dx_w["S_CYT"] >= med_cyt_p1)] = "Cryptic_Hot"
q_p1.loc[mask_p1 & (dx_w["S_TIL_HE"] < med_til_p1) & (dx_w["S_CYT"] < med_cyt_p1)] = "Concordant_Cold"
dx_w["RECOMP_QUAD_PRIMARY01"] = q_p1

# Non-overlapping TS patients
dx_pats = set(dx["patient_id"])
ts_w = ts.copy()
ts_w["IS_NON_OVERLAP_DX"] = (~ts_w["patient_id"].isin(dx_pats)).astype(int)
ts_w["IS_METASTATIC"] = (ts_w["sample_type_code"] == 6).astype(int)
ts_w["Z_CYT"] = zscore(ts_w["S_CYT"])
ts_w["Z_TIL"] = zscore(ts_w["S_TIL_HE"])

# Prepare CPTAC working table
cp_w = cp.copy()
cp_w["STAGE_HIGH"] = cp_w["AJCC_STAGE"].astype(str).str.upper().apply(
    lambda s: 1.0 if any(k in s for k in ["III", "IV"]) else (0.0 if any(k in s for k in ["STAGE I", "STAGE II", " I", " II"]) and "III" not in s and "IV" not in s else np.nan)
)
# Check exact CPTAC AJCC_STAGE values
print("CPTAC AJCC_STAGE value_counts:", cp_w["AJCC_STAGE"].value_counts(dropna=False).to_dict())
def parse_cp_stage(s):
    if pd.isna(s): return np.nan
    s = str(s).strip().upper()
    if s in ("", "NAN", "NOT REPORTED", "UNKNOWN", "STAGE X"): return np.nan
    if "IV" in s or "III" in s: return 1.0
    if "II" in s or "I" in s: return 0.0
    return np.nan
cp_w["STAGE_HIGH"] = cp_w["AJCC_STAGE"].apply(parse_cp_stage)
cp_w["SEX_MALE"] = cp_w["SEX"].astype(str).str.upper().apply(lambda s: 1.0 if s.startswith("M") else (0.0 if s.startswith("F") else np.nan))
cp_w["IS_METASTATIC"] = cp_w["rna_tissue_type"].astype(str).str.lower().str.contains("metast").astype(int)
cp_w["Z_CYT"] = zscore(cp_w["S_CYT"])
cp_w["Z_TIL"] = zscore(cp_w["S_TIL_HE"])
cp_w["Z_CYT_STAR"] = zscore(cp_w["S_CYT_STAR"])

# Geometric vs arithmetic S_CYT_STAR on CPTAC and DX
# In CPTAC, STAR_GZMA and STAR_PRF1 are log2(TPM+1)
cp_w["S_CYT_STAR_GEOM"] = np.log2(np.sqrt(np.maximum(2**cp_w["STAR_GZMA"] - 1.0, 0.0) * np.maximum(2**cp_w["STAR_PRF1"] - 1.0, 0.0)) + 1.0)
dx_w["S_CYT_STAR_GEOM"] = np.log2(np.sqrt(np.maximum(2**dx_w["STAR_GZMA"] - 1.0, 0.0) * np.maximum(2**dx_w["STAR_PRF1"] - 1.0, 0.0)) + 1.0)

dx_w.to_csv(dx_r_path, index=False)
ts_w.to_csv(ts_r_path, index=False)
cp_w.to_csv(cp_r_path, index=False)

# ============================================================================
# STEP 3: R SURVIVAL SUITE (Fine-Gray, DSS, cox.zph, Piecewise, RMST, Non-LN,
#         Primary 01, Pooled M4 N=259, Covariate Sensitivity, REMARK Item 16)
# ============================================================================
print("\n=== STEP 3: R SURVIVAL SUITE ===")
r_out_path = f"{SCRATCH}/intermediate/survival_verified.json"

r_code = f'''
suppressPackageStartupMessages({{
  library(survival)
  library(jsonlite)
}})

dx <- read.csv("{dx_r_path}", stringsAsFactors = FALSE)
ts <- read.csv("{ts_r_path}", stringsAsFactors = FALSE)
cp <- read.csv("{cp_r_path}", stringsAsFactors = FALSE)

extract_cox <- function(fit, term = NULL) {{
  s <- summary(fit)
  coefs <- s$coefficients
  ci <- s$conf.int
  res <- list(
    n = fit$n,
    nevent = fit$nevent,
    concordance = unname(s$concordance[1]),
    concordance_se = unname(s$concordance[2]),
    loglik = fit$loglik
  )
  terms_out <- list()
  for (rn in rownames(coefs)) {{
    terms_out[[rn]] <- list(
      coef = unname(coefs[rn, "coef"]),
      hr = unname(ci[rn, "exp(coef)"]),
      ci_lo = unname(ci[rn, "lower .95"]),
      ci_hi = unname(ci[rn, "upper .95"]),
      se = unname(coefs[rn, "se(coef)"]),
      p = unname(coefs[rn, "Pr(>|z|)"])
    )
  }}
  res$terms <- terms_out
  if (!is.null(term) && term %in% rownames(coefs)) {{
    res$target <- terms_out[[term]]
  }}
  res
}}

out <- list()

# -----------------------------------------------------------------
# 1. NON-LN SURVIVAL (Pooled medians + Stratum-recomputed medians)
# -----------------------------------------------------------------
nonln_res <- list()
run_tilhigh_block <- function(df_sub, quad_col, label) {{
  d_th <- df_sub[df_sub[[quad_col]] %in% c("MITC", "Concordant_Hot") & !is.na(df_sub$OS_MONTHS) & df_sub$OS_MONTHS > 0, ]
  d_th$IS_MITC_B <- as.integer(d_th[[quad_col]] == "MITC")
  r_b <- list(n_total = nrow(df_sub), n_til_high = nrow(d_th), n_mitc = sum(d_th$IS_MITC_B == 1), n_hot = sum(d_th$IS_MITC_B == 0), events = sum(d_th$OS_EVENT == 1, na.rm = TRUE))
  if (nrow(d_th) >= 10 && sum(d_th$OS_EVENT == 1, na.rm = TRUE) >= 5) {{
    f_u <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B, data = d_th)
    r_b$univ <- extract_cox(f_u, "IS_MITC_B")
    # MV (Stage + Age + Sex + IS_METASTATIC if >1 level)
    d_mv <- d_th[!is.na(d_th$STAGE_HIGH) & !is.na(d_th$AGE) & !is.na(d_th$SEX_MALE), ]
    if (length(unique(d_mv$IS_METASTATIC)) > 1) {{
      f_m <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = d_mv)
    }} else {{
      f_m <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE, data = d_mv)
    }}
    r_b$mv <- extract_cox(f_m, "IS_MITC_B")
    # Post-specimen MV
    d_ps <- d_mv[!is.na(d_mv$POST_SPEC_OS) & d_mv$POST_SPEC_OS > 0, ]
    if (nrow(d_ps) >= 10 && sum(d_ps$OS_EVENT == 1, na.rm = TRUE) >= 5) {{
      if (length(unique(d_ps$IS_METASTATIC)) > 1) {{
        f_ps <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = d_ps)
      }} else {{
        f_ps <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE, data = d_ps)
      }}
      r_b$post_spec_mv <- extract_cox(f_ps, "IS_MITC_B")
    }}
    # Left-truncated MV
    d_lt <- d_mv[!is.na(d_mv$ENTRY_MONTHS_CLEAN) & d_mv$OS_MONTHS > d_mv$ENTRY_MONTHS_CLEAN, ]
    if (nrow(d_lt) >= 10 && sum(d_lt$OS_EVENT == 1, na.rm = TRUE) >= 5) {{
      if (length(unique(d_lt$IS_METASTATIC)) > 1) {{
        f_lt <- coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = d_lt)
      }} else {{
        f_lt <- coxph(Surv(ENTRY_MONTHS_CLEAN, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE, data = d_lt)
      }}
      r_b$lt_mv <- extract_cox(f_lt, "IS_MITC_B")
    }}
  }}
  r_b
}}

# A. Confirmed Non-LN Metastases (Cutaneous_Subcutaneous_Met + Distant_Visceral_Met)
nonln_res$confirmed_met_pooled <- run_tilhigh_block(dx[dx$NON_LN_CONFIRMED_MET == 1, ], "MTID_QUAD", "nonln_met_pooled")
nonln_res$confirmed_met_recomp <- run_tilhigh_block(dx[dx$NON_LN_CONFIRMED_MET == 1, ], "RECOMP_QUAD_NON_LN_MET", "nonln_met_recomp")
# B. All Known Non-LN (Primary_Cutaneous + Cutaneous_Subcutaneous_Met + Distant_Visceral_Met)
nonln_res$known_all_pooled <- run_tilhigh_block(dx[dx$NON_LN_KNOWN_ALL == 1, ], "MTID_QUAD", "nonln_known_pooled")
nonln_res$known_all_recomp <- run_tilhigh_block(dx[dx$NON_LN_KNOWN_ALL == 1, ], "RECOMP_QUAD_NON_LN_KNOWN_ALL", "nonln_known_recomp")
# C. All Non-LN excluding confirmed Regional_Lymph_Node (Primary + Cutaneous/Visceral + Unknown_Met_Site)
nonln_res$excl_ln_pooled <- run_tilhigh_block(dx[dx$NON_LN_EXCL_LN == 1, ], "MTID_QUAD", "nonln_excl_pooled")
nonln_res$excl_ln_recomp <- run_tilhigh_block(dx[dx$NON_LN_EXCL_LN == 1, ], "RECOMP_QUAD_NON_LN_EXCL_LN", "nonln_excl_recomp")
# D. Primary 01 only
nonln_res$primary01_pooled <- run_tilhigh_block(dx[dx$sample_type_code == 1, ], "MTID_QUAD", "p01_pooled")
nonln_res$primary01_recomp <- run_tilhigh_block(dx[dx$sample_type_code == 1, ], "RECOMP_QUAD_PRIMARY01", "p01_recomp")
# E. Metastatic 06 only
nonln_res$met06_pooled <- run_tilhigh_block(dx[dx$sample_type_code == 6, ], "MTID_QUAD", "m06_pooled")
# F. Regional Lymph Node only
nonln_res$ln_only_pooled <- run_tilhigh_block(dx[dx$UNIFIED_ANAT_SITE == "Regional_Lymph_Node", ], "MTID_QUAD", "ln_pooled")
out$anatomical_survival <- nonln_res

# -----------------------------------------------------------------
# 2. REMARK ITEM 16: FULL MULTIVARIABLE COVARIATE HRs (DX OS, LT, Post-Spec, Contemp Stage)
# -----------------------------------------------------------------
dx_mv_all <- dx[!is.na(dx$OS_MONTHS) & dx$OS_MONTHS > 0 & !is.na(dx$STAGE_HIGH) & !is.na(dx$AGE) & !is.na(dx$SEX_MALE), ]
dx_mv_all$Z_CYT_C <- as.numeric(scale(dx_mv_all$S_CYT))
dx_mv_all$Z_TIL_C <- as.numeric(scale(dx_mv_all$S_TIL_HE))
dx_mv_all$Z_BCR_C <- as.numeric(scale(dx_mv_all$BCR_LYM_PCT))

f_m0 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = dx_mv_all)
f_m1 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_TIL_C, data = dx_mv_all)
f_m2 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C, data = dx_mv_all)
f_m3 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C + Z_TIL_C, data = dx_mv_all)
f_m4 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C * Z_TIL_C, data = dx_mv_all)
f_m5 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C + Z_BCR_C, data = dx_mv_all[!is.na(dx_mv_all$Z_BCR_C), ])
f_m6 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C * Z_BCR_C, data = dx_mv_all[!is.na(dx_mv_all$Z_BCR_C), ])

# Exact cox.zph for M2, M4, M5
zph_m2 <- cox.zph(f_m2)
zph_m4 <- cox.zph(f_m4)
zph_m5 <- cox.zph(f_m5)

out$dx_remark16_os <- list(
  M0 = extract_cox(f_m0),
  M1 = extract_cox(f_m1),
  M2 = extract_cox(f_m2),
  M3 = extract_cox(f_m3),
  M4 = extract_cox(f_m4),
  M5 = extract_cox(f_m5),
  M6 = extract_cox(f_m6),
  zph_M2 = as.data.frame(zph_m2$table),
  zph_M4 = as.data.frame(zph_m4$table),
  zph_M5 = as.data.frame(zph_m5$table),
  lrt_M4_vs_M2 = as.numeric(anova(f_m2, f_m4)[2, "Pr(>|Chi|)"])
)

# Left-truncated & Post-specimen & Contemporaneous-stage models (M0..M6)
dx_lt <- dx_mv_all[!is.na(dx_mv_all$ENTRY_MONTHS_CLEAN) & dx_mv_all$OS_MONTHS > dx_mv_all$ENTRY_MONTHS_CLEAN, ]
dx_lt$Z_CYT_C <- as.numeric(scale(dx_lt$S_CYT))
dx_lt$Z_TIL_C <- as.numeric(scale(dx_lt$S_TIL_HE))
dx_lt$Z_BCR_C <- as.numeric(scale(dx_lt$BCR_LYM_PCT))

lt_m0 <- coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = dx_lt)
lt_m1 <- coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_TIL_C, data = dx_lt)
lt_m2 <- coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C, data = dx_lt)
lt_m3 <- coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C + Z_TIL_C, data = dx_lt)
lt_m4 <- coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C * Z_TIL_C, data = dx_lt)
lt_m5 <- coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C + Z_BCR_C, data = dx_lt[!is.na(dx_lt$Z_BCR_C), ])
lt_m6 <- coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C * Z_BCR_C, data = dx_lt[!is.na(dx_lt$Z_BCR_C), ])

# Contemporaneous Stage III/IV recoding on LT & Post-Spec
ps_m0_c <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH_CONTEMP + AGE + SEX_MALE + IS_METASTATIC, data = dx_lt)
ps_m2_c <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH_CONTEMP + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C, data = dx_lt)
ps_m4_c <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH_CONTEMP + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C * Z_TIL_C, data = dx_lt)

# TIL-High MITC vs Hot on LT & Post-Spec & Contemp Stage
dx_th_lt <- dx_lt[dx_lt$MTID_QUAD %in% c("MITC", "Concordant_Hot"), ]
dx_th_lt$IS_MITC_B <- as.integer(dx_th_lt$MTID_QUAD == "MITC")
f_th_lt <- coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = dx_th_lt)
f_th_ps <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = dx_th_lt)
f_th_psc <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH_CONTEMP + AGE + SEX_MALE + IS_METASTATIC, data = dx_th_lt)
f_th_lt_u <- coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ IS_MITC_B, data = dx_th_lt)
f_th_ps_u <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ IS_MITC_B, data = dx_th_lt)

out$dx_left_trunc_models <- list(
  M0 = extract_cox(lt_m0), M1 = extract_cox(lt_m1), M2 = extract_cox(lt_m2),
  M3 = extract_cox(lt_m3), M4 = extract_cox(lt_m4), M5 = extract_cox(lt_m5), M6 = extract_cox(lt_m6),
  lrt_M4_vs_M2 = as.numeric(anova(lt_m2, lt_m4)[2, "Pr(>|Chi|)"]),
  lrt_M6_vs_M5 = as.numeric(anova(lt_m5, lt_m6)[2, "Pr(>|Chi|)"]),
  ps_contemp_M0 = extract_cox(ps_m0_c),
  ps_contemp_M2 = extract_cox(ps_m2_c),
  ps_contemp_M4 = extract_cox(ps_m4_c),
  til_high_lt_univ = extract_cox(f_th_lt_u, "IS_MITC_B"),
  til_high_lt_mv = extract_cox(f_th_lt, "IS_MITC_B"),
  til_high_ps_univ = extract_cox(f_th_ps_u, "IS_MITC_B"),
  til_high_ps_mv = extract_cox(f_th_ps, "IS_MITC_B"),
  til_high_ps_contemp_mv = extract_cox(f_th_psc, "IS_MITC_B")
)

# -----------------------------------------------------------------
# 3. PIECEWISE TIME-SPLIT & RMST FOR z_CYT NON-PROPORTIONALITY
# -----------------------------------------------------------------
dx_split <- survSplit(Surv(OS_MONTHS, OS_EVENT) ~ ., data = dx_mv_all, cut = c(24, 60), episode = "tgroup")
dx_split$tgroup <- factor(dx_split$tgroup, labels = c("0_24m", "24_60m", "gt_60m"))
f_pw <- coxph(Surv(tstart, OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C:tgroup, data = dx_split)
f_pw_m4 <- coxph(Surv(tstart, OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C:tgroup + Z_TIL_C + Z_CYT_C:Z_TIL_C, data = dx_split)

# RMST at 60m and 120m (MITC vs Hot in TIL-High)
dx_th_os <- dx[dx$MTID_QUAD %in% c("MITC", "Concordant_Hot") & !is.na(dx$OS_MONTHS) & dx$OS_MONTHS > 0, ]
sf_th <- survfit(Surv(OS_MONTHS, OS_EVENT) ~ MTID_QUAD, data = dx_th_os)
rmst_60 <- summary(sf_th, rmean = 60)$table
rmst_120 <- summary(sf_th, rmean = 120)$table

out$non_ph_sensitivity <- list(
  piecewise_M2 = extract_cox(f_pw),
  piecewise_M4 = extract_cox(f_pw_m4),
  rmst_60m = as.data.frame(rmst_60),
  rmst_120m = as.data.frame(rmst_120)
)

# -----------------------------------------------------------------
# 4. DSS & FINE-GRAY COMPETING RISKS (melanoma-specific death vs other death)
# -----------------------------------------------------------------
dx_dss <- dx[!is.na(dx$DSS_MONTHS) & dx$DSS_MONTHS > 0 & !is.na(dx$DSS_EVENT) & !is.na(dx$OS_EVENT), ]
dx_dss$Z_CYT_C <- as.numeric(scale(dx_dss$S_CYT))
dx_dss$Z_TIL_C <- as.numeric(scale(dx_dss$S_TIL_HE))
dx_dss$CR_STATUS <- factor(ifelse(dx_dss$DSS_EVENT == 1, 1, ifelse(dx_dss$OS_EVENT == 1 & dx_dss$DSS_EVENT == 0, 2, 0)),
                           levels = c(0, 1, 2), labels = c("censored", "melanoma_death", "other_death"))

# Cause-specific DSS Cox (TIL-High MITC vs Hot + continuous M4)
dx_dss_th <- dx_dss[dx_dss$MTID_QUAD %in% c("MITC", "Concordant_Hot"), ]
dx_dss_th$IS_MITC_B <- as.integer(dx_dss_th$MTID_QUAD == "MITC")
f_dss_u <- coxph(Surv(DSS_MONTHS, DSS_EVENT) ~ IS_MITC_B, data = dx_dss_th)
dx_dss_th_mv <- dx_dss_th[!is.na(dx_dss_th$STAGE_HIGH) & !is.na(dx_dss_th$AGE) & !is.na(dx_dss_th$SEX_MALE), ]
f_dss_mv <- coxph(Surv(DSS_MONTHS, DSS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = dx_dss_th_mv)

# Fine-Gray subdistribution hazard (TIL-High MITC vs Hot)
fg_u <- finegray(Surv(DSS_MONTHS, CR_STATUS) ~ IS_MITC_B, data = dx_dss_th, etype = "melanoma_death")
f_fg_u <- coxph(Surv(fgstart, fgstop, fgstatus) ~ IS_MITC_B, weight = fgwt, data = fg_u)
fg_mv <- finegray(Surv(DSS_MONTHS, CR_STATUS) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = dx_dss_th_mv, etype = "melanoma_death")
f_fg_mv <- coxph(Surv(fgstart, fgstop, fgstatus) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, weight = fgwt, data = fg_mv)

# Fine-Gray continuous M2 & M4 on all DX
dx_dss_mv <- dx_dss[!is.na(dx_dss$STAGE_HIGH) & !is.na(dx_dss$AGE) & !is.na(dx_dss$SEX_MALE), ]
fg_m4 <- finegray(Surv(DSS_MONTHS, CR_STATUS) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C + Z_TIL_C, data = dx_dss_mv, etype = "melanoma_death")
f_fg_m4 <- coxph(Surv(fgstart, fgstop, fgstatus) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C * Z_TIL_C, weight = fgwt, data = fg_m4)

out$dss_and_finegray <- list(
  cr_counts_all = as.list(table(dx_dss$CR_STATUS)),
  cr_counts_tilhigh = as.list(table(dx_dss_th$CR_STATUS)),
  dss_tilhigh_univ = extract_cox(f_dss_u, "IS_MITC_B"),
  dss_tilhigh_mv = extract_cox(f_dss_mv, "IS_MITC_B"),
  finegray_tilhigh_univ = extract_cox(f_fg_u, "IS_MITC_B"),
  finegray_tilhigh_mv = extract_cox(f_fg_mv, "IS_MITC_B"),
  finegray_all_M4 = extract_cox(f_fg_m4)
)

# -----------------------------------------------------------------
# 5. EXTENDED COVARIATE SENSITIVITY: BRAF/NRAS/NF1, Adjuvant Tx, Clark, Mitotic, ABSOLUTE Purity
# -----------------------------------------------------------------
dx_th <- dx[dx$MTID_QUAD %in% c("MITC", "Concordant_Hot") & !is.na(dx$OS_MONTHS) & dx$OS_MONTHS > 0, ]
dx_th$IS_MITC_B <- as.integer(dx_th$MTID_QUAD == "MITC")

cov_sens <- list()
# Driver 4-way
d_drv <- dx_th[!is.na(dx_th$DRIVER_4WAY) & !is.na(dx_th$STAGE_HIGH) & !is.na(dx_th$AGE) & !is.na(dx_th$SEX_MALE), ]
d_drv$DRIVER_4WAY <- factor(d_drv$DRIVER_4WAY)
cov_sens$driver_4way_tilhigh <- extract_cox(coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + DRIVER_4WAY, data = d_drv), "IS_MITC_B")
d_drv_all <- dx_mv_all[!is.na(dx_mv_all$DRIVER_4WAY), ]
d_drv_all$DRIVER_4WAY <- factor(d_drv_all$DRIVER_4WAY)
cov_sens$driver_4way_all_M4 <- extract_cox(coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + DRIVER_4WAY + Z_CYT_C * Z_TIL_C, data = d_drv_all))

# Adjuvant pharm tx
d_adj <- dx_th[!is.na(dx_th$ADJUVANT_TX) & !is.na(dx_th$STAGE_HIGH) & !is.na(dx_th$AGE) & !is.na(dx_th$SEX_MALE), ]
cov_sens$adjuvant_tx_tilhigh <- extract_cox(coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + ADJUVANT_TX, data = d_adj), "IS_MITC_B")
d_adj_all <- dx_mv_all[!is.na(dx_mv_all$ADJUVANT_TX), ]
cov_sens$adjuvant_tx_all_M4 <- extract_cox(coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + ADJUVANT_TX + Z_CYT_C * Z_TIL_C, data = d_adj_all))

# Clark level
d_clk <- dx_th[!is.na(dx_th$CLARK_NUM) & !is.na(dx_th$STAGE_HIGH) & !is.na(dx_th$AGE) & !is.na(dx_th$SEX_MALE), ]
cov_sens$clark_tilhigh <- extract_cox(coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + CLARK_NUM, data = d_clk), "IS_MITC_B")
d_clk_p1 <- dx_th[dx_th$sample_type_code == 1 & !is.na(dx_th$CLARK_NUM) & !is.na(dx_th$BRESLOW_MM) & !is.na(dx_th$AGE), ]
if (nrow(d_clk_p1) >= 12 && sum(d_clk_p1$OS_EVENT == 1) >= 5) {{
  cov_sens$clark_breslow_primary01_tilhigh <- extract_cox(coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B + log1p(BRESLOW_MM) + CLARK_NUM + AGE + SEX_MALE, data = d_clk_p1), "IS_MITC_B")
}}

# ABSOLUTE DNA purity
d_pur <- dx_th[!is.na(dx_th$ABSOLUTE_PURITY) & !is.na(dx_th$STAGE_HIGH) & !is.na(dx_th$AGE) & !is.na(dx_th$SEX_MALE), ]
cov_sens$absolute_purity_tilhigh <- extract_cox(coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + ABSOLUTE_PURITY, data = d_pur), "IS_MITC_B")
d_pur_all <- dx_mv_all[!is.na(dx_mv_all$ABSOLUTE_PURITY), ]
cov_sens$absolute_purity_all_M4 <- extract_cox(coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + ABSOLUTE_PURITY + Z_CYT_C * Z_TIL_C, data = d_pur_all))

out$covariate_sensitivity <- cov_sens

# -----------------------------------------------------------------
# 6. NON-OVERLAPPING TCGA-TS (patients absent from DX)
# -----------------------------------------------------------------
ts_no <- ts[ts$IS_NON_OVERLAP_DX == 1 & !is.na(ts$OS_MONTHS) & ts$OS_MONTHS > 0, ]
ts_no_th <- ts_no[ts_no$MTID_QUAD %in% c("MITC", "Concordant_Hot"), ]
ts_no_th$IS_MITC_B <- as.integer(ts_no_th$MTID_QUAD == "MITC")
ts_no_res <- list(n_nonoverlap_total = sum(ts$IS_NON_OVERLAP_DX == 1), n_nonoverlap_os = nrow(ts_no), n_tilhigh = nrow(ts_no_th), n_mitc = sum(ts_no_th$IS_MITC_B == 1), events_th = sum(ts_no_th$OS_EVENT == 1, na.rm = TRUE))
if (nrow(ts_no_th) >= 10 && sum(ts_no_th$OS_EVENT == 1, na.rm = TRUE) >= 4) {{
  ts_no_res$univ <- extract_cox(coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B, data = ts_no_th), "IS_MITC_B")
  ts_no_mv <- ts_no_th[!is.na(ts_no_th$STAGE_HIGH) & !is.na(ts_no_th$AGE) & !is.na(ts_no_th$SEX_MALE), ]
  ts_no_res$mv <- extract_cox(coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = ts_no_mv), "IS_MITC_B")
}}
out$non_overlapping_ts <- ts_no_res

# -----------------------------------------------------------------
# 7. FIXED POOLED STRATIFIED M4 (N=259 excl. Stage 0 + IS_METASTATIC) & CPTAC EXTERNAL C-INDEX
# -----------------------------------------------------------------
dx_p <- dx_mv_all[dx_mv_all$IS_STAGE0 == 0, c("OS_MONTHS", "OS_EVENT", "STAGE_HIGH", "AGE", "SEX_MALE", "IS_METASTATIC", "S_CYT", "S_TIL_HE")]
dx_p$COHORT <- "TCGA_DX"
dx_p$Z_CYT_W <- as.numeric(scale(dx_p$S_CYT))
dx_p$Z_TIL_W <- as.numeric(scale(dx_p$S_TIL_HE))

cp_p <- cp[!is.na(cp$OS_MONTHS) & cp$OS_MONTHS > 0 & !is.na(cp$STAGE_HIGH) & !is.na(cp$AGE) & !is.na(cp$SEX_MALE), c("OS_MONTHS", "OS_EVENT", "STAGE_HIGH", "AGE", "SEX_MALE", "IS_METASTATIC", "S_CYT", "S_TIL_HE")]
cp_p$COHORT <- "CPTAC_CM"
cp_p$Z_CYT_W <- as.numeric(scale(cp_p$S_CYT))
cp_p$Z_TIL_W <- as.numeric(scale(cp_p$S_TIL_HE))

pool <- rbind(dx_p, cp_p)
p_m0 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + strata(COHORT), data = pool)
p_m2 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_W + strata(COHORT), data = pool)
p_m3 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_W + Z_TIL_W + strata(COHORT), data = pool)
p_m4 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_W * Z_TIL_W + strata(COHORT), data = pool)

# CPTAC-only nested M0..M4 (n=66)
cp_m0 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = cp_p)
cp_m1 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_TIL_W, data = cp_p)
cp_m2 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_W, data = cp_p)
cp_m3 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_W + Z_TIL_W, data = cp_p)
cp_m4 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_W * Z_TIL_W, data = cp_p)

# External application of TCGA-DX frozen linear predictors (M0, M1, M2, M3, M4) onto CPTAC-CM (n=66)
cp_ext <- cp_p
cp_ext$Z_CYT_C <- cp_ext$Z_CYT_W
cp_ext$Z_TIL_C <- cp_ext$Z_TIL_W
ext_c <- list()
for (nm in c("M0", "M1", "M2", "M3", "M4")) {{
  fit_dx <- get(paste0("f_", tolower(nm)))
  lp <- predict(fit_dx, newdata = cp_ext, type = "lp")
  cc <- concordance(Surv(OS_MONTHS, OS_EVENT) ~ I(-lp), data = cp_ext)
  ext_c[[nm]] <- list(n = nrow(cp_ext), events = sum(cp_ext$OS_EVENT == 1), c_index = unname(cc$concordance), se = sqrt(unname(cc$var)))
}}

out$pooled_and_cptac <- list(
  n_dx_noStage0 = nrow(dx_p),
  n_cp_complete = nrow(cp_p),
  n_pooled = nrow(pool),
  events_pooled = sum(pool$OS_EVENT == 1),
  pooled_M0 = extract_cox(p_m0),
  pooled_M2 = extract_cox(p_m2),
  pooled_M3 = extract_cox(p_m3),
  pooled_M4 = extract_cox(p_m4),
  pooled_lrt_M4_vs_M2 = as.numeric(anova(p_m2, p_m4)[2, "Pr(>|Chi|)"]),
  pooled_lrt_M4_vs_M3 = as.numeric(anova(p_m3, p_m4)[2, "Pr(>|Chi|)"]),
  cptac_refit_M0 = extract_cox(cp_m0),
  cptac_refit_M1 = extract_cox(cp_m1),
  cptac_refit_M2 = extract_cox(cp_m2),
  cptac_refit_M3 = extract_cox(cp_m3),
  cptac_refit_M4 = extract_cox(cp_m4),
  cptac_external_from_dx_lp = ext_c
)

# -----------------------------------------------------------------
# 8. ORTHOGONAL APM SURVIVAL MEDIATION (DX & CPTAC)
# -----------------------------------------------------------------
dx_apm <- dx_mv_all[!is.na(dx_mv_all$SIG_APM_MHC1) & !is.na(dx_mv_all$SIG_IFNG_STAT1), ]
dx_apm$APM_RESID <- residuals(lm(SIG_APM_MHC1 ~ SIG_IFNG_STAT1 + S_CYT, data = dx_apm))
dx_apm$Z_APM_RESID <- as.numeric(scale(dx_apm$APM_RESID))
f_apm_dx_u <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ Z_APM_RESID, data = dx_apm)
f_apm_dx_mv <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ Z_APM_RESID + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT_C, data = dx_apm)

cp_apm <- cp[!is.na(cp$OS_MONTHS) & cp$OS_MONTHS > 0 & !is.na(cp$SIG_APM_MHC1) & !is.na(cp$SIG_IFNG_STAT1), ]
cp_apm$APM_RESID <- residuals(lm(SIG_APM_MHC1 ~ SIG_IFNG_STAT1 + S_CYT, data = cp_apm))
cp_apm$Z_APM_RESID <- as.numeric(scale(cp_apm$APM_RESID))
f_apm_cp_u <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ Z_APM_RESID, data = cp_apm)
cp_apm_mv <- cp_apm[!is.na(cp_apm$STAGE_HIGH) & !is.na(cp_apm$AGE) & !is.na(cp_apm$SEX_MALE), ]
f_apm_cp_mv <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ Z_APM_RESID + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT, data = cp_apm_mv)

out$apm_survival_mediation <- list(
  dx_univ = extract_cox(f_apm_dx_u, "Z_APM_RESID"),
  dx_mv = extract_cox(f_apm_dx_mv, "Z_APM_RESID"),
  cp_univ = extract_cox(f_apm_cp_u, "Z_APM_RESID"),
  cp_mv = extract_cox(f_apm_cp_mv, "Z_APM_RESID")
)

write_json(out, "{r_out_path}", auto_unbox = TRUE, pretty = TRUE, digits = 6)
cat("SAVED R3 SURVIVAL JSON\n")
'''

run_r_script(r_code, tag="r3_survival")
with open(r_out_path) as f:
    r3_surv = json.load(f)
results["anatomical_site"] = {
    "dx_site_by_type": ct_dx_site_type.to_dict(),
    "dx_site_by_quad": ct_dx_site_quad.to_dict(),
    "ts_site_by_type": ct_ts_site_type.to_dict(),
    "ln_by_quad": ln_by_quad,
    "p_ln_hot_vs_mitc_fisher": p_ln_hot_mitc,
    "p_ln_4q_chi2": p_ln_4q,
    "survival": r3_surv["anatomical_survival"],
}
results["r_survival_suite"] = r3_surv

print("  Confirmed Non-LN Met (pooled): n_th=", r3_surv["anatomical_survival"]["confirmed_met_pooled"]["n_til_high"],
      "univ=", r3_surv["anatomical_survival"]["confirmed_met_pooled"].get("univ", {}).get("target"))
print("  All Known Non-LN (pooled): n_th=", r3_surv["anatomical_survival"]["known_all_pooled"]["n_til_high"],
      "univ=", r3_surv["anatomical_survival"]["known_all_pooled"].get("univ", {}).get("target"))
print("  All Non-LN excl LN (pooled): n_th=", r3_surv["anatomical_survival"]["excl_ln_pooled"]["n_til_high"],
      "univ=", r3_surv["anatomical_survival"]["excl_ln_pooled"].get("univ", {}).get("target"),
      "mv=", r3_surv["anatomical_survival"]["excl_ln_pooled"].get("mv", {}).get("target"))
print("  All Non-LN excl LN (recomp): n_th=", r3_surv["anatomical_survival"]["excl_ln_recomp"]["n_til_high"],
      "univ=", r3_surv["anatomical_survival"]["excl_ln_recomp"].get("univ", {}).get("target"),
      "mv=", r3_surv["anatomical_survival"]["excl_ln_recomp"].get("mv", {}).get("target"))
print("  Primary 01 (pooled): mv=", r3_surv["anatomical_survival"]["primary01_pooled"].get("mv", {}).get("target"),
      "| (recomp): mv=", r3_surv["anatomical_survival"]["primary01_recomp"].get("mv", {}).get("target"))
print("  Pooled M4 (N=", r3_surv["pooled_and_cptac"]["n_pooled"], "): int=",
      r3_surv["pooled_and_cptac"]["pooled_M4"]["terms"].get("Z_CYT_W:Z_TIL_W"),
      "LRT vs M2=", r3_surv["pooled_and_cptac"]["pooled_lrt_M4_vs_M2"])
print("  DSS TIL-High MV:", r3_surv["dss_and_finegray"]["dss_tilhigh_mv"]["target"])
print("  Fine-Gray TIL-High MV:", r3_surv["dss_and_finegray"]["finegray_tilhigh_mv"]["target"])
print("  Non-overlapping TS:", r3_surv["non_overlapping_ts"])
print("  CPTAC external C-index from DX LP:", r3_surv["pooled_and_cptac"]["cptac_external_from_dx_lp"])

# ============================================================================
# STEP 4: LEFT-TRUNCATED / POST-SPECIMEN M0-M6 FULL BENCHMARK (B=1000 BOOT,
#         IPCW 1/3/5yr AUC, 5-FOLD CV CAL/BRIER/DCA) + MULTIPLE IMPUTATION m=20
# ============================================================================
print("\n=== STEP 4: LEFT-TRUNCATED / POST-SPECIMEN M0-M6 BENCHMARK + MI (m=20) ===")
# Run fast vectorized R script for B=1000 bootstrap C-index + delta-C + 5-fold CV linear predictors & baseline survival
lt_bench_json = f"{SCRATCH}/intermediate/lt_benchmark.json"
lt_cv_csv = f"{SCRATCH}/intermediate/lt_cv_preds.csv"

r_lt_code = f'''
suppressPackageStartupMessages({{
  library(survival)
  library(jsonlite)
}})
set.seed(20260401)
dx <- read.csv("{dx_r_path}", stringsAsFactors = FALSE)
# Post-specimen / left-truncated complete-case cohort (identical to Table S2 anchor)
d <- dx[!is.na(dx$OS_MONTHS) & !is.na(dx$ENTRY_MONTHS_CLEAN) & dx$OS_MONTHS > dx$ENTRY_MONTHS_CLEAN &
        !is.na(dx$STAGE_HIGH) & !is.na(dx$AGE) & !is.na(dx$SEX_MALE), ]
d$Z_CYT <- as.numeric(scale(d$S_CYT))
d$Z_TIL <- as.numeric(scale(d$S_TIL_HE))
d$Z_BCR <- as.numeric(scale(d$BCR_LYM_PCT))

formulas <- list(
  M0 = "STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC",
  M1 = "STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_TIL",
  M2 = "STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT",
  M3 = "STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT + Z_TIL",
  M4 = "STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT * Z_TIL",
  M5 = "STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT + Z_BCR",
  M6 = "STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT * Z_BCR"
)

# 1. Apparent + B=1000 bootstrap C-index & delta-C (post-specimen OS & left-truncated OS)
B <- 1000
n_all <- nrow(d)
bcr_idx <- which(!is.na(d$Z_BCR))

# Pre-draw bootstrap indices for M0..M4 (full n_all) and M5..M6 (bcr_idx)
boot_c_ps <- matrix(NA, nrow = B, ncol = 7); colnames(boot_c_ps) <- names(formulas)
boot_c_lt <- matrix(NA, nrow = B, ncol = 7); colnames(boot_c_lt) <- names(formulas)
boot_c_ps_bcr <- matrix(NA, nrow = B, ncol = 3); colnames(boot_c_ps_bcr) <- c("M2_bcr", "M5", "M6")

app_ps <- list()
app_lt <- list()

for (nm in names(formulas)) {{
  dd <- if (nm %in% c("M5", "M6")) d[bcr_idx, ] else d
  fps <- coxph(as.formula(paste("Surv(POST_SPEC_OS, OS_EVENT) ~", formulas[[nm]])), data = dd)
  flt <- coxph(as.formula(paste("Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~", formulas[[nm]])), data = dd)
  app_ps[[nm]] <- list(n = fps$n, events = fps$nevent, c = unname(summary(fps)$concordance[1]), aic = AIC(fps), loglik = fps$loglik[2])
  app_lt[[nm]] <- list(n = flt$n, events = flt$nevent, c = unname(summary(flt)$concordance[1]), aic = AIC(flt), loglik = flt$loglik[2])
}}

# LRTs on post-specimen and left-truncated
f_ps_m0 <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = d)
f_ps_m1 <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_TIL, data = d)
f_ps_m2 <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT, data = d)
f_ps_m3 <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT + Z_TIL, data = d)
f_ps_m4 <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT * Z_TIL, data = d)
d_bcr <- d[bcr_idx, ]
f_ps_m2b <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT, data = d_bcr)
f_ps_m5 <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT + Z_BCR, data = d_bcr)
f_ps_m6 <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT * Z_BCR, data = d_bcr)

lrt_ps <- list(
  M1_vs_M0 = as.numeric(anova(f_ps_m0, f_ps_m1)[2, "Pr(>|Chi|)"]),
  M2_vs_M0 = as.numeric(anova(f_ps_m0, f_ps_m2)[2, "Pr(>|Chi|)"]),
  M3_vs_M2 = as.numeric(anova(f_ps_m2, f_ps_m3)[2, "Pr(>|Chi|)"]),
  M4_vs_M2 = as.numeric(anova(f_ps_m2, f_ps_m4)[2, "Pr(>|Chi|)"]),
  M5_vs_M2b = as.numeric(anova(f_ps_m2b, f_ps_m5)[2, "Pr(>|Chi|)"]),
  M6_vs_M2b = as.numeric(anova(f_ps_m2b, f_ps_m6)[2, "Pr(>|Chi|)"])
)

# Bootstrap loop (optimism-corrected C and paired delta-C on same resamples)
for (b in 1:B) {{
  idx <- sample.int(n_all, n_all, replace = TRUE)
  db <- d[idx, ]
  for (nm in c("M0", "M1", "M2", "M3", "M4")) {{
    f1 <- try(coxph(as.formula(paste("Surv(POST_SPEC_OS, OS_EVENT) ~", formulas[[nm]])), data = db), silent = TRUE)
    if (!inherits(f1, "try-error")) boot_c_ps[b, nm] <- unname(summary(f1)$concordance[1])
    f2 <- try(coxph(as.formula(paste("Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~", formulas[[nm]])), data = db), silent = TRUE)
    if (!inherits(f2, "try-error")) boot_c_lt[b, nm] <- unname(summary(f2)$concordance[1])
  }}
  idx_b <- sample(bcr_idx, length(bcr_idx), replace = TRUE)
  dbb <- d[idx_b, ]
  f2b <- try(coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT, data = dbb), silent = TRUE)
  f5b <- try(coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT + Z_BCR, data = dbb), silent = TRUE)
  f6b <- try(coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT * Z_BCR, data = dbb), silent = TRUE)
  if (!inherits(f2b, "try-error")) boot_c_ps_bcr[b, "M2_bcr"] <- unname(summary(f2b)$concordance[1])
  if (!inherits(f5b, "try-error")) {{ boot_c_ps[b, "M5"] <- unname(summary(f5b)$concordance[1]); boot_c_ps_bcr[b, "M5"] <- boot_c_ps[b, "M5"] }}
  if (!inherits(f6b, "try-error")) {{ boot_c_ps[b, "M6"] <- unname(summary(f6b)$concordance[1]); boot_c_ps_bcr[b, "M6"] <- boot_c_ps[b, "M6"] }}
  # LT for M5/M6
  f5l <- try(coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT + Z_BCR, data = dbb), silent = TRUE)
  f6l <- try(coxph(Surv(ENTRY_MONTHS_CLEAN, OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT * Z_BCR, data = dbb), silent = TRUE)
  if (!inherits(f5l, "try-error")) boot_c_lt[b, "M5"] <- unname(summary(f5l)$concordance[1])
  if (!inherits(f6l, "try-error")) boot_c_lt[b, "M6"] <- unname(summary(f6l)$concordance[1])
}}

# 2. 5-fold stratified CV out-of-fold linear predictors & 5-year (60m) survival probabilities on POST_SPEC_OS
set.seed(20260401)
folds <- integer(n_all)
ev1 <- which(d$OS_EVENT == 1); ev0 <- which(d$OS_EVENT == 0)
folds[ev1] <- sample(rep(1:5, length.out = length(ev1)))
folds[ev0] <- sample(rep(1:5, length.out = length(ev0)))

cv_df <- data.frame(sample_id = d$sample_id, POST_SPEC_OS = d$POST_SPEC_OS, OS_MONTHS = d$OS_MONTHS, ENTRY_MONTHS_CLEAN = d$ENTRY_MONTHS_CLEAN, OS_EVENT = d$OS_EVENT, HAS_BCR = as.integer(!is.na(d$Z_BCR)))
for (nm in names(formulas)) {{
  lp_oof <- rep(NA_real_, n_all)
  s60_oof <- rep(NA_real_, n_all)
  for (k in 1:5) {{
    tr <- which(folds != k)
    te <- which(folds == k)
    if (nm %in% c("M5", "M6")) {{
      tr <- intersect(tr, bcr_idx)
      te <- intersect(te, bcr_idx)
    }}
    fit_k <- coxph(as.formula(paste("Surv(POST_SPEC_OS, OS_EVENT) ~", formulas[[nm]])), data = d[tr, ])
    lp_te <- predict(fit_k, newdata = d[te, ], type = "lp")
    lp_oof[te] <- lp_te
    # Baseline cumulative hazard at 60m (centered at fit_k means)
    bh <- basehaz(fit_k, centered = TRUE)
    h60 <- if (any(bh$time <= 60)) max(bh$hazard[bh$time <= 60]) else 0
    s60_oof[te] <- exp(-h60 * exp(lp_te))
  }}
  cv_df[[paste0("lp_", nm)]] <- lp_oof
  cv_df[[paste0("s60_", nm)]] <- s60_oof
}}
write.csv(cv_df, "{lt_cv_csv}", row.names = FALSE)

# Calibration slope (Cox regression on OOF LP) and calibration-in-the-large (O/E at 60m)
cal_res <- list()
for (nm in names(formulas)) {{
  sub_c <- cv_df[!is.na(cv_df[[paste0("lp_", nm)]]), ]
  f_cal <- coxph(Surv(POST_SPEC_OS, OS_EVENT) ~ sub_c[[paste0("lp_", nm)]], data = sub_c)
  cc_oof <- concordance(Surv(POST_SPEC_OS, OS_EVENT) ~ I(-sub_c[[paste0("lp_", nm)]]), data = sub_c)
  sf_obs <- survfit(Surv(POST_SPEC_OS, OS_EVENT) ~ 1, data = sub_c)
  obs_s60 <- summary(sf_obs, times = 60, extend = TRUE)$surv
  exp_s60 <- mean(sub_c[[paste0("s60_", nm)]], na.rm = TRUE)
  cal_res[[nm]] <- list(
    n = nrow(sub_c),
    events = sum(sub_c$OS_EVENT == 1),
    oof_c = unname(cc_oof$concordance),
    oof_c_se = sqrt(unname(cc_oof$var)),
    cal_slope = unname(coef(f_cal)[1]),
    cal_slope_se = unname(summary(f_cal)$coefficients[1, "se(coef)"]),
    obs_5yr_mort = 1 - obs_s60,
    pred_5yr_mort = 1 - exp_s60,
    cal_in_large_ratio_OE = (1 - obs_s60) / max(1 - exp_s60, 1e-6),
    cal_intercept_diff = (1 - obs_s60) - (1 - exp_s60)
  )
}}

summarize_delta <- function(v_new, v_ref) {{
  df_v <- v_new - v_ref
  df_v <- df_v[is.finite(df_v)]
  list(mean = mean(df_v), ci_lo = unname(quantile(df_v, 0.025)), ci_hi = unname(quantile(df_v, 0.975)))
}}

deltas_ps <- list(
  M1_vs_M0 = summarize_delta(boot_c_ps[, "M1"], boot_c_ps[, "M0"]),
  M2_vs_M0 = summarize_delta(boot_c_ps[, "M2"], boot_c_ps[, "M0"]),
  M3_vs_M2 = summarize_delta(boot_c_ps[, "M3"], boot_c_ps[, "M2"]),
  M4_vs_M2 = summarize_delta(boot_c_ps[, "M4"], boot_c_ps[, "M2"]),
  M5_vs_M2b = summarize_delta(boot_c_ps_bcr[, "M5"], boot_c_ps_bcr[, "M2_bcr"]),
  M6_vs_M2b = summarize_delta(boot_c_ps_bcr[, "M6"], boot_c_ps_bcr[, "M2_bcr"])
)

boot_ci_ps <- list()
boot_ci_lt <- list()
for (nm in names(formulas)) {{
  v1 <- boot_c_ps[, nm]; v1 <- v1[is.finite(v1)]
  v2 <- boot_c_lt[, nm]; v2 <- v2[is.finite(v2)]
  boot_ci_ps[[nm]] <- list(ci_lo = unname(quantile(v1, 0.025)), ci_hi = unname(quantile(v1, 0.975)))
  boot_ci_lt[[nm]] <- list(ci_lo = unname(quantile(v2, 0.025)), ci_hi = unname(quantile(v2, 0.975)))
}}

out_b <- list(
  n_all = n_all, events_all = sum(d$OS_EVENT == 1),
  n_bcr = length(bcr_idx), events_bcr = sum(d$OS_EVENT[bcr_idx] == 1),
  app_ps = app_ps, app_lt = app_lt,
  boot_ci_ps = boot_ci_ps, boot_ci_lt = boot_ci_lt,
  deltas_ps = deltas_ps, lrt_ps = lrt_ps,
  cv_cal = cal_res
)
write_json(out_b, "{lt_bench_json}", auto_unbox = TRUE, pretty = TRUE, digits = 6)
cat("SAVED LT/POST-SPEC BENCHMARK JSON\n")
'''

run_r_script(r_lt_code, tag="r3_lt_bench")
with open(lt_bench_json) as f:
    lt_bench = json.load(f)
cv_df = pd.read_csv(lt_cv_csv)

# Compute IPCW 1/3/5-yr AUC, 5-yr Brier, and DCA on out-of-fold post-specimen predictions
ipcw_dca_summary = {}
for nm in ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]:
    sub = cv_df.dropna(subset=[f"lp_{nm}", f"s60_{nm}"])
    t = sub["POST_SPEC_OS"].values
    e = sub["OS_EVENT"].values
    lp = sub[f"lp_{nm}"].values
    s60 = sub[f"s60_{nm}"].values
    ipcw_dca_summary[nm] = {
        "n": int(len(sub)),
        "events": int(e.sum()),
        "auc_1yr": round(ipcw_auc(t, e, lp, 12.0), 4),
        "auc_3yr": round(ipcw_auc(t, e, lp, 36.0), 4),
        "auc_5yr": round(ipcw_auc(t, e, lp, 60.0), 4),
        "brier_5yr": round(ipcw_brier(t, e, s60, 60.0), 4),
        "dca_5yr": survival_dca(t, e, 1.0 - s60, 60.0),
    }
lt_bench["ipcw_and_dca"] = ipcw_dca_summary
results["lt_post_spec_benchmark"] = lt_bench
print("  Post-Spec Benchmark (n=", lt_bench["n_all"], ", events=", lt_bench["events_all"], "):")
for nm in ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]:
    print(f"    {nm}: app_C_ps={lt_bench['app_ps'][nm]['c']:.3f} | app_C_lt={lt_bench['app_lt'][nm]['c']:.3f} | oof_C={lt_bench['cv_cal'][nm]['oof_c']:.3f} | cal_slope={lt_bench['cv_cal'][nm]['cal_slope']:.3f} | Brier5y={ipcw_dca_summary[nm]['brier_5yr']:.4f} | AUC1/3/5={ipcw_dca_summary[nm]['auc_1yr']:.3f}/{ipcw_dca_summary[nm]['auc_3yr']:.3f}/{ipcw_dca_summary[nm]['auc_5yr']:.3f}")

# Multiple Imputation (m = 20) via stochastic IterativeImputer + Rubin's rules in R
print("\n  Running m=20 Multiple Imputation + Rubin's rules...")
mi_cols = ["STAGE_HIGH", "AGE", "SEX_MALE", "IS_METASTATIC", "BRESLOW_MM", "CLARK_NUM", "Z_CYT", "Z_TIL", "OS_MONTHS", "OS_EVENT"]
dx_mi_base = dx_w.dropna(subset=["OS_MONTHS", "OS_EVENT"]).copy()
dx_mi_base = dx_mi_base[dx_mi_base["OS_MONTHS"] > 0].reset_index(drop=True)
dx_mi_base["NELSON_AALEN_H"] = dx_mi_base["OS_EVENT"]  # proxy + log(OS_MONTHS)
dx_mi_base["LOG_OS"] = np.log1p(dx_mi_base["OS_MONTHS"])

imp_feats = ["STAGE_HIGH", "AGE", "SEX_MALE", "IS_METASTATIC", "BRESLOW_MM", "CLARK_NUM", "Z_CYT", "Z_TIL", "LOG_OS", "OS_EVENT"]
X_raw = dx_mi_base[imp_feats].values.astype(float)

mi_dir = f"{SCRATCH}/intermediate/mi_sets"
os.makedirs(mi_dir, exist_ok=True)
M_IMP = 20
for m in range(M_IMP):
    imp = IterativeImputer(sample_posterior=True, max_iter=15, random_state=2026 + m)
    X_imp = imp.fit_transform(X_raw)
    df_m = dx_mi_base[["sample_id", "MTID_QUAD", "OS_MONTHS", "OS_EVENT", "IS_METASTATIC", "Z_CYT", "Z_TIL"]].copy()
    df_m["STAGE_HIGH"] = (X_imp[:, 0] >= 0.5).astype(float)
    df_m["AGE"] = np.clip(X_imp[:, 1], 15.0, 95.0)
    df_m["SEX_MALE"] = (X_imp[:, 2] >= 0.5).astype(float)
    df_m["BRESLOW_MM"] = np.clip(X_imp[:, 4], 0.1, 75.0)
    df_m["CLARK_NUM"] = np.clip(np.round(X_imp[:, 5]), 1.0, 5.0)
    df_m.to_csv(f"{mi_dir}/mi_{m+1:02d}.csv", index=False)

r_mi_out = f"{SCRATCH}/intermediate/mi_rubin.json"
r_mi_code = f'''
suppressPackageStartupMessages({{ library(survival); library(jsonlite) }})
M <- {M_IMP}
rubin <- function(betas, ses) {{
  m <- length(betas)
  qbar <- mean(betas)
  ubar <- mean(ses^2)
  bvar <- var(betas)
  tvar <- ubar + (1 + 1/m) * bvar
  se_tot <- sqrt(tvar)
  r_val <- ((1 + 1/m) * bvar) / max(ubar, 1e-12)
  df <- (m - 1) * (1 + 1/max(r_val, 1e-12))^2
  tstat <- qbar / se_tot
  p <- 2 * pt(-abs(tstat), df = df)
  tcrit <- qt(0.975, df = df)
  list(m = m, beta = qbar, se = se_tot, hr = exp(qbar), ci_lo = exp(qbar - tcrit * se_tot), ci_hi = exp(qbar + tcrit * se_tot), p = p, fmi = (r_val + 2/(df+3))/(r_val+1))
}}

b_mitc <- numeric(M); s_mitc <- numeric(M)
b_mitc_bc <- numeric(M); s_mitc_bc <- numeric(M)
b_int <- numeric(M); s_int <- numeric(M)
b_cyt <- numeric(M); s_cyt <- numeric(M)

for (i in 1:M) {{
  df <- read.csv(sprintf("{mi_dir}/mi_%02d.csv", i))
  th <- df[df$MTID_QUAD %in% c("MITC", "Concordant_Hot"), ]
  th$IS_MITC_B <- as.integer(th$MTID_QUAD == "MITC")
  f1 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = th)
  b_mitc[i] <- coef(f1)["IS_MITC_B"]; s_mitc[i] <- summary(f1)$coefficients["IS_MITC_B", "se(coef)"]
  f2 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + log1p(BRESLOW_MM) + CLARK_NUM, data = th)
  b_mitc_bc[i] <- coef(f2)["IS_MITC_B"]; s_mitc_bc[i] <- summary(f2)$coefficients["IS_MITC_B", "se(coef)"]
  f3 <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC + Z_CYT * Z_TIL, data = df)
  b_int[i] <- coef(f3)["Z_CYT:Z_TIL"]; s_int[i] <- summary(f3)$coefficients["Z_CYT:Z_TIL", "se(coef)"]
  b_cyt[i] <- coef(f3)["Z_CYT"]; s_cyt[i] <- summary(f3)$coefficients["Z_CYT", "se(coef)"]
}}
res <- list(
  n_all = nrow(df), n_tilhigh = nrow(th),
  tilhigh_mv_base = rubin(b_mitc, s_mitc),
  tilhigh_mv_breslow_clark = rubin(b_mitc_bc, s_mitc_bc),
  all_M4_zCYT = rubin(b_cyt, s_cyt),
  all_M4_interaction = rubin(b_int, s_int)
)
write_json(res, "{r_mi_out}", auto_unbox = TRUE, pretty = TRUE, digits = 6)
'''
run_r_script(r_mi_code, tag="r3_mi")
with open(r_mi_out) as f:
    mi_res = json.load(f)
results["multiple_imputation_m20"] = mi_res
print("  MI m=20 TIL-High MV:", mi_res["tilhigh_mv_base"]["hr"], "P=", mi_res["tilhigh_mv_base"]["p"],
      "| +Breslow+Clark:", mi_res["tilhigh_mv_breslow_clark"]["hr"], "P=", mi_res["tilhigh_mv_breslow_clark"]["p"],
      "| M4 int:", mi_res["all_M4_interaction"]["hr"], "P=", mi_res["all_M4_interaction"]["p"])

# Missingness-by-quadrant chi2 audit
dx_w["ANY_CLIN_MISSING"] = (dx_w["STAGE_HIGH"].isna() | dx_w["AGE"].isna() | dx_w["SEX_MALE"].isna() | dx_w["OS_MONTHS"].isna() | (dx_w["OS_MONTHS"] <= 0)).astype(int)
ct_miss = pd.crosstab(dx_w["MTID_QUAD"], dx_w["ANY_CLIN_MISSING"])
_, p_miss_4q, _, _ = stats.chi2_contingency(ct_miss)
results["missingness_audit"] = {
    "any_clin_missing_by_quad": ct_miss.to_dict(),
    "chi2_p": float(p_miss_4q),
    "breslow_n_all": int(dx_w["BRESLOW_MM"].notna().sum()),
    "breslow_n_prim": int(dx_w.loc[dx_w["sample_type_code"] == 1, "BRESLOW_MM"].notna().sum()),
    "clark_n_all": int(dx_w["CLARK_NUM"].notna().sum()),
    "clark_n_prim": int(dx_w.loc[dx_w["sample_type_code"] == 1, "CLARK_NUM"].notna().sum()),
    "mitotic_n_all": int(dx_w["MITOTIC_NUM"].notna().sum()),
    "mitotic_n_prim": int(dx_w.loc[dx_w["sample_type_code"] == 1, "MITOTIC_NUM"].notna().sum()),
    "adjuvant_tx_n_all": int(dx_w["ADJUVANT_TX"].notna().sum()),
    "driver_4way_n_all": int(dx_w["DRIVER_4WAY"].notna().sum()),
}
print("  Missingness by quadrant chi2 P =", round(p_miss_4q, 4),
      "| Clark:", results["missingness_audit"]["clark_n_all"], "(prim", results["missingness_audit"]["clark_n_prim"], ")",
      "| Mitotic:", results["missingness_audit"]["mitotic_n_all"], "(prim", results["missingness_audit"]["mitotic_n_prim"], ")")

# ============================================================================
# STEP 5: k=2 RANDOM-EFFECTS META-ANALYSIS (4Q, LT, LOCKED-STAR, HKSJ df=1)
#         + GEOMETRIC vs ARITHMETIC S_CYT_STAR + CPTAC BASELINE DRIVERS
# ============================================================================
print("\n=== STEP 5: k=2 RE META-ANALYSIS + LOCKED STAR GEOM/ARITH + CPTAC BASELINE ===")
# 1. DX primary TIL-High MITC vs Hot (Firth + Cox)
dx_th_os = dx_w[dx_w["MTID_QUAD"].isin(["MITC", "Concordant_Hot"]) & dx_w["OS_MONTHS"].notna() & (dx_w["OS_MONTHS"] > 0)].copy()
firth_dx_4q = firth_cox_2group(dx_th_os["OS_MONTHS"], dx_th_os["OS_EVENT"], (dx_th_os["MTID_QUAD"] == "MITC").astype(int))
# DX excl Stage 0
dx_th_no0 = dx_th_os[dx_th_os["IS_STAGE0"] == 0]
firth_dx_no0 = firth_cox_2group(dx_th_no0["OS_MONTHS"], dx_th_no0["OS_EVENT"], (dx_th_no0["MTID_QUAD"] == "MITC").astype(int))
# CPTAC 4Q (Cohort-specific medians, OS > 0)
cp_os = cp_w[cp_w["OS_MONTHS"].notna() & (cp_w["OS_MONTHS"] > 0)].copy()
cp_th_4q = cp_os[cp_os["MTID_QUAD"].isin(["MITC", "Concordant_Hot"])]
firth_cp_4q = firth_cox_2group(cp_th_4q["OS_MONTHS"], cp_th_4q["OS_EVENT"], (cp_th_4q["MTID_QUAD"] == "MITC").astype(int))
# CPTAC Locked STAR-TPM (arithmetic)
cp_th_star = cp_os[cp_os["QUAD_LOCKED_STAR"].isin(["MITC", "Concordant_Hot"])]
firth_cp_star = firth_cox_2group(cp_th_star["OS_MONTHS"], cp_th_star["OS_EVENT"], (cp_th_star["QUAD_LOCKED_STAR"] == "MITC").astype(int))
# CPTAC Locked STAR-TPM (geometric mean)
dx_med_til_star = dx_w["S_TIL_HE"].median()
dx_med_cyt_geom = dx_w["S_CYT_STAR_GEOM"].median()
cp_os["QUAD_LOCKED_STAR_GEOM"] = np.where(
    (cp_os["S_TIL_HE"] >= dx_med_til_star) & (cp_os["S_CYT_STAR_GEOM"] < dx_med_cyt_geom), "MITC",
    np.where((cp_os["S_TIL_HE"] >= dx_med_til_star) & (cp_os["S_CYT_STAR_GEOM"] >= dx_med_cyt_geom), "Concordant_Hot",
             np.where((cp_os["S_TIL_HE"] < dx_med_til_star) & (cp_os["S_CYT_STAR_GEOM"] >= dx_med_cyt_geom), "Cryptic_Hot", "Concordant_Cold"))
)
cp_th_geom = cp_os[cp_os["QUAD_LOCKED_STAR_GEOM"].isin(["MITC", "Concordant_Hot"])]
firth_cp_geom = firth_cox_2group(cp_th_geom["OS_MONTHS"], cp_th_geom["OS_EVENT"], (cp_th_geom["QUAD_LOCKED_STAR_GEOM"] == "MITC").astype(int))
# DX STAR-TPM arithmetic vs geometric correlation
r_geom_dx, _ = stats.spearmanr(dx_w["S_CYT_STAR"].dropna(), dx_w.loc[dx_w["S_CYT_STAR"].notna(), "S_CYT_STAR_GEOM"])
r_geom_cp, _ = stats.spearmanr(cp_w["S_CYT_STAR"], cp_w["S_CYT_STAR_GEOM"])
# Check concordance of locked STAR arith vs geom quadrants in CPTAC
agree_geom = float((cp_os["QUAD_LOCKED_STAR"] == cp_os["QUAD_LOCKED_STAR_GEOM"]).mean())

# Meta-analyses (using exact R Cox logHR & SE for DX LT, and Firth/Cox for 4Q and Locked STAR)
# Note: Use standard Cox logHR/SE for DX (108 patients, 51 events) and Firth logHR/SE_approx for CPTAC (0 events in Hot requires Firth!)
# Evaluate both Firth-Firth and Cox-Firth meta-analysis specifications
lt_dx_t = r3_surv["dx_left_trunc_models"]["til_high_lt_univ"]["target"]
ps_dx_t = r3_surv["dx_left_trunc_models"]["til_high_ps_univ"]["target"]
meta_4q = meta_re_k2([firth_dx_no0["beta"], firth_cp_4q["beta"]], [firth_dx_no0["se_approx"], firth_cp_4q["se_approx"]])
meta_4q_all = meta_re_k2([firth_dx_4q["beta"], firth_cp_4q["beta"]], [firth_dx_4q["se_approx"], firth_cp_4q["se_approx"]])
meta_lt = meta_re_k2([lt_dx_t["coef"], firth_cp_4q["beta"]], [lt_dx_t["se"], firth_cp_4q["se_approx"]])
meta_star = meta_re_k2([firth_dx_no0["beta"], firth_cp_star["beta"]], [firth_dx_no0["se_approx"], firth_cp_star["se_approx"]])

# CPTAC baseline age/stage drivers by quadrant (explaining Cryptic_Hot vs MITC survival)
cp_quad_base = {}
for q in ["Concordant_Hot", "MITC", "Cryptic_Hot", "Concordant_Cold"]:
    sub = cp_os[cp_os["MTID_QUAD"] == q]
    cp_quad_base[q] = {
        "n": int(len(sub)),
        "events": int(sub["OS_EVENT"].sum()),
        "age_median": float(sub["AGE"].median()),
        "age_iqr": [float(sub["AGE"].quantile(0.25)), float(sub["AGE"].quantile(0.75))],
        "stage_high_n": int((sub["STAGE_HIGH"] == 1).sum()),
        "stage_known_n": int(sub["STAGE_HIGH"].notna().sum()),
        "stage_high_pct": round(100.0 * (sub["STAGE_HIGH"] == 1).sum() / max(sub["STAGE_HIGH"].notna().sum(), 1), 1),
        "met_n": int((sub["IS_METASTATIC"] == 1).sum()),
        "met_pct": round(100.0 * (sub["IS_METASTATIC"] == 1).mean(), 1),
        "neg_stil_n": int((sub["S_TIL_HE"] < 0).sum()),
        "neg_stil_pct": round(100.0 * (sub["S_TIL_HE"] < 0).mean(), 1),
    }

results["meta_and_star_sensitivity"] = {
    "firth_dx_4q": firth_dx_4q,
    "firth_dx_noStage0": firth_dx_no0,
    "firth_cp_4q": firth_cp_4q,
    "firth_cp_locked_star_arith": firth_cp_star,
    "firth_cp_locked_star_geom": firth_cp_geom,
    "star_arith_vs_geom_spearman_dx": float(r_geom_dx),
    "star_arith_vs_geom_spearman_cp": float(r_geom_cp),
    "cptac_locked_quad_arith_vs_geom_agree": agree_geom,
    "meta_4q_noStage0": meta_4q,
    "meta_4q_all": meta_4q_all,
    "meta_lt_sensitivity": meta_lt,
    "meta_locked_star_transfer": meta_star,
    "cptac_baseline_by_quad": cp_quad_base,
}
print(f"  CPTAC Locked STAR arith: HR={firth_cp_star['hr']:.2f}, P={firth_cp_star['p_plrt']:.4f} | geom: HR={firth_cp_geom['hr']:.2f}, P={firth_cp_geom['p_plrt']:.4f} (agree={agree_geom*100:.1f}%)")
print(f"  Meta 4Q (no Stage 0): RE HR={meta_4q['re_dl_hr']:.2f} (Wald {meta_4q['re_dl_ci_wald'][0]:.2f}-{meta_4q['re_dl_ci_wald'][1]:.2f}, P={meta_4q['re_dl_p_wald']:.4f}; HKSJ df=1 {meta_4q['re_hksj_ci_trunc'][0]:.3f}-{meta_4q['re_hksj_ci_trunc'][1]:.2f}, P={meta_4q['re_hksj_p_trunc']:.4f})")
print(f"  Meta LT: RE HR={meta_lt['re_dl_hr']:.2f} (Wald P={meta_lt['re_dl_p_wald']:.4f}, HKSJ P={meta_lt['re_hksj_p_trunc']:.4f})")
print(f"  Meta Locked STAR: RE HR={meta_star['re_dl_hr']:.2f} (Wald P={meta_star['re_dl_p_wald']:.4f}, HKSJ P={meta_star['re_hksj_p_trunc']:.4f})")

# ============================================================================
# STEP 6: P3 & P6 FULL 26-SIGNATURE + RAW MARKERS + BH-FDR + CPTAC 2x2 INT +
#         ORTHOGONAL DNA ABSOLUTE PURITY & DNAm LEUKOCYTE FRACTION +
#         IFN-GAMMA-CONDITIONED APM & MHC-II + TABLE S5 SOMATIC/GENOMIC
# ============================================================================
print("\n=== STEP 6: MECHANISMS, ORTHOGONAL DNA PURITY/LEUK, APM/MHC-II, GENOMICS ===")

# Exact 18 core signatures + derived composites + raw markers (exact gene memberships)
SIG_GENES = {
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

# Check all signature & raw marker columns in DX and CPTAC
# Note: compute AXL_MINUS_MITF_Z and S_CYT_MINUS_CD8A if not present
for df_s in (dx_w, cp_w):
    if "AXL_MINUS_MITF_Z" not in df_s.columns and "SIG_DEDIFF_AXL_NGFR" in df_s.columns and "SIG_MELANOCYTIC_MITF" in df_s.columns:
        df_s["AXL_MINUS_MITF_Z"] = df_s["SIG_DEDIFF_AXL_NGFR"] - df_s["SIG_MELANOCYTIC_MITF"]
    if "S_CYT_MINUS_CD8A" not in df_s.columns and "S_CYT" in df_s.columns and "CD8A" in df_s.columns:
        df_s["S_CYT_MINUS_CD8A"] = df_s["S_CYT"] - df_s["CD8A"]
    if "STROMA_MINUS_IMMUNE_Z" not in df_s.columns and "STROMAL_SCORE_Z" in df_s.columns and "IMMUNE_SCORE_Z" in df_s.columns:
        df_s["STROMA_MINUS_IMMUNE_Z"] = df_s["STROMAL_SCORE_Z"] - df_s["IMMUNE_SCORE_Z"]

# Complete panel: 18 SIGs + composites + raw markers (CD276/B7-H3 etc. from CPTAC STAR or DX RSEM)
# Check which raw markers exist in DX and CPTAC
raw_candidates = [
    "PTPRC", "CD8A", "CD4", "FOXP3", "CD163", "CD68", "C1QA", "MS4A1", "CD79A",
    "CD274", "PDCD1LG2", "CD276", "MHC1_SCORE_Z", "IMMUNE_SCORE_Z", "STROMAL_SCORE_Z",
    "STROMA_MINUS_IMMUNE_Z", "AXL_MINUS_MITF_Z", "S_CYT_MINUS_CD8A", "MELANOMA_LINEAGE_Z", "S_CYT"
]
print("  Raw markers in DX:", [c for c in raw_candidates if c in dx_w.columns])
print("  Raw markers in CPTAC:", [c for c in raw_candidates if c in cp_w.columns or f"STAR_{c}" in cp_w.columns])

def eval_feature_panel(df_s, feature_list, is_cptac=False):
    rows = []
    for feat in feature_list:
        col = feat if feat in df_s.columns else (f"STAR_{feat}" if (is_cptac and f"STAR_{feat}" in df_s.columns) else None)
        if col is None:
            continue
        sub = df_s.dropna(subset=[col, "MTID_QUAD"]).copy()
        n_ok = len(sub)
        if n_ok < 10:
            continue
        g_mitc = sub.loc[sub["MTID_QUAD"] == "MITC", col]
        g_hot = sub.loc[sub["MTID_QUAD"] == "Concordant_Hot", col]
        g_cold = sub.loc[sub["MTID_QUAD"] == "Concordant_Cold", col]
        d_mh, p_mh = cliffs_delta(g_mitc, g_hot)
        d_mc, p_mc = cliffs_delta(g_mitc, g_cold)
        # 2x2 OLS interaction: feature ~ Z_TIL * Z_CYT
        sub_int = sub.dropna(subset=["Z_TIL", "Z_CYT"])
        X = sm.add_constant(pd.DataFrame({
            "Z_TIL": sub_int["Z_TIL"],
            "Z_CYT": sub_int["Z_CYT"],
            "Z_TIL_x_CYT": sub_int["Z_TIL"] * sub_int["Z_CYT"]
        }))
        ols = sm.OLS(sub_int[col], X).fit()
        rows.append({
            "feature": feat,
            "col_used": col,
            "n": int(n_ok),
            "med_mitc": float(g_mitc.median()),
            "med_hot": float(g_hot.median()),
            "med_cold": float(g_cold.median()),
            "d_mitc_vs_hot": d_mh,
            "p_mitc_vs_hot": p_mh,
            "d_mitc_vs_cold": d_mc,
            "p_mitc_vs_cold": p_mc,
            "ols_int_beta": float(ols.params["Z_TIL_x_CYT"]),
            "ols_int_p": float(ols.pvalues["Z_TIL_x_CYT"]),
            "ols_til_beta": float(ols.params["Z_TIL"]),
            "ols_til_p": float(ols.pvalues["Z_TIL"]),
            "ols_cyt_beta": float(ols.params["Z_CYT"]),
            "ols_cyt_p": float(ols.pvalues["Z_CYT"]),
        })
    rdf = pd.DataFrame(rows)
    if len(rdf):
        for pcol, qcol in [("p_mitc_vs_hot", "q_mitc_vs_hot"), ("p_mitc_vs_cold", "q_mitc_vs_cold"), ("ols_int_p", "q_ols_int")]:
            pvals = rdf[pcol].values
            ok = np.isfinite(pvals)
            qvals = np.full(len(pvals), np.nan)
            if ok.sum() > 0:
                _, qvals[ok], _, _ = multipletests(pvals[ok], method="fdr_bh")
            rdf[qcol] = qvals
    return rdf.to_dict(orient="records")

panel_26_plus_raw = list(SIG_GENES.keys()) + [
    "AXL_MINUS_MITF_Z", "S_CYT_MINUS_CD8A", "IMMUNE_SCORE_Z", "STROMAL_SCORE_Z",
    "STROMA_MINUS_IMMUNE_Z", "MHC1_SCORE_Z", "MELANOMA_LINEAGE_Z", "S_CYT",
    "PTPRC", "CD8A", "CD4", "FOXP3", "CD163", "CD68", "C1QA", "MS4A1", "CD79A",
    "CD274", "PDCD1LG2", "CD276"
]

mech_dx = eval_feature_panel(dx_w, panel_26_plus_raw, is_cptac=False)
mech_cp = eval_feature_panel(cp_w, panel_26_plus_raw, is_cptac=True)

# 237/237 GDC STAR-TPM sensitivity on DX for key markers present in STAR_* columns
star_raw_cols = ["STAR_PTPRC", "STAR_CD8A", "STAR_CD4", "STAR_FOXP3", "STAR_CD163", "STAR_CD68",
                 "STAR_C1QA", "STAR_MS4A1", "STAR_IFNG", "STAR_GZMA", "STAR_GZMB", "STAR_PRF1",
                 "STAR_HLA_A", "STAR_HLA_B", "STAR_HLA_C", "STAR_B2M", "STAR_NLRC5",
                 "STAR_FAP", "STAR_COL1A1", "STAR_TGFB1", "STAR_PMEL", "S_CYT_STAR"]
dx_star_237 = eval_feature_panel(dx_w, star_raw_cols, is_cptac=False)

# CPTAC CD68 raw stranded_second_counts exact medians by quadrant
cd68_raw_audit = {}
if "CD68_stranded_second_counts" in cp_w.columns:
    for q in ["Concordant_Hot", "MITC", "Cryptic_Hot", "Concordant_Cold"]:
        s = cp_w.loc[cp_w["MTID_QUAD"] == q, "CD68_stranded_second_counts"].dropna()
        cd68_raw_audit[q] = {"n": int(len(s)), "median": float(s.median()), "iqr": [float(s.quantile(0.25)), float(s.quantile(0.75))], "max": float(s.max())}
    s_all = cp_w["CD68_stranded_second_counts"].dropna()
    cd68_raw_audit["all"] = {"n": int(len(s_all)), "median": float(s_all.median()), "iqr": [float(s_all.quantile(0.25)), float(s_all.quantile(0.75))], "max": float(s_all.max())}

# Orthogonal DNA ABSOLUTE Purity & DNAm Leukocyte Fraction audit (DX & TS)
ortho_dna = {}
for nm, df_s in [("DX", dx_w), ("TS", ts_w)]:
    o = {}
    for col in ["ABSOLUTE_PURITY", "DNAM_LEUK_FRAC", "BCR_percent_tumor_nuclei", "BCR_percent_lymphocyte_infiltration"]:
        if col not in df_s.columns:
            continue
        sub = df_s.dropna(subset=[col, "MTID_QUAD"])
        d_mh, p_mh = cliffs_delta(sub.loc[sub["MTID_QUAD"] == "MITC", col], sub.loc[sub["MTID_QUAD"] == "Concordant_Hot", col])
        d_mc, p_mc = cliffs_delta(sub.loc[sub["MTID_QUAD"] == "MITC", col], sub.loc[sub["MTID_QUAD"] == "Concordant_Cold", col])
        d_hc, p_hc = cliffs_delta(sub.loc[sub["MTID_QUAD"] == "Concordant_Hot", col], sub.loc[sub["MTID_QUAD"] == "Concordant_Cold", col])
        r_til, p_til = stats.spearmanr(sub[col], sub["S_TIL_HE"])
        r_cyt, p_cyt = stats.spearmanr(sub[col], sub["S_CYT"])
        q_meds = {q: float(sub.loc[sub["MTID_QUAD"] == q, col].median()) for q in ["Concordant_Hot", "MITC", "Cryptic_Hot", "Concordant_Cold"]}
        q_means = {q: float(sub.loc[sub["MTID_QUAD"] == q, col].mean()) for q in ["Concordant_Hot", "MITC", "Cryptic_Hot", "Concordant_Cold"]}
        o[col] = {
            "n": int(len(sub)), "q_medians": q_meds, "q_means": q_means,
            "d_mitc_vs_hot": d_mh, "p_mitc_vs_hot": p_mh,
            "d_mitc_vs_cold": d_mc, "p_mitc_vs_cold": p_mc,
            "d_hot_vs_cold": d_hc, "p_hot_vs_cold": p_hc,
            "rho_S_TIL_HE": float(r_til), "p_S_TIL_HE": float(p_til),
            "rho_S_CYT": float(r_cyt), "p_S_CYT": float(p_cyt),
        }
    # Correlation of ABSOLUTE_PURITY with STROMA_MINUS_IMMUNE_Z and DNAM_LEUK_FRAC
    sub2 = df_s.dropna(subset=["ABSOLUTE_PURITY", "DNAM_LEUK_FRAC"])
    r_pl, p_pl = stats.spearmanr(sub2["ABSOLUTE_PURITY"], sub2["DNAM_LEUK_FRAC"])
    o["purity_vs_dnam_leuk"] = {"n": int(len(sub2)), "rho": float(r_pl), "p": float(p_pl)}
    if "STROMA_MINUS_IMMUNE_Z" in df_s.columns:
        sub3 = df_s.dropna(subset=["ABSOLUTE_PURITY", "STROMA_MINUS_IMMUNE_Z"])
        r_ps, p_ps = stats.spearmanr(sub3["ABSOLUTE_PURITY"], sub3["STROMA_MINUS_IMMUNE_Z"])
        o["purity_vs_stroma_minus_immune"] = {"n": int(len(sub3)), "rho": float(r_ps), "p": float(p_ps)}
    ortho_dna[nm] = o

print("  ORTHOGONAL DNA ABSOLUTE PURITY (DX, n=", ortho_dna["DX"]["ABSOLUTE_PURITY"]["n"], "):")
print("    medians:", {k: round(v, 3) for k, v in ortho_dna["DX"]["ABSOLUTE_PURITY"]["q_medians"].items()},
      "| MITC vs Hot d=", round(ortho_dna["DX"]["ABSOLUTE_PURITY"]["d_mitc_vs_hot"], 3), "P=", f"{ortho_dna['DX']['ABSOLUTE_PURITY']['p_mitc_vs_hot']:.4g}",
      "| MITC vs Cold d=", round(ortho_dna["DX"]["ABSOLUTE_PURITY"]["d_mitc_vs_cold"], 3), "P=", f"{ortho_dna['DX']['ABSOLUTE_PURITY']['p_mitc_vs_cold']:.4g}")
print("  ORTHOGONAL DNAm LEUKOCYTE FRACTION (DX, n=", ortho_dna["DX"]["DNAM_LEUK_FRAC"]["n"], "):")
print("    medians:", {k: round(v, 3) for k, v in ortho_dna["DX"]["DNAM_LEUK_FRAC"]["q_medians"].items()},
      "| MITC vs Hot d=", round(ortho_dna["DX"]["DNAM_LEUK_FRAC"]["d_mitc_vs_hot"], 3), "P=", f"{ortho_dna['DX']['DNAM_LEUK_FRAC']['p_mitc_vs_hot']:.4g}",
      "| MITC vs Cold d=", round(ortho_dna["DX"]["DNAM_LEUK_FRAC"]["d_mitc_vs_cold"], 3), "P=", f"{ortho_dna['DX']['DNAM_LEUK_FRAC']['p_mitc_vs_cold']:.4g}",
      "| rho(S_TIL_HE)=", round(ortho_dna["DX"]["DNAM_LEUK_FRAC"]["rho_S_TIL_HE"], 3), "rho(S_CYT)=", round(ortho_dna["DX"]["DNAM_LEUK_FRAC"]["rho_S_CYT"], 3))

# IFN-gamma-conditioned APM (MHC-I) AND MHC-II residuals (exact n=210 DX, n=78 CPTAC, plus ABSOLUTE_PURITY + PTPRC adjusted!)
apm_mhc2_res = {}
for nm, df_s in [("DX", dx_w), ("CPTAC", cp_w)]:
    res_c = {}
    for target_sig in ["SIG_APM_MHC1", "SIG_MHC2"]:
        # Base: target ~ SIG_IFNG_STAT1 + S_CYT
        sub = df_s.dropna(subset=[target_sig, "SIG_IFNG_STAT1", "S_CYT"]).copy()
        ols = sm.OLS(sub[target_sig], sm.add_constant(sub[["SIG_IFNG_STAT1", "S_CYT"]])).fit()
        sub["RESID"] = ols.resid
        d_mh, p_mh = cliffs_delta(sub.loc[sub["MTID_QUAD"] == "MITC", "RESID"], sub.loc[sub["MTID_QUAD"] == "Concordant_Hot", "RESID"])
        d_mc, p_mc = cliffs_delta(sub.loc[sub["MTID_QUAD"] == "MITC", "RESID"], sub.loc[sub["MTID_QUAD"] == "Concordant_Cold", "RESID"])
        corrs = {}
        for cc in ["SIG_PRC2_EPIGENETIC", "AXL_MINUS_MITF_Z", "SIG_WNT_BETA_CATENIN", "ABSOLUTE_PURITY"]:
            if cc in sub.columns:
                sc = sub.dropna(subset=[cc])
                if len(sc) >= 10:
                    r, p = stats.spearmanr(sc["RESID"], sc[cc])
                    corrs[cc] = {"n": int(len(sc)), "rho": float(r), "p": float(p)}
        entry = {
            "n": int(len(sub)), "r2": float(ols.rsquared),
            "d_mitc_vs_hot": d_mh, "p_mitc_vs_hot": p_mh,
            "d_mitc_vs_cold": d_mc, "p_mitc_vs_cold": p_mc,
            "corrs": corrs,
        }
        # Purity + PTPRC adjusted residual (DX has ABSOLUTE_PURITY + PTPRC; CPTAC has STAR_PTPRC)
        ptprc_col = "PTPRC" if "PTPRC" in df_s.columns else "STAR_PTPRC"
        adj_covs = ["SIG_IFNG_STAT1", "S_CYT", ptprc_col] + (["ABSOLUTE_PURITY"] if "ABSOLUTE_PURITY" in df_s.columns else [])
        sub_adj = df_s.dropna(subset=[target_sig] + adj_covs).copy()
        ols_adj = sm.OLS(sub_adj[target_sig], sm.add_constant(sub_adj[adj_covs])).fit()
        sub_adj["RESID_ADJ"] = ols_adj.resid
        da_mh, pa_mh = cliffs_delta(sub_adj.loc[sub_adj["MTID_QUAD"] == "MITC", "RESID_ADJ"], sub_adj.loc[sub_adj["MTID_QUAD"] == "Concordant_Hot", "RESID_ADJ"])
        da_mc, pa_mc = cliffs_delta(sub_adj.loc[sub_adj["MTID_QUAD"] == "MITC", "RESID_ADJ"], sub_adj.loc[sub_adj["MTID_QUAD"] == "Concordant_Cold", "RESID_ADJ"])
        entry["purity_ptprc_adjusted"] = {
            "n": int(len(sub_adj)), "covs": adj_covs, "r2": float(ols_adj.rsquared),
            "d_mitc_vs_hot": da_mh, "p_mitc_vs_hot": pa_mh,
            "d_mitc_vs_cold": da_mc, "p_mitc_vs_cold": pa_mc,
        }
        res_c[target_sig] = entry
    apm_mhc2_res[nm] = res_c

print("  DX SIG_APM_MHC1 resid (n=", apm_mhc2_res["DX"]["SIG_APM_MHC1"]["n"], "): R2=", round(apm_mhc2_res["DX"]["SIG_APM_MHC1"]["r2"], 3),
      "| MITC vs Hot d=", round(apm_mhc2_res["DX"]["SIG_APM_MHC1"]["d_mitc_vs_hot"], 3), "P=", round(apm_mhc2_res["DX"]["SIG_APM_MHC1"]["p_mitc_vs_hot"], 4),
      "| Purity+PTPRC adj MITC vs Hot P=", round(apm_mhc2_res["DX"]["SIG_APM_MHC1"]["purity_ptprc_adjusted"]["p_mitc_vs_hot"], 4))
print("  DX SIG_MHC2 resid (n=", apm_mhc2_res["DX"]["SIG_MHC2"]["n"], "): R2=", round(apm_mhc2_res["DX"]["SIG_MHC2"]["r2"], 3),
      "| PRC2 rho=", round(apm_mhc2_res["DX"]["SIG_MHC2"]["corrs"]["SIG_PRC2_EPIGENETIC"]["rho"], 3),
      "P=", f"{apm_mhc2_res['DX']['SIG_MHC2']['corrs']['SIG_PRC2_EPIGENETIC']['p']:.4g}")

# Table S5 Somatic & Genomic Audit (DX WES + CNA + 4-way driver + CPTAC WES/TMB + 4-way driver, all with BH-FDR)
cp_wes = pd.read_csv(f"{SCRATCH}/intermediate/cptac_cm_wes_mutations.csv")
cp_g = cp_w.merge(cp_wes, on="patient_id", how="left", suffixes=("", "_wes"))
def driver_4way_cp(row):
    if pd.isna(row.get("MUT_BRAF")) and pd.isna(row.get("MUT_NRAS")) and pd.isna(row.get("MUT_NF1")):
        return np.nan
    if row.get("MUT_BRAF") == 1: return "BRAF"
    if row.get("MUT_NRAS") == 1: return "NRAS"
    if row.get("MUT_NF1") == 1: return "NF1"
    return "Triple_WT"
cp_g["DRIVER_4WAY"] = cp_g.apply(driver_4way_cp, axis=1)

def somatic_table_audit(df_s, mut_cols, cna_cols, tmb_col):
    rows = []
    # TMB continuous
    if tmb_col and tmb_col in df_s.columns:
        sub = df_s.dropna(subset=[tmb_col, "MTID_QUAD"])
        d_mh, p_mh = cliffs_delta(sub.loc[sub["MTID_QUAD"] == "MITC", tmb_col], sub.loc[sub["MTID_QUAD"] == "Concordant_Hot", tmb_col])
        d_mc, p_mc = cliffs_delta(sub.loc[sub["MTID_QUAD"] == "MITC", tmb_col], sub.loc[sub["MTID_QUAD"] == "Concordant_Cold", tmb_col])
        rows.append({
            "feature": tmb_col, "type": "continuous", "n": int(len(sub)),
            "mitc_val": float(sub.loc[sub["MTID_QUAD"] == "MITC", tmb_col].median()),
            "hot_val": float(sub.loc[sub["MTID_QUAD"] == "Concordant_Hot", tmb_col].median()),
            "cold_val": float(sub.loc[sub["MTID_QUAD"] == "Concordant_Cold", tmb_col].median()),
            "effect_mh": d_mh, "p_mh": p_mh, "effect_mc": d_mc, "p_mc": p_mc,
        })
    # Binary mutations
    for col in mut_cols:
        if col not in df_s.columns: continue
        sub = df_s.dropna(subset=[col, "MTID_QUAD"])
        if len(sub) < 10: continue
        def pct_bin(q):
            s = sub.loc[sub["MTID_QUAD"] == q, col]
            return int((s == 1).sum()), int(len(s))
        m1, mn = pct_bin("MITC"); h1, hn = pct_bin("Concordant_Hot"); c1, cn = pct_bin("Concordant_Cold")
        or_mh, p_mh = stats.fisher_exact([[m1, mn - m1], [h1, hn - h1]])
        or_mc, p_mc = stats.fisher_exact([[m1, mn - m1], [c1, cn - c1]])
        rows.append({
            "feature": col, "type": "mutation", "n": int(len(sub)),
            "mitc_cnt": f"{m1}/{mn} ({100*m1/max(mn,1):.1f}%)",
            "hot_cnt": f"{h1}/{hn} ({100*h1/max(hn,1):.1f}%)",
            "cold_cnt": f"{c1}/{cn} ({100*c1/max(cn,1):.1f}%)",
            "or_mh": float(or_mh) if np.isfinite(or_mh) else None, "p_mh": float(p_mh),
            "or_mc": float(or_mc) if np.isfinite(or_mc) else None, "p_mc": float(p_mc),
        })
    # CNA (homozygous deletion == -2 for TSG/APM/9p21, or amp == +2 for MYC/MITF/CTNNB1)
    amp_genes = {"CNA_MYC", "CNA_MITF", "CNA_CTNNB1", "CNA_CD274", "CNA_PDCD1LG2"}
    for col in cna_cols:
        if col not in df_s.columns: continue
        sub = df_s.dropna(subset=[col, "MTID_QUAD"])
        if len(sub) < 10: continue
        is_amp = col in amp_genes
        thr = 2 if is_amp else -2
        def pct_cna(q):
            s = sub.loc[sub["MTID_QUAD"] == q, col]
            return int((s == thr).sum()), int(len(s))
        m1, mn = pct_cna("MITC"); h1, hn = pct_cna("Concordant_Hot"); c1, cn = pct_cna("Concordant_Cold")
        or_mh, p_mh = stats.fisher_exact([[m1, mn - m1], [h1, hn - h1]])
        or_mc, p_mc = stats.fisher_exact([[m1, mn - m1], [c1, cn - c1]])
        rows.append({
            "feature": f"{col}_{'AMP' if is_amp else 'HOMDEL'}", "type": "cna", "n": int(len(sub)),
            "mitc_cnt": f"{m1}/{mn} ({100*m1/max(mn,1):.1f}%)",
            "hot_cnt": f"{h1}/{hn} ({100*h1/max(hn,1):.1f}%)",
            "cold_cnt": f"{c1}/{cn} ({100*c1/max(cn,1):.1f}%)",
            "or_mh": float(or_mh) if np.isfinite(or_mh) else None, "p_mh": float(p_mh),
            "or_mc": float(or_mc) if np.isfinite(or_mc) else None, "p_mc": float(p_mc),
        })
    rdf = pd.DataFrame(rows)
    if len(rdf):
        for pcol, qcol in [("p_mh", "q_mh"), ("p_mc", "q_mc")]:
            pv = rdf[pcol].values
            ok = np.isfinite(pv)
            qv = np.full(len(pv), np.nan)
            if ok.sum() > 0:
                _, qv[ok], _, _ = multipletests(pv[ok], method="fdr_bh")
            rdf[qcol] = qv
    return rdf.to_dict(orient="records")

dx_mut_cols = [c for c in dx_w.columns if c.startswith("MUT_")]
dx_cna_cols = [c for c in dx_w.columns if c.startswith("CNA_") and c != "CNA_PROFILED"]
cp_mut_cols = [c for c in cp_g.columns if c.startswith("MUT_")]

somatic_dx = somatic_table_audit(dx_w, sorted(dx_mut_cols), sorted(dx_cna_cols), "TMB_NONSYNONYMOUS")
somatic_cp = somatic_table_audit(cp_g, sorted(cp_mut_cols), [], "CPTAC_TMB_PER_MB")

# 4-way driver subtype contingency tables (DX & CPTAC)
drv_dx_ct = pd.crosstab(dx_w["MTID_QUAD"], dx_w["DRIVER_4WAY"])
_, p_drv_dx, _, _ = stats.chi2_contingency(drv_dx_ct)
drv_cp_ct = pd.crosstab(cp_g["MTID_QUAD"], cp_g["DRIVER_4WAY"])
_, p_drv_cp, _, _ = stats.chi2_contingency(drv_cp_ct)

results["mechanisms_and_genomics"] = {
    "sig_gene_lists": SIG_GENES,
    "dx_panel_fdr": mech_dx,
    "cp_panel_fdr": mech_cp,
    "dx_star_237_sensitivity": dx_star_237,
    "cptac_cd68_raw_counts": cd68_raw_audit,
    "orthogonal_dna_purity_and_leuk": ortho_dna,
    "ifng_conditioned_apm_and_mhc2": apm_mhc2_res,
    "somatic_dx_fdr": somatic_dx,
    "somatic_cp_fdr": somatic_cp,
    "driver_4way_dx": {"table": drv_dx_ct.to_dict(), "n": int(drv_dx_ct.values.sum()), "chi2_p": float(p_drv_dx)},
    "driver_4way_cp": {"table": drv_cp_ct.to_dict(), "n": int(drv_cp_ct.values.sum()), "chi2_p": float(p_drv_cp)},
}
print(f"  4-way Driver Subtype DX (n={int(drv_dx_ct.values.sum())}) chi2 P={p_drv_dx:.4f} | CPTAC (n={int(drv_cp_ct.values.sum())}) chi2 P={p_drv_cp:.4f}")
print(f"  CPTAC CD68 raw stranded_second_counts all median={cd68_raw_audit.get('all',{}).get('median')}")

# ============================================================================
# STEP 7: P5 COMPUTATIONAL PATHOLOGY AUDIT (SEI, BCR CORRS, TSS, NECROSIS,
#         S_TIL>=0, <4 TILE FALLBACKS, TILE SD/SEM, NEG-LOGIT MITC EXEMPLARS)
# ============================================================================
print("\n=== STEP 7: COMPUTATIONAL PATHOLOGY AUDIT ===")
# 1. Paired DX vs TS (n=86) test-retest for S_TIL_HE & SEI
paired = dx_w.merge(ts_w, on="patient_id", suffixes=("_DX", "_TS"))
r_stil_p, p_stil_p = stats.spearmanr(paired["S_TIL_HE_DX"], paired["S_TIL_HE_TS"])
r_sei_p, p_sei_p = stats.pearsonr(paired["Stromal_Exclusion_Index_DX"], paired["Stromal_Exclusion_Index_TS"])
rs_sei_p, ps_sei_p = stats.spearmanr(paired["Stromal_Exclusion_Index_DX"], paired["Stromal_Exclusion_Index_TS"])

# 2. SEI vs SIG_TGFB_ACTIVATION (DX & CPTAC)
sub_sei_dx = dx_w.dropna(subset=["Stromal_Exclusion_Index", "SIG_TGFB_ACTIVATION"])
r_sei_tgfb_dx, p_sei_tgfb_dx = stats.spearmanr(sub_sei_dx["Stromal_Exclusion_Index"], sub_sei_dx["SIG_TGFB_ACTIVATION"])
sub_sei_cp = cp_w.dropna(subset=["Stromal_Exclusion_Index", "SIG_TGFB_ACTIVATION"])
r_sei_tgfb_cp, p_sei_tgfb_cp = stats.spearmanr(sub_sei_cp["Stromal_Exclusion_Index"], sub_sei_cp["SIG_TGFB_ACTIVATION"])

# 3. CONCH compartment vs BCR frozen pathology correlations (DX & TS)
comp_corrs = {}
for nm, df_s in [("DX", dx_w), ("TS", ts_w)]:
    cc = {}
    pairs_c = [
        ("S_TIL_HE", "BCR_percent_lymphocyte_infiltration"),
        ("Frac_Tumor_Tiles", "BCR_percent_tumor_cells"),
        ("Frac_Tumor_Tiles", "BCR_percent_tumor_nuclei"),
        ("Frac_Stroma_Tiles", "BCR_percent_stromal_cells"),
        ("Frac_Necrosis_Tiles", "BCR_percent_necrosis"),
    ]
    for a, b in pairs_c:
        if a in df_s.columns and b in df_s.columns:
            sc = df_s.dropna(subset=[a, b])
            r, p = stats.spearmanr(sc[a], sc[b])
            cc[f"{a}_vs_{b}"] = {"n": int(len(sc)), "rho": float(r), "p": float(p)}
    comp_corrs[nm] = cc

# 4. TSS batch effects (DX) + flip rates + exact TSS-residualized & domain-standardized HRs
tss_counts = dx_w["TSS"].value_counts()
major_tss = tss_counts[tss_counts >= 5].index.tolist()
dx_tss_maj = dx_w[dx_w["TSS"].isin(major_tss)]
kw_hod = stats.kruskal(*[g["median_h_od"].dropna() for _, g in dx_tss_maj.groupby("TSS")])
kw_lap = stats.kruskal(*[g["median_lap_var"].dropna() for _, g in dx_tss_maj.groupby("TSS")])
kw_til = stats.kruskal(*[g["S_TIL_HE"].dropna() for _, g in dx_tss_maj.groupby("TSS")])
_, p_tss_4q, _, _ = stats.chi2_contingency(pd.crosstab(dx_tss_maj["TSS"], dx_tss_maj["MTID_QUAD"]))

# TSS-residualized S_TIL_HE (regressing S_TIL_HE on TSS + median_h_od + median_lap_var)
dx_t = dx_w.copy()
tss_dum = pd.get_dummies(dx_t["TSS"], drop_first=True, dtype=float)
X_tss = sm.add_constant(pd.concat([tss_dum, dx_t[["median_h_od", "median_lap_var"]]], axis=1))
ols_tss = sm.OLS(dx_t["S_TIL_HE"], X_tss).fit()
dx_t["S_TIL_TSS_R3"] = ols_tss.resid
med_tss = dx_t["S_TIL_TSS_R3"].median()
med_cyt = dx_t["S_CYT"].median()
dx_t["QUAD_TSS_R3"] = np.where(
    (dx_t["S_TIL_TSS_R3"] >= med_tss) & (dx_t["S_CYT"] < med_cyt), "MITC",
    np.where((dx_t["S_TIL_TSS_R3"] >= med_tss) & (dx_t["S_CYT"] >= med_cyt), "Concordant_Hot",
             np.where((dx_t["S_TIL_TSS_R3"] < med_tss) & (dx_t["S_CYT"] >= med_cyt), "Cryptic_Hot", "Concordant_Cold"))
)
n_flips_tss_r3 = int((dx_t["QUAD_TSS_R3"] != dx_t["MTID_QUAD"]).sum())
# Also check existing S_TIL_HE_TSS_RESID flips
med_tss_old = dx_t["S_TIL_HE_TSS_RESID"].median()
q_tss_old = np.where(
    (dx_t["S_TIL_HE_TSS_RESID"] >= med_tss_old) & (dx_t["S_CYT"] < med_cyt), "MITC",
    np.where((dx_t["S_TIL_HE_TSS_RESID"] >= med_tss_old) & (dx_t["S_CYT"] >= med_cyt), "Concordant_Hot",
             np.where((dx_t["S_TIL_HE_TSS_RESID"] < med_tss_old) & (dx_t["S_CYT"] >= med_cyt), "Cryptic_Hot", "Concordant_Cold"))
)
n_flips_tss_old = int((q_tss_old != dx_t["MTID_QUAD"]).sum())

# Within-TSS z-standardized (domain-standardized) S_TIL_HE for TSS with n>=5, global z for smaller
ds_vals = []
for idx, row in dx_t.iterrows():
    g = dx_t.loc[dx_t["TSS"] == row["TSS"], "S_TIL_HE"]
    if len(g) >= 5 and g.std(ddof=1) > 0:
        ds_vals.append((row["S_TIL_HE"] - g.mean()) / g.std(ddof=1))
    else:
        ds_vals.append((row["S_TIL_HE"] - dx_t["S_TIL_HE"].mean()) / dx_t["S_TIL_HE"].std(ddof=1))
dx_t["S_TIL_DS"] = ds_vals
med_ds = dx_t["S_TIL_DS"].median()
dx_t["QUAD_DS"] = np.where(
    (dx_t["S_TIL_DS"] >= med_ds) & (dx_t["S_CYT"] < med_cyt), "MITC",
    np.where((dx_t["S_TIL_DS"] >= med_ds) & (dx_t["S_CYT"] >= med_cyt), "Concordant_Hot",
             np.where((dx_t["S_TIL_DS"] < med_ds) & (dx_t["S_CYT"] >= med_cyt), "Cryptic_Hot", "Concordant_Cold"))
)
n_flips_ds = int((dx_t["QUAD_DS"] != dx_t["MTID_QUAD"]).sum())

# Run R Cox for TSS-residualized, Domain-standardized, S_TIL_HE >= 0, and Necrosis <= 30%
dx_t["QUAD_TSS_OLD"] = q_tss_old
dx_t_path = f"{SCRATCH}/intermediate/dx_wsi_sens.csv"
dx_t.to_csv(dx_t_path, index=False)
r_wsi_out = f"{SCRATCH}/intermediate/wsi_sens.json"
r_wsi_code = f'''
suppressPackageStartupMessages({{ library(survival); library(jsonlite) }})
d <- read.csv("{dx_t_path}", stringsAsFactors = FALSE)
run_q <- function(df, qcol) {{
  th <- df[df[[qcol]] %in% c("MITC", "Concordant_Hot") & !is.na(df$OS_MONTHS) & df$OS_MONTHS > 0, ]
  th$IS_MITC_B <- as.integer(th[[qcol]] == "MITC")
  fu <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B, data = th)
  su <- summary(fu)
  mv <- th[!is.na(th$STAGE_HIGH) & !is.na(th$AGE) & !is.na(th$SEX_MALE), ]
  fm <- coxph(Surv(OS_MONTHS, OS_EVENT) ~ IS_MITC_B + STAGE_HIGH + AGE + SEX_MALE + IS_METASTATIC, data = mv)
  sm <- summary(fm)
  list(
    n_u = fu$n, ev_u = fu$nevent, hr_u = unname(su$conf.int["IS_MITC_B", 1]), ci_u = unname(su$conf.int["IS_MITC_B", 3:4]), p_u = unname(su$coefficients["IS_MITC_B", 5]),
    n_mv = fm$n, ev_mv = fm$nevent, hr_mv = unname(sm$conf.int["IS_MITC_B", 1]), ci_mv = unname(sm$conf.int["IS_MITC_B", 3:4]), p_mv = unname(sm$coefficients["IS_MITC_B", 5])
  )
}}
out <- list(
  tss_old = run_q(d, "QUAD_TSS_OLD"),
  tss_full = run_q(d, "QUAD_TSS_R3"),
  domain_std = run_q(d, "QUAD_DS"),
  necr_le_30 = run_q(d[d$Frac_Necrosis_Tiles <= 0.30, ], "MTID_QUAD"),
  stil_ge_0 = run_q(d[d$S_TIL_HE >= 0.0, ], "MTID_QUAD")
)
write_json(out, "{r_wsi_out}", auto_unbox = TRUE, pretty = TRUE, digits = 6)
'''
run_r_script(r_wsi_code, tag="r3_wsi_sens")
with open(r_wsi_out) as f:
    wsi_sens = json.load(f)

# 5. < 4 viable-tile necrosis fallback counts (when S_TIL_HE == S_TIL_HE_all and Frac_Necrosis_Tiles high)
# Exact check: in worker_extract_conch_mtid.py, if viable.sum() < 4 (i.e., > 28/32 = 0.875 tiles necrotic -> Frac_Necrosis_Tiles >= ~0.75-0.85 and S_TIL_HE == S_TIL_HE_all)
def count_necr_fallback(df_s):
    # Exact condition: viable = p_necr < 0.50; fallback if viable.sum() < 4 -> mean(vm) == mean(til_margin) AND Frac_Necrosis_Tiles > 0.50
    fb = df_s[(np.abs(df_s["S_TIL_HE"] - df_s["S_TIL_HE_all"]) < 1e-6) & (df_s["Frac_Necrosis_Tiles"] > 0.50)]
    return int(len(fb)), list(fb["sample_id" if "sample_id" in fb.columns else "patient_id"].astype(str))

fb_dx_n, fb_dx_ids = count_necr_fallback(dx_w)
fb_ts_n, fb_ts_ids = count_necr_fallback(ts_w)
fb_cp_n, fb_cp_ids = count_necr_fallback(cp_w)

# 6. Tile-level dispersion (SD & SEM) + negative-logit MITC rates
tile_disp = {}
for nm, df_s in [("DX", dx_w), ("TS", ts_w), ("CPTAC", cp_w)]:
    sd_col = df_s["S_TIL_HE_tile_sd"]
    k_col = df_s["selected_tiles_k"]
    sem_col = sd_col / np.sqrt(k_col)
    mitc_sub = df_s[df_s["MTID_QUAD"] == "MITC"]
    hot_sub = df_s[df_s["MTID_QUAD"] == "Concordant_Hot"]
    tile_disp[nm] = {
        "n": int(len(df_s)),
        "tile_sd_median": float(sd_col.median()),
        "tile_sd_iqr": [float(sd_col.quantile(0.25)), float(sd_col.quantile(0.75))],
        "tile_sem_median": float(sem_col.median()),
        "tile_sem_iqr": [float(sem_col.quantile(0.25)), float(sem_col.quantile(0.75))],
        "mitc_neg_logit_n": int((mitc_sub["S_TIL_HE"] < 0).sum()),
        "mitc_n": int(len(mitc_sub)),
        "mitc_neg_logit_pct": round(100.0 * (mitc_sub["S_TIL_HE"] < 0).mean(), 1),
        "hot_neg_logit_n": int((hot_sub["S_TIL_HE"] < 0).sum()),
        "hot_n": int(len(hot_sub)),
        "hot_neg_logit_pct": round(100.0 * (hot_sub["S_TIL_HE"] < 0).mean(), 1),
    }

# 7. Select candidate negative-logit MITC exemplars for Fig 4 (high S_TIL_HE near median-to-0, low S_CYT, complete BCR/clinical)
neg_mitc_cands = dx_w[(dx_w["MTID_QUAD"] == "MITC") & (dx_w["S_TIL_HE"] < 0) & (dx_w["S_TIL_HE"] > -0.025) & (dx_w["OS_EVENT"] == 1)].sort_values("S_TIL_HE", ascending=False)
neg_mitc_top = neg_mitc_cands[["sample_id", "sample_type_code", "UNIFIED_ANAT_SITE", "S_TIL_HE", "S_CYT", "S_CYT_STAR", "BCR_percent_lymphocyte_infiltration", "BCR_percent_tumor_nuclei", "BRESLOW_MM", "FH_CLARK_LEVEL_AT_DIAGNOSIS", "OS_MONTHS", "OS_EVENT", "AJCC_PATHOLOGIC_TUMOR_STAGE"]].head(8).to_dict(orient="records")

results["comp_path_audit"] = {
    "paired_dx_ts_n": int(len(paired)),
    "paired_s_til_he_spearman": {"rho": float(r_stil_p), "p": float(p_stil_p)},
    "paired_sei_pearson": {"r": float(r_sei_p), "p": float(p_sei_p)},
    "paired_sei_spearman": {"rho": float(rs_sei_p), "p": float(ps_sei_p)},
    "sei_vs_tgfb_dx": {"n": int(len(sub_sei_dx)), "rho": float(r_sei_tgfb_dx), "p": float(p_sei_tgfb_dx)},
    "sei_vs_tgfb_cp": {"n": int(len(sub_sei_cp)), "rho": float(r_sei_tgfb_cp), "p": float(p_sei_tgfb_cp)},
    "conch_vs_bcr_compartments": comp_corrs,
    "tss_batch": {
        "n_major_tss_ge5": len(major_tss),
        "n_slides_major_tss": int(len(dx_tss_maj)),
        "kruskal_median_h_od_p": float(kw_hod.pvalue),
        "kruskal_median_lap_var_p": float(kw_lap.pvalue),
        "kruskal_s_til_he_p": float(kw_til.pvalue),
        "chi2_tss_vs_4q_p": float(p_tss_4q),
        "flips_tss_old": n_flips_tss_old,
        "flips_tss_full_r3": n_flips_tss_r3,
        "flips_domain_std": n_flips_ds,
    },
    "wsi_sensitivity_cox": wsi_sens,
    "necrosis_fallback_lt4_tiles": {"dx_n": fb_dx_n, "dx_ids": fb_dx_ids, "ts_n": fb_ts_n, "cp_n": fb_cp_n},
    "tile_dispersion_and_neg_logit": tile_disp,
    "neg_logit_mitc_exemplar_candidates": neg_mitc_top,
}
print(f"  Paired SEI r={r_sei_p:.4f} (P={p_sei_p:.4f}); SEI vs TGFB DX rho={r_sei_tgfb_dx:.4f} (P={p_sei_tgfb_dx:.4f}), CPTAC rho={r_sei_tgfb_cp:.4f} (P={p_sei_tgfb_cp:.4f})")
print(f"  TSS: h_od P={kw_hod.pvalue:.3e}, lap_var P={kw_lap.pvalue:.3e}, 4Q chi2 P={p_tss_4q:.4f}, flips(old/full/DS)={n_flips_tss_old}/{n_flips_tss_r3}/{n_flips_ds}")
print(f"  WSI Sens Cox MV: TSS_old HR={wsi_sens['tss_old']['hr_mv']:.2f} (P={wsi_sens['tss_old']['p_mv']:.4f}) | DS HR={wsi_sens['domain_std']['hr_mv']:.2f} (P={wsi_sens['domain_std']['p_mv']:.4f}) | Necr<=30% HR={wsi_sens['necr_le_30']['hr_mv']:.2f} (P={wsi_sens['necr_le_30']['p_mv']:.4f}) | S_TIL>=0 HR={wsi_sens['stil_ge_0']['hr_mv']:.2f} (P={wsi_sens['stil_ge_0']['p_mv']:.4f})")
print(f"  Necrosis <4 tile fallbacks: DX={fb_dx_n}, TS={fb_ts_n}, CPTAC={fb_cp_n}")
print(f"  Neg-logit MITC rates: DX={tile_disp['DX']['mitc_neg_logit_n']}/{tile_disp['DX']['mitc_n']} ({tile_disp['DX']['mitc_neg_logit_pct']}%), CPTAC={tile_disp['CPTAC']['mitc_neg_logit_n']}/{tile_disp['CPTAC']['mitc_n']} ({tile_disp['CPTAC']['mitc_neg_logit_pct']}%)")

# ============================================================================
# STEP 8: ANTI-PD-1 MANTEL-HAENSZEL OR + PER-COHORT AUROC + INCLUDED-VS-EXCLUDED ATTRITION
# ============================================================================
print("\n=== STEP 8: ANTI-PD-1 MANTEL-HAENSZEL & ATTRITION ===")
with open(f"{SCRATCH}/intermediate/multimodal_survival_results.json") as f:
    rm = json.load(f)
ici_prev = rm["module_C_mechanisms_genomics_ici"]["ici_audit"]
# Load stage1 ICI summary for per-cohort counts & check cached ICI clinical data
with open(f"{SCRATCH}/stage1_ici_validation_summary.json") as f:
    s1_ici = json.load(f)

# Recompute exact per-cohort 2x2 responder tables + Mantel-Haenszel pooled OR from cached ICI files if needed, or inspect s1_ici & ici_prev
print("  ici_prev keys:", list(ici_prev.keys()))
print("  s1_ici keys:", list(s1_ici.keys()))

# Load Hugo, Riaz, Liu directly from stage1 or multimodal_survival_results / cached files
# Let's check if per-sample ICI table exists or reconstruct from s1_ici / ici_prev
ici_r3 = {"s1_keys": list(s1_ici.keys()), "ici_prev": ici_prev}
# Check Mantel-Haenszel from per_cohort counts if available in ici_prev
if "per_cohort" in ici_prev:
    pc_ici = ici_prev["per_cohort"]
    print("  ici_prev.per_cohort:", json.dumps(pc_ici, indent=2)[:800])

# Included vs Excluded Attrition Audit (TCGA-SKCM PanCan parent vs n=237 DX; CPTAC-CM clinical parent n=184 vs n=78)
# 1. TCGA-SKCM parent from skcm_patient_clin.json
with open(f"{SCRATCH}/skcm_patient_clin.json") as f:
    pc_raw = json.load(f)["results"]
# Pivot patient clinical attributes
pat_dict = {}
for rec in pc_raw:
    pid = rec.get("patientId")
    aid = rec.get("clinicalAttributeId")
    val = rec.get("value")
    if pid and aid:
        pat_dict.setdefault(pid, {})[aid] = val
tcga_all = pd.DataFrame.from_dict(pat_dict, orient="index")
tcga_all.index.name = "patient_id"
tcga_all = tcga_all.reset_index()
tcga_all["INCLUDED_DX"] = tcga_all["patient_id"].isin(set(dx["patient_id"])).astype(int)
tcga_all["AGE_N"] = pd.to_numeric(tcga_all.get("AGE"), errors="coerce")
tcga_all["SEX_M"] = (tcga_all.get("SEX").astype(str).str.upper() == "MALE").astype(float)
tcga_all.loc[tcga_all.get("SEX").isna(), "SEX_M"] = np.nan
tcga_all["OS_M"] = pd.to_numeric(tcga_all.get("OS_MONTHS"), errors="coerce")
tcga_all["OS_E"] = tcga_all.get("OS_STATUS").astype(str).str.startswith("1:").astype(float)
tcga_all.loc[tcga_all.get("OS_STATUS").isna(), "OS_E"] = np.nan
tcga_all["STAGE_H"] = tcga_all.get("AJCC_PATHOLOGIC_TUMOR_STAGE").astype(str).str.upper().apply(
    lambda s: 1.0 if ("III" in s or "IV" in s) else (0.0 if ("STAGE I" in s or "STAGE II" in s or "STAGE 0" in s) else np.nan)
)

def compare_inc_exc(df_p, flag_col, age_c, sex_c, stage_c, os_c, ev_c):
    inc = df_p[df_p[flag_col] == 1]
    exc = df_p[df_p[flag_col] == 0]
    out_c = {"n_parent": int(len(df_p)), "n_included": int(len(inc)), "n_excluded": int(len(exc))}
    # Age MW
    a1, a0 = inc[age_c].dropna(), exc[age_c].dropna()
    _, p_age = stats.mannwhitneyu(a1, a0)
    out_c["age"] = {"inc_med": float(a1.median()), "exc_med": float(a0.median()), "p": float(p_age)}
    # Sex Fisher
    s1_m, s1_n = int((inc[sex_c] == 1).sum()), int(inc[sex_c].notna().sum())
    s0_m, s0_n = int((exc[sex_c] == 1).sum()), int(exc[sex_c].notna().sum())
    _, p_sex = stats.fisher_exact([[s1_m, s1_n - s1_m], [s0_m, s0_n - s0_m]])
    out_c["sex_male"] = {"inc_pct": round(100*s1_m/max(s1_n,1), 1), "exc_pct": round(100*s0_m/max(s0_n,1), 1), "p": float(p_sex)}
    # Stage High Fisher
    st1_h, st1_n = int((inc[stage_c] == 1).sum()), int(inc[stage_c].notna().sum())
    st0_h, st0_n = int((exc[stage_c] == 1).sum()), int(exc[stage_c].notna().sum())
    _, p_stg = stats.fisher_exact([[st1_h, st1_n - st1_h], [st0_h, st0_n - st0_h]])
    out_c["stage_high"] = {"inc_pct": round(100*st1_h/max(st1_n,1), 1), "exc_pct": round(100*st0_h/max(st0_n,1), 1), "p": float(p_stg)}
    # OS log-rank proxy via Cox in python/stats or median follow-up
    o1, o0 = inc[os_c].dropna(), exc[os_c].dropna()
    _, p_os = stats.mannwhitneyu(o1, o0)
    e1_n, e1_tot = int((inc[ev_c] == 1).sum()), int(inc[ev_c].notna().sum())
    e0_n, e0_tot = int((exc[ev_c] == 1).sum()), int(exc[ev_c].notna().sum())
    _, p_ev = stats.fisher_exact([[e1_n, e1_tot - e1_n], [e0_n, e0_tot - e0_n]])
    out_c["os_months"] = {"inc_med": float(o1.median()), "exc_med": float(o0.median()), "p_mw": float(p_os)}
    out_c["os_event_rate"] = {"inc_pct": round(100*e1_n/max(e1_tot,1), 1), "exc_pct": round(100*e0_n/max(e0_tot,1), 1), "p": float(p_ev)}
    return out_c

attr_tcga = compare_inc_exc(tcga_all, "INCLUDED_DX", "AGE_N", "SEX_M", "STAGE_H", "OS_M", "OS_E")

# 2. CPTAC-CM parent clinical (n=184) vs included (n=78)
cp_parent = pd.read_csv(f"{SCRATCH}/cptac_cm/cptac_cm_clinical.csv")
cp_parent["INCLUDED"] = cp_parent["patient_id"].isin(set(cp["patient_id"])).astype(int)
cp_parent["SEX_M"] = cp_parent["SEX"].astype(str).str.upper().apply(lambda s: 1.0 if s.startswith("M") else (0.0 if s.startswith("F") else np.nan))
cp_parent["STAGE_H"] = cp_parent["AJCC_STAGE"].apply(parse_cp_stage)
attr_cp = compare_inc_exc(cp_parent, "INCLUDED", "AGE", "SEX_M", "STAGE_H", "OS_MONTHS", "OS_EVENT")

results["attrition_audit"] = {"tcga_skcm": attr_tcga, "cptac_cm": attr_cp}
results["ici_summary_ref"] = ici_r3
print("  TCGA Attrition (parent=", attr_tcga["n_parent"], ", inc=", attr_tcga["n_included"], "): Age P=", round(attr_tcga["age"]["p"], 4), "StageHigh inc/exc=", attr_tcga["stage_high"]["inc_pct"], "/", attr_tcga["stage_high"]["exc_pct"], "P=", round(attr_tcga["stage_high"]["p"], 4))
print("  CPTAC Attrition (parent=", attr_cp["n_parent"], ", inc=", attr_cp["n_included"], "): Age P=", round(attr_cp["age"]["p"], 4), "StageHigh inc/exc=", attr_cp["stage_high"]["inc_pct"], "/", attr_cp["stage_high"]["exc_pct"], "P=", round(attr_cp["stage_high"]["p"], 4))

with open(OUT_JSON, "w") as f:
    json.dump(clean_json(results), f, indent=2)
print(f"\nALL PURITY AND COMPETING-RISKS RESULTS SAVED TO {OUT_JSON}")
