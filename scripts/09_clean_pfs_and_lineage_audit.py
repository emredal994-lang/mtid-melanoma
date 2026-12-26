#!/usr/bin/env python3
"""
Audited Two-Trial PFS (Excluding Upstream-Corrupted Gide_2019 PFS) &
True 3-Stratum Melanoma Lineage Audit for the MITC Cutaneous Melanoma Manuscript.

Outputs:
  - data/ici_clean_pfs_and_lineage_audit.csv
  - data/figure_inputs/clean_pfs_and_revision_audit.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
import os
SCR = Path(os.environ.get("MTID_RAW_CACHE_DIR", str(ROOT / "raw_cache")))
DATA = ROOT / "data"
RAW_ICI = SCR / "novel_discovery/track1_ici/raw"


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        return s * 0.0
    return (s - s.mean()) / sd


def stratified_c_index(df: pd.DataFrame, score_col: str, t_col: str, e_col: str, strata_col: str = "COHORT_STD") -> float:
    """Weighted within-cohort Harrell's C-index (higher score = higher risk -> -score passed to lifelines)."""
    num = 0.0
    den = 0.0
    for _, g in df.groupby(strata_col):
        g = g[[score_col, t_col, e_col]].dropna()
        if len(g) < 5 or g[e_col].sum() < 2:
            continue
        t = g[t_col].values
        e = g[e_col].values.astype(int)
        x = g[score_col].values
        # Count comparable pairs exactly
        n = len(t)
        conc = 0.0
        comp = 0.0
        for i in range(n):
            if e[i] != 1:
                continue
            for j in range(n):
                if t[j] > t[i]:
                    comp += 1.0
                    if x[i] > x[j]:
                        conc += 1.0
                    elif x[i] == x[j]:
                        conc += 0.5
        num += conc
        den += comp
    return float(num / den) if den > 0 else float("nan")


def fit_strat_cox(df: pd.DataFrame, covs: list[str], t_col: str, e_col: str, strata_col: str = "COHORT_STD", penalizer: float = 0.01) -> dict:
    cols = [t_col, e_col, strata_col] + covs
    sub = df[cols].dropna().copy()
    sub = sub[sub[t_col] > 0].copy()
    if len(sub) < 10 or sub[e_col].sum() < 3:
        return {"n": int(len(sub)), "events": int(sub[e_col].sum()) if len(sub) else 0, "hr": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan}
    use_strata = [strata_col] if sub[strata_col].nunique() > 1 else None
    fit_df = sub[[t_col, e_col] + covs + ([strata_col] if use_strata else [])]
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(fit_df, duration_col=t_col, event_col=e_col, strata=use_strata)
    v = covs[0]
    res = {
        "n": int(len(sub)),
        "events": int(sub[e_col].sum()),
        "hr": float(np.exp(cph.params_[v])),
        "ci_lo": float(np.exp(cph.confidence_intervals_.loc[v, "95% lower-bound"])),
        "ci_hi": float(np.exp(cph.confidence_intervals_.loc[v, "95% upper-bound"])),
        "p": float(cph.summary.loc[v, "p"]),
        "ll": float(cph.log_likelihood_),
        "params": {c: float(cph.params_[c]) for c in covs},
    }
    if len(covs) > 1:
        cph_base = CoxPHFitter(penalizer=penalizer)
        cph_base.fit(fit_df.drop(columns=[v]), duration_col=t_col, event_col=e_col, strata=use_strata)
        lrt_stat = max(0.0, 2.0 * (cph.log_likelihood_ - cph_base.log_likelihood_))
        res["lrt_chi2"] = float(lrt_stat)
        res["lrt_p"] = float(stats.chi2.sf(lrt_stat, df=1))
    return res


def km_high_low(df: pd.DataFrame, score_col: str, t_col: str, e_col: str, strata_col: str = "COHORT_STD") -> dict:
    sub = df[[score_col, t_col, e_col, strata_col]].dropna().copy()
    sub = sub[sub[t_col] > 0].copy()
    # Within-cohort median split (matches manuscript convention)
    sub["grp_hi"] = 0
    for coh, idx in sub.groupby(strata_col).groups.items():
        med = sub.loc[idx, score_col].median()
        sub.loc[idx, "grp_hi"] = (sub.loc[idx, score_col] >= med).astype(int)
    hi = sub[sub["grp_hi"] == 1]
    lo = sub[sub["grp_hi"] == 0]
    km_hi = KaplanMeierFitter().fit(hi[t_col], hi[e_col])
    km_lo = KaplanMeierFitter().fit(lo[t_col], lo[e_col])
    lr = logrank_test(hi[t_col], lo[t_col], event_observed_A=hi[e_col], event_observed_B=lo[e_col])
    med_hi = float(km_hi.median_survival_time_) if np.isfinite(km_hi.median_survival_time_) else None
    med_lo = float(km_lo.median_survival_time_) if np.isfinite(km_lo.median_survival_time_) else None
    fold = float(med_lo / med_hi) if (med_hi and med_lo and med_hi > 0) else None
    return {
        "n": int(len(sub)),
        "events": int(sub[e_col].sum()),
        "n_high": int(len(hi)),
        "events_high": int(hi[e_col].sum()),
        "median_high": med_hi,
        "s12_high": float(km_hi.predict(12.0)),
        "n_low": int(len(lo)),
        "events_low": int(lo[e_col].sum()),
        "median_low": med_lo,
        "s12_low": float(km_lo.predict(12.0)),
        "fold_ratio": fold,
        "logrank_p": float(lr.p_value),
    }


def compute_ipcw_weights(t: np.ndarray, e: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Uno IPCW weights at fixed horizon tau: G(t) = P(C > t) estimated via KM on censoring (1 - e)."""
    km_c = KaplanMeierFitter().fit(t, 1 - e)
    n = len(t)
    y = np.zeros(n, dtype=float)
    w = np.zeros(n, dtype=float)
    g_tau = max(float(km_c.predict(tau)), 1e-4)
    for i in range(n):
        if t[i] <= tau and e[i] == 1:
            y[i] = 1.0
            # Left-limit G(t_i-)
            g_ti = max(float(km_c.predict(max(t[i] - 1e-6, 0.0))), 1e-4)
            w[i] = 1.0 / g_ti
        elif t[i] > tau:
            y[i] = 0.0
            w[i] = 1.0 / g_tau
        else:
            y[i] = 0.0
            w[i] = 0.0
    return y, w


def ipcw_metrics_and_dca(df: pd.DataFrame, base_cols: list[str], add_col: str, t_col: str, e_col: str, tau: float = 12.0, n_boot: int = 500, seed: int = 20260420) -> dict:
    cols = [t_col, e_col, "COHORT_STD", add_col] + base_cols
    sub = df[cols].dropna().copy()
    sub = sub[sub[t_col] > 0].copy().reset_index(drop=True)
    strata = ["COHORT_STD"] if sub["COHORT_STD"].nunique() > 1 else None

    def _fit_risk(d: pd.DataFrame, covs: list[str]) -> np.ndarray:
        use_st = ["COHORT_STD"] if d["COHORT_STD"].nunique() > 1 else None
        cph = CoxPHFitter(penalizer=0.05)
        cph.fit(d[[t_col, e_col] + covs + (use_st if use_st else [])], duration_col=t_col, event_col=e_col, strata=use_st)
        sf = cph.predict_survival_function(d[covs + (use_st if use_st else [])], times=[tau])
        return 1.0 - sf.iloc[0].values

    p_base = _fit_risk(sub, base_cols)
    p_full = _fit_risk(sub, base_cols + [add_col])
    t = sub[t_col].values
    e = sub[e_col].values.astype(int)
    y, w = compute_ipcw_weights(t, e, tau)

    def _eval(y_v, w_v, pb, pf):
        prev = float(np.sum(w_v * y_v) / np.sum(w_v))
        # Weighted AUC
        idx_c = np.where((y_v == 1) & (w_v > 0))[0]
        idx_0 = np.where((y_v == 0) & (w_v > 0))[0]
        def _wauc(p):
            num = 0.0
            den = 0.0
            for i in idx_c:
                wi = w_v[i]
                diffs = p[i] - p[idx_0]
                w0 = w_v[idx_0]
                num += wi * np.sum(w0 * ((diffs > 0).astype(float) + 0.5 * (diffs == 0).astype(float)))
                den += wi * np.sum(w0)
            return float(num / den) if den > 0 else np.nan
        auc_b = _wauc(pb)
        auc_f = _wauc(pf)
        # Weighted Brier
        br_null = float(np.sum(w_v * (y_v - prev) ** 2) / np.sum(w_v))
        br_b = float(np.sum(w_v * (y_v - pb) ** 2) / np.sum(w_v))
        br_f = float(np.sum(w_v * (y_v - pf) ** 2) / np.sum(w_v))
        # Weighted cNRI and IDI
        w_case = np.sum(w_v[idx_c])
        w_ctrl = np.sum(w_v[idx_0])
        nri_ev = float((np.sum(w_v[idx_c] * (pf[idx_c] > pb[idx_c])) - np.sum(w_v[idx_c] * (pf[idx_c] < pb[idx_c]))) / w_case) if w_case > 0 else np.nan
        nri_ne = float((np.sum(w_v[idx_0] * (pf[idx_0] < pb[idx_0])) - np.sum(w_v[idx_0] * (pf[idx_0] > pb[idx_0]))) / w_ctrl) if w_ctrl > 0 else np.nan
        cnri = nri_ev + nri_ne
        idi = float((np.sum(w_v[idx_c] * (pf[idx_c] - pb[idx_c])) / w_case) - (np.sum(w_v[idx_0] * (pf[idx_0] - pb[idx_0])) / w_ctrl)) if (w_case > 0 and w_ctrl > 0) else np.nan
        # DCA across pt = 0.15..0.80
        pts = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
        dca = {}
        w_tot = np.sum(w_v)
        for pt in pts:
            odds = pt / (1.0 - pt)
            nb_all = prev - (1.0 - prev) * odds
            def _nb(p):
                sel = p >= pt
                tp = float(np.sum(w_v * y_v * sel) / w_tot)
                fp = float(np.sum(w_v * (1.0 - y_v) * sel) / w_tot)
                return tp - fp * odds
            nb_b = _nb(pb)
            nb_f = _nb(pf)
            dca[f"{pt:.2f}"] = {"nb_all": nb_all, "nb_base": nb_b, "nb_full": nb_f, "dnb": nb_f - nb_b}
        return {"auc_base": auc_b, "auc_full": auc_f, "dauc": auc_f - auc_b, "brier_null": br_null, "brier_base": br_b, "brier_full": br_f, "dbrier": br_f - br_b, "cnri": cnri, "idi": idi, "dca": dca}

    pt_est = _eval(y, w, p_base, p_full)
    # Stratified bootstrap for 95% CIs (refitting inside bootstrap to reflect model uncertainty)
    rng = np.random.default_rng(seed)
    boot_dauc, boot_cnri, boot_idi = [], [], []
    boot_dnb = {k: [] for k in pt_est["dca"]}
    cohorts = sub["COHORT_STD"].unique()
    coh_idx = {c: np.where(sub["COHORT_STD"].values == c)[0] for c in cohorts}
    for _ in range(n_boot):
        b_idx = np.concatenate([rng.choice(coh_idx[c], size=len(coh_idx[c]), replace=True) for c in cohorts])
        bd = sub.iloc[b_idx].reset_index(drop=True)
        try:
            pb_b = _fit_risk(bd, base_cols)
            pf_b = _fit_risk(bd, base_cols + [add_col])
            yb, wb = compute_ipcw_weights(bd[t_col].values, bd[e_col].values.astype(int), tau)
            if np.sum((yb == 1) & (wb > 0)) < 3 or np.sum((yb == 0) & (wb > 0)) < 3:
                continue
            be = _eval(yb, wb, pb_b, pf_b)
            boot_dauc.append(be["dauc"])
            boot_cnri.append(be["cnri"])
            boot_idi.append(be["idi"])
            for k in boot_dnb:
                boot_dnb[k].append(be["dca"][k]["dnb"])
        except Exception:
            continue

    def _ci_p(arr):
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        if len(a) < 20:
            return [np.nan, np.nan], np.nan
        lo, hi = np.percentile(a, [2.5, 97.5])
        p2 = float(2.0 * min(np.mean(a <= 0), np.mean(a >= 0)))
        return [float(lo), float(hi)], p2

    dauc_ci, dauc_p = _ci_p(boot_dauc)
    cnri_ci, cnri_p = _ci_p(boot_cnri)
    idi_ci, idi_p = _ci_p(boot_idi)
    for k in pt_est["dca"]:
        ci, bp = _ci_p(boot_dnb[k])
        pt_est["dca"][k]["dnb_ci"] = ci
        pt_est["dca"][k]["dnb_boot_p"] = bp

    pt_est["n"] = int(len(sub))
    pt_est["events"] = int(sub[e_col].sum())
    pt_est["cases_by_tau"] = int(np.sum((t <= tau) & (e == 1)))
    pt_est["controls_past_tau"] = int(np.sum(t > tau))
    pt_est["early_censored"] = int(np.sum((t <= tau) & (e == 0)))
    pt_est["n_boot_ok"] = int(len(boot_dauc))
    pt_est["dauc_ci"] = dauc_ci
    pt_est["dauc_boot_p"] = dauc_p
    pt_est["cnri_ci"] = cnri_ci
    pt_est["cnri_boot_p"] = cnri_p
    pt_est["idi_ci"] = idi_ci
    pt_est["idi_boot_p"] = idi_p
    return pt_est


def load_true_lineage_map() -> dict[tuple[str, str], str]:
    """Build exact 3-stratum lineage map from raw cBioPortal clinical JSONs."""
    lmap = {}
    site_attrs = {"PRIMARY_TYPE", "PRIMARY_SITE", "MELANOMA_TYPE", "MELANOMA_SUBTYPE", "MELANOMA_PRIMARY_SITE", "SUBTYPE", "TUMOR_SUBTYPE", "TISSUE_SUBTYPE", "CANCER_TYPE_DETAILED"}

    def _classify(val: str) -> str:
        v = str(val).strip().lower()
        if any(k in v for k in ("mucosal", "acral", "ocular", "uveal")):
            return "Confirmed_NonCutaneous"
        if v in ("occult", "unknown", "other", "unknown primary"):
            return "Unknown_Primary_Occult"
        return "Cutaneous_Skin"

    # Liu 2019
    p_liu = json.loads((RAW_ICI / "clin_pat_mel_dfci_2019.json").read_text())["results"]
    s_liu = json.loads((RAW_ICI / "clin_samp_mel_dfci_2019.json").read_text())["results"]
    for r in p_liu + s_liu:
        if r.get("clinicalAttributeId") in site_attrs:
            lmap[("Liu_2019", r["patientId"])] = _classify(r["value"])

    # VanAllen 2015
    p_va = json.loads((RAW_ICI / "clin_pat_vanallen_2015.json").read_text())["results"]
    s_va = json.loads((RAW_ICI / "clin_samp_vanallen_2015.json").read_text())["results"]
    for r in p_va + s_va:
        if r.get("clinicalAttributeId") in site_attrs:
            lmap[("VanAllen_2015", r["patientId"])] = _classify(r["value"])

    # Riaz 2017
    p_ri = json.loads((RAW_ICI / "clin_pat_riaz_2017.json").read_text())["results"]
    for r in p_ri:
        if r.get("clinicalAttributeId") in site_attrs:
            lmap[("Riaz_2017", r["patientId"])] = _classify(r["value"])
    return lmap


def compute_tide_mfp_and_extra(ici: pd.DataFrame) -> pd.DataFrame:
    sym2ent = json.loads((SCR / "external_sigs/mfp_sym_to_entrez.json").read_text())
    _gref = pd.read_pickle(SCR / "external_sigs/Gene_Ref.pkl")
    if isinstance(_gref, dict) and "Symbol" in _gref:
        for _sym, _eid in _gref["Symbol"].dropna().items():
            try:
                sym2ent.setdefault(str(_sym).upper(), int(_eid))
            except Exception:
                pass
    extra_entrez = {
        "SCD5": 79966, "ELOVL6": 79071, "ACSL4": 2182, "LPCAT3": 10162,
        "UBA2": 10054, "NAE1": 8883, "COPS2": 9318, "SMARCAD1": 56916, "COPS5": 10987, "PIAS2": 9063,
        "EXOC1": 55763, "VPS36": 51028, "PIBF1": 10464, "RAB11A": 8766, "PDCD6IP": 10015,
        "TAPBP": 6892, "TAPBPL": 55080, "NLRC5": 84166, "ICAM1": 3383, "RNF213": 57674, "FBXO6": 26270,
    }
    for k, v in extra_entrez.items():
        sym2ent.setdefault(k, v)

    mfp_sigs = {}
    for line in (SCR / "external_sigs/BostonGene_MFP_gene_signatures.gmt").read_text().splitlines():
        parts = [x.strip() for x in line.split("\t") if x.strip()]
        if len(parts) >= 3:
            mfp_sigs[parts[0]] = parts[2:]

    _ext_dir = SCR / "external_sigs"
    _tide_pkg = types.ModuleType("tidepy")
    _tide_pkg.__path__ = [str(_ext_dir)]
    sys.modules["tidepy"] = _tide_pkg
    for _sub in ["utils", "model"]:
        _spec = importlib.util.spec_from_file_location(f"tidepy.{_sub}", str(_ext_dir / f"{_sub}.py"))
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[f"tidepy.{_sub}"] = _mod
        _spec.loader.exec_module(_mod)
        setattr(_tide_pkg, _sub, _mod)
    _tide_pkg.utils.read_data_object = lambda fn: pd.read_pickle(_ext_dir / fn)
    _pspec = importlib.util.spec_from_file_location("tidepy.pred", str(_ext_dir / "pred.py"))
    _pmod = importlib.util.module_from_spec(_pspec)
    sys.modules["tidepy.pred"] = _pmod
    _pspec.loader.exec_module(_pmod)
    run_tide = _pmod.TIDE

    COHORT_CFG = {
        "Gide_2019": {"file": "Gide_2019", "linear": False},
        "Hugo_2016": {"file": "Hugo_2016", "linear": False},
        "Liu_2019": {"file": "Liu_2019", "linear": True},
        "Riaz_2017": {"file": "Riaz_2017", "linear": False},
        "VanAllen_2015": {"file": "VanAllen_2015", "linear": True},
    }

    rows = []
    for cs, cfg in COHORT_CFG.items():
        pq = pd.read_parquet(SCR / f"external_sigs/ici_full_cache/{cfg['file']}_expr.parquet")
        sj = json.loads((SCR / f"external_sigs/ici_full_cache/{cfg['file']}_samples.json").read_text())
        sub_ici = ici[ici["COHORT_STD"] == cs].copy()
        sj_by_pat = {}
        for rec in sj:
            sj_by_pat.setdefault(rec["patientId"], []).append(rec["sampleId"])
        pat_to_col = {}
        for pid in sub_ici["patient_id"].astype(str):
            col = None
            if cs == "Gide_2019" and f"{pid}_Pre" in pq.columns:
                col = f"{pid}_Pre"
            elif cs in ("Hugo_2016", "VanAllen_2015") and pid in pq.columns:
                col = pid
            elif cs == "Liu_2019":
                for c in sj_by_pat.get(pid, []):
                    if c in pq.columns:
                        col = c
                        break
            elif cs == "Riaz_2017":
                base = pid.split("_")[0]
                for c in sj_by_pat.get(base, []):
                    if c.lower().endswith("_pre") and c in pq.columns:
                        col = c
                        break
            if col is not None:
                pat_to_col[pid] = col

        matched_pids = [p for p in sub_ici["patient_id"].astype(str) if p in pat_to_col]
        expr_pre = pq[[pat_to_col[p] for p in matched_pids]].copy()
        expr_pre.columns = matched_pids
        if cfg["linear"]:
            expr_pre = np.log2(np.clip(expr_pre.astype(float), 0.0, None) + 1.0)
        else:
            expr_pre = expr_pre.astype(float)

        expr_centered = expr_pre.sub(expr_pre.mean(axis=1), axis=0)
        tide_df = run_tide(expr_centered, cancer="Melanoma", pretreat=False, vthres=0.0, ignore_norm=True)

        expr_z = expr_pre.sub(expr_pre.mean(axis=1), axis=0).div(expr_pre.std(axis=1, ddof=1).replace(0, np.nan), axis=0)
        sig_scores = {}
        for sname, genes in mfp_sigs.items():
            eids = [int(sym2ent[g]) for g in genes if g in sym2ent and int(sym2ent[g]) in expr_z.index]
            if eids:
                sig_scores[sname] = expr_z.loc[eids].mean(axis=0)
        mfp_df = pd.DataFrame(sig_scores)
        ie_cols = [c for c in mfp_df.columns if any(k in c.lower() for k in ["t_cell", "effector", "nk_", "b_cell", "m1_", "antitumor", "coactivation", "checkpoint", "mhc", "th1"])]
        f_cols = [c for c in mfp_df.columns if any(k in c.lower() for k in ["caf", "matrix", "angio", "endothel", "protumor", "emt", "treg", "macrophage", "mdsc", "neutrophil"])]
        mfp_df["MFP_Immune_Axis"] = zscore(mfp_df[ie_cols].mean(axis=1))
        mfp_df["MFP_Fibrotic_Axis"] = zscore(mfp_df[f_cols].mean(axis=1))
        mfp_df["MFP_Resist_F_minus_I"] = zscore(mfp_df["MFP_Fibrotic_Axis"] - mfp_df["MFP_Immune_Axis"])

        def _raw_gene(g):
            eid = int(sym2ent[g]) if g in sym2ent else -1
            return expr_pre.loc[eid] if eid in expr_pre.index else pd.Series(np.nan, index=expr_pre.columns)

        mufa_noscd5_z = zscore(_raw_gene("ELOVL6") - 0.5 * (_raw_gene("ACSL4") + _raw_gene("LPCAT3")))

        for pid in matched_pids:
            rows.append({
                "COHORT_STD": cs,
                "patient_id": pid,
                "TIDE_Total": float(tide_df.loc[pid, "TIDE"]) if pid in tide_df.index else np.nan,
                "TIDE_Dysfunction": float(tide_df.loc[pid, "Dysfunction"]) if pid in tide_df.index else np.nan,
                "TIDE_Exclusion": float(tide_df.loc[pid, "Exclusion"]) if pid in tide_df.index else np.nan,
                "MFP_Resist_F_minus_I": float(mfp_df.loc[pid, "MFP_Resist_F_minus_I"]),
                "MUFA_PUFA_noSCD5_z": float(mufa_noscd5_z[pid]),
            })
    return pd.DataFrame(rows)


def main():
    ici = pd.read_csv(DATA / "ici_5cohorts_N305_unified_full20_benchmarks.csv")
    ici["patient_id"] = ici["patient_id"].astype(str)

    # Matched 6-gene RNA score (higher = MITC / worse prognosis)
    ici["RNA6_eq"] = (
        ici["gz_CFI"] + ici["gz_ELOVL6"] + ici["gz_CLDN7"]
        - ici["gz_NFKB2"] - ici["gz_DOK2"] - ici["gz_PTPRCAP"]
    ) / 6.0
    ici["RNA6_cz"] = ici.groupby("COHORT_STD")["RNA6_eq"].transform(zscore)

    # Add TIDE, MFP, MUFA_PUFA_noSCD5
    ext_df = compute_tide_mfp_and_extra(ici)
    ici = ici.merge(ext_df, on=["COHORT_STD", "patient_id"], how="left")
    for col in ["TIDE_Total", "TIDE_Dysfunction", "TIDE_Exclusion", "MFP_Resist_F_minus_I"]:
        ici[f"{col}_cz"] = ici.groupby("COHORT_STD")[col].transform(zscore)

    # True 3-stratum lineage
    lmap = load_true_lineage_map()
    def _lin(row):
        cs = row["COHORT_STD"]
        pid = str(row["patient_id"])
        if cs in ("Gide_2019", "Hugo_2016"):
            return "Cutaneous_Skin"
        if (cs, pid) in lmap:
            return lmap[(cs, pid)]
        base = pid.split("_")[0]
        if (cs, base) in lmap:
            return lmap[(cs, base)]
        return "Cutaneous_Skin"
    ici["LINEAGE_3STRAT"] = ici.apply(_lin, axis=1)

    print("=== TRUE 3-STRATUM LINEAGE COUNTS ===")
    print(pd.crosstab(ici["COHORT_STD"], ici["LINEAGE_3STRAT"], margins=True))
    print("\nTCELL_HIGH == 1:")
    print(pd.crosstab(ici.loc[ici["TCELL_HIGH"] == 1, "COHORT_STD"], ici.loc[ici["TCELL_HIGH"] == 1, "LINEAGE_3STRAT"], margins=True))

    # Audited two-trial PFS dataset: strictly Liu_2019 + VanAllen_2015 (Gide_2019 PFS excluded!)
    pfs_clean = ici[ici["COHORT_STD"].isin(["Liu_2019", "VanAllen_2015"])].dropna(subset=["PFS_MONTHS", "PFS_EVENT"]).copy()
    pfs_th = pfs_clean[pfs_clean["TCELL_HIGH"] == 1].copy()
    os_all = ici.dropna(subset=["OS_MONTHS", "OS_EVENT"]).copy()
    os_all = os_all[os_all["OS_MONTHS"] > 0].copy()
    os_th = os_all[os_all["TCELL_HIGH"] == 1].copy()

    out = {"metadata": {"pfs_clean_cohorts": ["Liu_2019", "VanAllen_2015"], "excluded_pfs_cohort": "Gide_2019 (upstream cBioPortal PFS_STATUS == 1 - DCB)"}}

    # 1. Audited PFS KM & Cox (All n=156 & TCELL_HIGH n=78)
    out["clean_pfs_all_n156"] = {
        "km_twoaxis": km_high_low(pfs_clean, "TwoAxis_Full20_cz", "PFS_MONTHS", "PFS_EVENT"),
        "cox_unadj": fit_strat_cox(pfs_clean, ["TwoAxis_Full20_cz"], "PFS_MONTHS", "PFS_EVENT"),
        "cox_cd8adj": fit_strat_cox(pfs_clean, ["TwoAxis_Full20_cz", "z_CD8_CD3"], "PFS_MONTHS", "PFS_EVENT"),
        "cox_tide_mfp_adj": fit_strat_cox(pfs_clean, ["TwoAxis_Full20_cz", "TIDE_Total_cz", "TIDE_Dysfunction_cz", "MFP_Resist_F_minus_I_cz"], "PFS_MONTHS", "PFS_EVENT"),
        "cox_4std_adj": fit_strat_cox(pfs_clean, ["TwoAxis_Full20_cz", "TMB_log10_z", "z_CD274", "Ayers_GEP_18_cz", "z_CD8_CD3"], "PFS_MONTHS", "PFS_EVENT"),
        "cox_4std_clin_adj": fit_strat_cox(pfs_clean, ["TwoAxis_Full20_cz", "TMB_log10_z", "z_CD274", "Ayers_GEP_18_cz", "z_CD8_CD3", "M1C_BIN", "LDH_ELEV_BIN", "SEX_MALE", "PRIOR_IPI"], "PFS_MONTHS", "PFS_EVENT"),
        "rna6_cd8adj": fit_strat_cox(pfs_clean, ["RNA6_cz", "z_CD8_CD3"], "PFS_MONTHS", "PFS_EVENT"),
        "axis2_cd8adj": fit_strat_cox(pfs_clean, ["Axis2_8gene_cz", "z_CD8_CD3"], "PFS_MONTHS", "PFS_EVENT"),
        "mufa_noscd5_unadj": fit_strat_cox(pfs_clean, ["MUFA_PUFA_noSCD5_z"], "PFS_MONTHS", "PFS_EVENT"),
    }

    # Per-trial audited PFS CD8-adjusted HRs (Liu_2019 & VanAllen_2015)
    out["clean_pfs_per_trial"] = {
        coh: fit_strat_cox(pfs_clean[pfs_clean["COHORT_STD"] == coh], ["TwoAxis_Full20_cz", "z_CD8_CD3"], "PFS_MONTHS", "PFS_EVENT")
        for coh in ["Liu_2019", "VanAllen_2015"]
    }

    # 2. Clean TCELL_HIGH PFS (n=78, 58 events) & Matched-Denominator Benchmarks
    # Note: ALL 78 patients in Liu + VanAllen TCELL_HIGH have TMB, TIDE, MFP, GEP, PD-L1, CD8!
    markers = {
        "RNA6_Matched": ("RNA6_cz", +1),
        "TwoAxis_Full20": ("TwoAxis_Full20_cz", +1),
        "Axis2_8gene": ("Axis2_8gene_cz", +1),
        "Axis1_Full12": ("Axis1_Full12_cz", +1),
        "MFP_Resist_F_minus_I": ("MFP_Resist_F_minus_I_cz", +1),
        "TMB_LowRisk_neg": ("TMB_log10_z", -1),  # higher TMB = lower risk; compute both directions
        "CD8_CD3_neg": ("z_CD8_CD3", -1),
        "Ayers_GEP_18_neg": ("Ayers_GEP_18_cz", -1),
        "PDL1_CD274_neg": ("z_CD274", -1),
        "TIDE_Total": ("TIDE_Total_cz", +1),
    }

    th_pfs_bench = {}
    for mname, (col, sgn) in markers.items():
        tmp = pfs_th.copy()
        tmp["_sc"] = sgn * tmp[col]
        c_val = stratified_c_index(tmp, "_sc", "PFS_MONTHS", "PFS_EVENT")
        cox = fit_strat_cox(tmp, [col], "PFS_MONTHS", "PFS_EVENT")
        th_pfs_bench[mname] = {"n": cox["n"], "events": cox["events"], "strat_C": c_val, "hr": cox["hr"], "ci_lo": cox["ci_lo"], "ci_hi": cox["ci_hi"], "p": cox["p"]}

    # Also matched-denominator OS inside TCELL_HIGH: both full n=154 AND TMB-available matched n=115
    os_th_tmb = os_th.dropna(subset=["TMB_log10_z"]).copy()
    th_os_bench_154 = {}
    th_os_bench_115 = {}
    for mname, (col, sgn) in markers.items():
        for label, dsub, target in [("154", os_th, th_os_bench_154), ("115", os_th_tmb, th_os_bench_115)]:
            tmp = dsub.dropna(subset=[col]).copy()
            tmp["_sc"] = sgn * tmp[col]
            c_val = stratified_c_index(tmp, "_sc", "OS_MONTHS", "OS_EVENT")
            cox = fit_strat_cox(tmp, [col], "OS_MONTHS", "OS_EVENT")
            target[mname] = {"n": cox["n"], "events": cox["events"], "strat_C": c_val, "hr": cox["hr"], "ci_lo": cox["ci_lo"], "ci_hi": cox["ci_hi"], "p": cox["p"]}

    out["clean_pfs_tcell_high_n78"] = {
        "km_twoaxis": km_high_low(pfs_th, "TwoAxis_Full20_cz", "PFS_MONTHS", "PFS_EVENT"),
        "km_rna6": km_high_low(pfs_th, "RNA6_cz", "PFS_MONTHS", "PFS_EVENT"),
        "single_markers_matched_n78": th_pfs_bench,
        "cox_unadj": fit_strat_cox(pfs_th, ["TwoAxis_Full20_cz"], "PFS_MONTHS", "PFS_EVENT"),
        "cox_cd8adj": fit_strat_cox(pfs_th, ["TwoAxis_Full20_cz", "z_CD8_CD3"], "PFS_MONTHS", "PFS_EVENT"),
        "rna6_cd8adj": fit_strat_cox(pfs_th, ["RNA6_cz", "z_CD8_CD3"], "PFS_MONTHS", "PFS_EVENT"),
        "axis2_cd8adj": fit_strat_cox(pfs_th, ["Axis2_8gene_cz", "z_CD8_CD3"], "PFS_MONTHS", "PFS_EVENT"),
        "mufa_noscd5_unadj": fit_strat_cox(pfs_th, ["MUFA_PUFA_noSCD5_z"], "PFS_MONTHS", "PFS_EVENT"),
        "cox_tide_mfp_adj": fit_strat_cox(pfs_th, ["TwoAxis_Full20_cz", "TIDE_Total_cz", "TIDE_Dysfunction_cz", "MFP_Resist_F_minus_I_cz"], "PFS_MONTHS", "PFS_EVENT"),
        "cox_4std_adj": fit_strat_cox(pfs_th, ["TwoAxis_Full20_cz", "TMB_log10_z", "z_CD274", "Ayers_GEP_18_cz", "z_CD8_CD3"], "PFS_MONTHS", "PFS_EVENT"),
        "cox_4std_clin_adj": fit_strat_cox(pfs_th, ["TwoAxis_Full20_cz", "TMB_log10_z", "z_CD274", "Ayers_GEP_18_cz", "z_CD8_CD3", "M1C_BIN", "LDH_ELEV_BIN", "SEX_MALE", "PRIOR_IPI"], "PFS_MONTHS", "PFS_EVENT"),
    }
    out["os_tcell_high_benchmarks"] = {"all_n154": th_os_bench_154, "matched_tmb_n115": th_os_bench_115}

    # 3. Clean Anti-PD-1 Monotherapy PFS (Liu_2019, n=116 all / n=58 TCELL_HIGH) + 2x2 Factorial + VanAllen CTLA-4 Interaction
    liu_pfs = pfs_clean[pfs_clean["COHORT_STD"] == "Liu_2019"].copy()
    liu_pfs["a1_hi"] = (liu_pfs["Axis1_Full12_cz"] >= liu_pfs["Axis1_Full12_cz"].median()).astype(int)
    liu_pfs["a2_hi"] = (liu_pfs["Axis2_8gene_cz"] >= liu_pfs["Axis2_8gene_cz"].median()).astype(int)
    liu_pfs["d_a1_only"] = ((liu_pfs["a1_hi"] == 1) & (liu_pfs["a2_hi"] == 0)).astype(float)
    liu_pfs["d_a2_only"] = ((liu_pfs["a1_hi"] == 0) & (liu_pfs["a2_hi"] == 1)).astype(float)
    liu_pfs["d_dual"] = ((liu_pfs["a1_hi"] == 1) & (liu_pfs["a2_hi"] == 1)).astype(float)
    cph_2x2 = CoxPHFitter(penalizer=0.01)
    cph_2x2.fit(liu_pfs[["PFS_MONTHS", "PFS_EVENT", "d_a1_only", "d_a2_only", "d_dual", "z_CD8_CD3"]].dropna(), duration_col="PFS_MONTHS", event_col="PFS_EVENT")
    f2x2 = {}
    for st_lbl, mask, col_k in [
        ("Low/Low", (liu_pfs["a1_hi"] == 0) & (liu_pfs["a2_hi"] == 0), None),
        ("Axis1_High", (liu_pfs["a1_hi"] == 1) & (liu_pfs["a2_hi"] == 0), "d_a1_only"),
        ("Axis2_High", (liu_pfs["a1_hi"] == 0) & (liu_pfs["a2_hi"] == 1), "d_a2_only"),
        ("Dual_High", (liu_pfs["a1_hi"] == 1) & (liu_pfs["a2_hi"] == 1), "d_dual"),
    ]:
        g = liu_pfs[mask]
        km = KaplanMeierFitter().fit(g["PFS_MONTHS"], g["PFS_EVENT"])
        med = float(km.median_survival_time_) if np.isfinite(km.median_survival_time_) else None
        entry = {"n": int(len(g)), "events": int(g["PFS_EVENT"].sum()), "median_pfs": med}
        if col_k:
            entry.update({
                "hr": float(np.exp(cph_2x2.params_[col_k])),
                "ci_lo": float(np.exp(cph_2x2.confidence_intervals_.loc[col_k, "95% lower-bound"])),
                "ci_hi": float(np.exp(cph_2x2.confidence_intervals_.loc[col_k, "95% upper-bound"])),
                "p": float(cph_2x2.summary.loc[col_k, "p"]),
            })
        else:
            entry.update({"hr": 1.0, "ci_lo": 1.0, "ci_hi": 1.0, "p": np.nan})
        f2x2[st_lbl] = entry

    # Regimen interaction inside TCELL_HIGH audited PFS (Liu anti-PD-1 n=58 vs VanAllen anti-CTLA-4 n=20)
    reg_df = pfs_th.copy()
    reg_df["is_ctla4"] = (reg_df["COHORT_STD"] == "VanAllen_2015").astype(float)
    reg_df["inter"] = reg_df["TwoAxis_Full20_cz"] * reg_df["is_ctla4"]
    cph_reg = CoxPHFitter(penalizer=0.01)
    cph_reg.fit(reg_df[["PFS_MONTHS", "PFS_EVENT", "COHORT_STD", "TwoAxis_Full20_cz", "inter"]], duration_col="PFS_MONTHS", event_col="PFS_EVENT", strata=["COHORT_STD"])
    out["clean_pfs_regimen"] = {
        "liu_mono_all_n116_cd8adj": fit_strat_cox(liu_pfs, ["TwoAxis_Full20_cz", "z_CD8_CD3"], "PFS_MONTHS", "PFS_EVENT"),
        "liu_mono_th_n58_unadj": fit_strat_cox(pfs_th[pfs_th["COHORT_STD"] == "Liu_2019"], ["TwoAxis_Full20_cz"], "PFS_MONTHS", "PFS_EVENT"),
        "vanallen_ctla4_th_n20_unadj": fit_strat_cox(pfs_th[pfs_th["COHORT_STD"] == "VanAllen_2015"], ["TwoAxis_Full20_cz"], "PFS_MONTHS", "PFS_EVENT"),
        "ctla4_vs_pd1_th_interaction": {
            "n": int(len(reg_df)),
            "events": int(reg_df["PFS_EVENT"].sum()),
            "inter_hr": float(np.exp(cph_reg.params_["inter"])),
            "inter_ci_lo": float(np.exp(cph_reg.confidence_intervals_.loc["inter", "95% lower-bound"])),
            "inter_ci_hi": float(np.exp(cph_reg.confidence_intervals_.loc["inter", "95% upper-bound"])),
            "inter_p": float(cph_reg.summary.loc["inter", "p"]),
        },
        "factorial_2x2_liu_pfs_n116": f2x2,
    }

    # 4. Clean 12-month Uno IPCW AUC / Brier / cNRI / IDI / DCA (500 bootstrap reps!)
    out["clean_pfs_ipcw_12m_th_n78"] = ipcw_metrics_and_dca(
        pfs_th, ["z_CD274", "Ayers_GEP_18_cz", "z_CD8_CD3"], "TwoAxis_Full20_cz", "PFS_MONTHS", "PFS_EVENT", tau=12.0, n_boot=500
    )

    # 5. Clean 3-Stratum Melanoma Lineage Audit (All, Cut+Occult, Strict Skin, Occult, Confirmed Non-Cutaneous)
    lineage_rows = []
    strata_defs = [
        ("All_Melanomas", ["Cutaneous_Skin", "Unknown_Primary_Occult", "Confirmed_NonCutaneous"]),
        ("Cutaneous_Plus_UnknownPrimary", ["Cutaneous_Skin", "Unknown_Primary_Occult"]),
        ("Strict_Known_Skin_Primary", ["Cutaneous_Skin"]),
        ("Unknown_Primary_Occult_Only", ["Unknown_Primary_Occult"]),
        ("Confirmed_NonCutaneous_Only", ["Confirmed_NonCutaneous"]),
    ]
    for pop_name, d_os, d_pfs in [("All_Patients", os_all, pfs_clean), ("TCELL_HIGH", os_th, pfs_th)]:
        for s_name, allowed in strata_defs:
            sub_o = d_os[d_os["LINEAGE_3STRAT"].isin(allowed)]
            sub_p = d_pfs[d_pfs["LINEAGE_3STRAT"].isin(allowed)]
            ro_u = fit_strat_cox(sub_o, ["TwoAxis_Full20_cz"], "OS_MONTHS", "OS_EVENT")
            ro_a = fit_strat_cox(sub_o, ["TwoAxis_Full20_cz", "z_CD8_CD3"], "OS_MONTHS", "OS_EVENT")
            rp_u = fit_strat_cox(sub_p, ["TwoAxis_Full20_cz"], "PFS_MONTHS", "PFS_EVENT")
            rp_a = fit_strat_cox(sub_p, ["TwoAxis_Full20_cz", "z_CD8_CD3"], "PFS_MONTHS", "PFS_EVENT")
            lineage_rows.append({
                "section": "lineage_stratified_cox",
                "population": pop_name,
                "stratum": s_name,
                "os_n": ro_u["n"], "os_events": ro_u["events"],
                "os_unadj_hr": ro_u["hr"], "os_unadj_ci_lo": ro_u["ci_lo"], "os_unadj_ci_hi": ro_u["ci_hi"], "os_unadj_p": ro_u["p"],
                "os_cd8adj_hr": ro_a["hr"], "os_cd8adj_p": ro_a["p"],
                "clean_pfs_n": rp_u["n"], "clean_pfs_events": rp_u["events"],
                "clean_pfs_unadj_hr": rp_u["hr"], "clean_pfs_unadj_ci_lo": rp_u["ci_lo"], "clean_pfs_unadj_ci_hi": rp_u["ci_hi"], "clean_pfs_unadj_p": rp_u["p"],
                "clean_pfs_cd8adj_hr": rp_a["hr"], "clean_pfs_cd8adj_p": rp_a["p"],
            })
    out["lineage_3stratum_audit"] = lineage_rows

    # Save CSV and JSON
    pd.DataFrame(lineage_rows).to_csv(DATA / "ici_clean_pfs_and_lineage_audit.csv", index=False)
    (DATA / "figure_inputs/clean_pfs_and_revision_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print full concise summary to stdout for epistemic grounding
    print("\n=== AUDITED TWO-TRIAL PFS (Liu + VanAllen, Gide PFS excluded) ===")
    km_all = out["clean_pfs_all_n156"]["km_twoaxis"]
    km_th = out["clean_pfs_tcell_high_n78"]["km_twoaxis"]
    print(f"All n={km_all['n']} ({km_all['events']} ev): Med PFS High={km_all['median_high']:.2f} vs Low={km_all['median_low']:.2f} mo (fold={km_all['fold_ratio']:.2f}, logrank P={km_all['logrank_p']:.4g})")
    print(f"  All CD8-adj HR={out['clean_pfs_all_n156']['cox_cd8adj']['hr']:.3f} ({out['clean_pfs_all_n156']['cox_cd8adj']['ci_lo']:.2f}-{out['clean_pfs_all_n156']['cox_cd8adj']['ci_hi']:.2f}), P={out['clean_pfs_all_n156']['cox_cd8adj']['p']:.4g}")
    print(f"  All TIDE+MFP-adj HR={out['clean_pfs_all_n156']['cox_tide_mfp_adj']['hr']:.3f}, P={out['clean_pfs_all_n156']['cox_tide_mfp_adj']['p']:.4g}")
    print(f"  All 4std+Clin (n={out['clean_pfs_all_n156']['cox_4std_clin_adj']['n']}) HR={out['clean_pfs_all_n156']['cox_4std_clin_adj']['hr']:.3f}, LRT P={out['clean_pfs_all_n156']['cox_4std_clin_adj'].get('lrt_p', np.nan):.4g}")
    print(f"  All MUFA_noSCD5 HR={out['clean_pfs_all_n156']['mufa_noscd5_unadj']['hr']:.3f}, P={out['clean_pfs_all_n156']['mufa_noscd5_unadj']['p']:.4g}")

    print(f"\nTCELL_HIGH n={km_th['n']} ({km_th['events']} ev): Med PFS High={km_th['median_high']:.2f} vs Low={km_th['median_low']:.2f} mo (fold={km_th['fold_ratio']:.2f}, logrank P={km_th['logrank_p']:.4g})")
    print(f"  TH CD8-adj TwoAxis HR={out['clean_pfs_tcell_high_n78']['cox_cd8adj']['hr']:.3f}, P={out['clean_pfs_tcell_high_n78']['cox_cd8adj']['p']:.4g}, LRT P={out['clean_pfs_tcell_high_n78']['cox_cd8adj']['lrt_p']:.4g}")
    print(f"  TH CD8-adj RNA6 HR={out['clean_pfs_tcell_high_n78']['rna6_cd8adj']['hr']:.3f}, P={out['clean_pfs_tcell_high_n78']['rna6_cd8adj']['p']:.4g}, LRT P={out['clean_pfs_tcell_high_n78']['rna6_cd8adj']['lrt_p']:.4g}")
    print(f"  TH CD8-adj Axis2 HR={out['clean_pfs_tcell_high_n78']['axis2_cd8adj']['hr']:.3f}, P={out['clean_pfs_tcell_high_n78']['axis2_cd8adj']['p']:.4g}")
    print(f"  TH TIDE+MFP-adj HR={out['clean_pfs_tcell_high_n78']['cox_tide_mfp_adj']['hr']:.3f}, P={out['clean_pfs_tcell_high_n78']['cox_tide_mfp_adj']['p']:.4g}")
    print(f"  TH 4std+Clin (n={out['clean_pfs_tcell_high_n78']['cox_4std_clin_adj']['n']}) HR={out['clean_pfs_tcell_high_n78']['cox_4std_clin_adj']['hr']:.3f}, P={out['clean_pfs_tcell_high_n78']['cox_4std_clin_adj']['p']:.4g}, LRT P={out['clean_pfs_tcell_high_n78']['cox_4std_clin_adj'].get('lrt_p', np.nan):.4g}")
    print(f"  TH MUFA_noSCD5 HR={out['clean_pfs_tcell_high_n78']['mufa_noscd5_unadj']['hr']:.3f}, P={out['clean_pfs_tcell_high_n78']['mufa_noscd5_unadj']['p']:.4g}")

    print("\n=== MATCHED DENOMINATOR C-INDEX (TCELL_HIGH Audited PFS n=78 | OS All n=154 | OS Matched TMB n=115) ===")
    for m in markers:
        p78 = th_pfs_bench[m]
        o154 = th_os_bench_154[m]
        o115 = th_os_bench_115[m]
        print(f"  {m:22s} | PFS(n={p78['n']:2d}) C={p78['strat_C']:.3f} (HR={p78['hr']:.2f}, P={p78['p']:.3g}) | OS154(n={o154['n']:3d}) C={o154['strat_C']:.3f} | OS115(n={o115['n']:3d}) C={o115['strat_C']:.3f}")

    print("\n=== REGIMEN & 2x2 FACTORIAL AUDITED PFS (Liu anti-PD-1 vs VanAllen anti-CTLA-4) ===")
    r = out["clean_pfs_regimen"]
    print(f"  Liu Mono All (n=116) CD8-adj HR={r['liu_mono_all_n116_cd8adj']['hr']:.3f} ({r['liu_mono_all_n116_cd8adj']['ci_lo']:.2f}-{r['liu_mono_all_n116_cd8adj']['ci_hi']:.2f}), P={r['liu_mono_all_n116_cd8adj']['p']:.4g}")
    print(f"  Liu Mono TH (n=58) HR={r['liu_mono_th_n58_unadj']['hr']:.3f} ({r['liu_mono_th_n58_unadj']['ci_lo']:.2f}-{r['liu_mono_th_n58_unadj']['ci_hi']:.2f}), P={r['liu_mono_th_n58_unadj']['p']:.4g}")
    print(f"  VanAllen CTLA-4 TH (n=20) HR={r['vanallen_ctla4_th_n20_unadj']['hr']:.3f} ({r['vanallen_ctla4_th_n20_unadj']['ci_lo']:.2f}-{r['vanallen_ctla4_th_n20_unadj']['ci_hi']:.2f}), P={r['vanallen_ctla4_th_n20_unadj']['p']:.4g}")
    ic = r["ctla4_vs_pd1_th_interaction"]
    print(f"  CTLA-4 vs PD-1 TH PFS Interaction HR={ic['inter_hr']:.3f} ({ic['inter_ci_lo']:.2f}-{ic['inter_ci_hi']:.2f}), P={ic['inter_p']:.4g}")
    for k, v in r["factorial_2x2_liu_pfs_n116"].items():
        print(f"  Liu 2x2 {k:10s}: n={v['n']:2d} ({v['events']:2d} ev), med={v['median_pfs']}, aHR={v['hr']:.2f} ({v['ci_lo']:.2f}-{v['ci_hi']:.2f}), P={v['p']}")

    print("\n=== CLEAN 12-MONTH UNO IPCW & DCA (TCELL_HIGH n=78, 500 bootstraps) ===")
    ip = out["clean_pfs_ipcw_12m_th_n78"]
    print(f"  n={ip['n']} (cases<=12m={ip['cases_by_tau']}, ctrl>12m={ip['controls_past_tau']}, early_cens={ip['early_censored']})")
    print(f"  IPCW AUC: {ip['auc_base']:.3f} -> {ip['auc_full']:.3f} (dAUC={ip['dauc']:+.3f}, 95% CI {ip['dauc_ci'][0]:+.3f} to {ip['dauc_ci'][1]:+.3f}, boot P={ip['dauc_boot_p']:.4f})")
    print(f"  cNRI={ip['cnri']:+.3f} (95% CI {ip['cnri_ci'][0]:+.3f} to {ip['cnri_ci'][1]:+.3f}, boot P={ip['cnri_boot_p']:.4f}); IDI={ip['idi']:+.3f} (95% CI {ip['idi_ci'][0]:+.3f} to {ip['idi_ci'][1]:+.3f}, boot P={ip['idi_boot_p']:.4f})")
    for pt in ["0.20", "0.30", "0.40", "0.50", "0.60", "0.70"]:
        d = ip["dca"][pt]
        print(f"  pt={pt}: NB_base={d['nb_base']:+.3f}, NB_full={d['nb_full']:+.3f}, dNB={d['dnb']:+.3f} (95% CI {d['dnb_ci'][0]:+.3f} to {d['dnb_ci'][1]:+.3f}, boot P={d['dnb_boot_p']:.3f})")


if __name__ == "__main__":
    main()
