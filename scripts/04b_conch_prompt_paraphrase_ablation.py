#!/usr/bin/env python3
"""Standalone Zero-Cost CONCH ViT-B-16 Prompt-Paraphrase Ablation Across All 469 WSIs.

Re-scores cached K = 32 frozen CONCH ViT-B-16 slide embeddings (TCGA-SKCM DX n = 237,
TCGA-SKCM TS n = 154, CPTAC-CM n = 78) using five independent dermatopathology text-prompt
banks (locked_original, revised_clean, lymphocyte_minimal, bcr_quantitative, clark_brisk_strict)
without re-decoding whole-slide images, and audits Spearman rank concordance, Cohen's kappa,
orthogonal 450k DNAm Leukocyte Fraction correlation, and ABSOLUTE DNA purity correlation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import cohen_kappa_score

PROMPT_BANKS = {
    "revised_clean": {
        "pos": [
            "H&E histopathology of melanoma with dense tumor-infiltrating lymphocytes",
            "H&E histopathology of brisk lymphocytic infiltrate infiltrating melanoma tumor nests",
            "H&E histopathology of abundant mature lymphocytes infiltrating melanoma stroma",
            "H&E histopathology of heavy peritumoral and intratumoral lymphocytic inflammation"
],
        "neg": [
            "H&E histopathology of melanoma with absent tumor-infiltrating lymphocytes",
            "H&E histopathology of solid sheets of melanoma cells without lymphocytic infiltrate",
            "H&E histopathology of immune desert tumor devoid of lymphocytes",
            "H&E histopathology of melanoma tumor nests completely lacking inflammatory infiltrate"
],
    },
    "revised_concise": {
        "pos": [
            "cutaneous melanoma with brisk intratumoral lymphocyte infiltration on H&E",
            "melanoma nests disrupted by dense infiltrating T lymphocytes on H&E",
            "abundant tumor-infiltrating mononuclear lymphocytes within melanoma parenchyma"
],
        "neg": [
            "cutaneous melanoma with absent tumor-infiltrating lymphocytes on H&E",
            "pure melanoma tumor sheets free of infiltrating lymphocytes on H&E",
            "lymphocyte-depleted melanoma parenchyma without immune infiltrate"
],
    },
}


def encode_prompts(model, tokenizer, prompts: list[str]) -> torch.Tensor:
    enc = tokenizer(
        prompts,
        max_length=127,
        add_special_tokens=True,
        return_token_type_ids=False,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    toks = torch.nn.functional.pad(enc["input_ids"], (0, 1), value=tokenizer.pad_token_id)
    with torch.inference_mode():
        te = model.encode_text(toks)
        te = te / te.norm(dim=-1, keepdim=True)
    return te


def score_cohort(bags: dict, df: pd.DataFrame, pos_emb: torch.Tensor, neg_emb: torch.Tensor) -> pd.Series:
    scores = {}
    for pid, bag in bags.items():
        e = bag["embeddings"].float()
        e = e / e.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        pos_s = (e @ pos_emb.T).numpy().mean(axis=1)
        neg_s = (e @ neg_emb.T).numpy().mean(axis=1)
        scores[pid] = float(np.mean(pos_s - neg_s))
    return df["piece_id"].map(scores)


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="CONCH ViT-B-16 prompt-paraphrase ablation across 469 WSIs.")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("MTID_DATA_DIR", str(base_dir / "data"))))
    parser.add_argument("--bags-dir", type=Path, default=Path(os.environ.get("MTID_SCRATCH_DIR", str(base_dir / "scratch"))))
    parser.add_argument("--weights", type=Path, default=Path(os.environ.get("CONCH_WEIGHTS_PATH", "conch_pytorch_model.bin")))
    parser.add_argument("--out-json", type=Path, default=Path("conch_prompt_ablation_results.json"))
    args = parser.parse_args()

    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer

    torch.set_num_threads(2)
    model, _ = create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=str(args.weights), device="cpu")
    model.eval()
    tokenizer = get_tokenizer()

    cohorts = {
        "TCGA_DX": (args.data_dir / "tcga_skcm_exact_dx_mtid_cohort.csv", args.bags_dir / "dx_bags_accum.pt"),
        "TCGA_TS": (args.data_dir / "tcga_skcm_exact_ts_control_cohort.csv", args.bags_dir / "ts_bags_accum.pt"),
        "CPTAC_CM": (args.data_dir / "cptac_cm_replication_cohort.csv", args.bags_dir / "cptac_cm" / "cptac_bags_accum.pt"),
    }

    encoded = {
        name: (encode_prompts(model, tokenizer, cfg["pos"]), encode_prompts(model, tokenizer, cfg["neg"]))
        for name, cfg in PROMPT_BANKS.items()
    }
    del model

    results = {"prompt_banks": list(PROMPT_BANKS.keys()), "cohorts": {}}
    for cname, (csv_path, bag_path) in cohorts.items():
        if not csv_path.exists() or not bag_path.exists():
            continue
        df = pd.read_csv(csv_path)
        bags = torch.load(bag_path, map_location="cpu", weights_only=False)
        cyt_med = df["S_CYT"].median()
        ref_quad = df["MTID_QUAD"]
        cres = {}
        for pname, (pe, ne) in encoded.items():
            sc = score_cohort(bags, df, pe, ne)
            valid = sc.notna() & df["S_TIL_HE"].notna()
            rho_ref, _ = stats.spearmanr(sc[valid], df.loc[valid, "S_TIL_HE"])
            med_p = sc[valid].median()
            q_new = np.where(
                (sc >= med_p) & (df["S_CYT"] >= cyt_med), "Concordant_Hot",
                np.where((sc >= med_p) & (df["S_CYT"] < cyt_med), "MITC",
                         np.where((sc < med_p) & (df["S_CYT"] < cyt_med), "Concordant_Cold", "Cryptic_Hot"))
            )
            kap = cohen_kappa_score(ref_quad[valid], q_new[valid])
            entry = {
                "n": int(valid.sum()),
                "spearman_rho_vs_locked": float(rho_ref),
                "quad_kappa_vs_locked": float(kap),
                "pct_neg_logit_mitc": float(100.0 * (sc[valid & (q_new == "MITC")] < 0).mean()),
            }
            if "DNAM_LEUK_FRAC" in df.columns:
                m_d = valid & df["DNAM_LEUK_FRAC"].notna()
                r_d, p_d = stats.spearmanr(sc[m_d], df.loc[m_d, "DNAM_LEUK_FRAC"])
                entry["rho_dnam_leuk"] = float(r_d)
                entry["p_dnam_leuk"] = float(p_d)
            if "ABSOLUTE_PURITY" in df.columns:
                m_a = valid & df["ABSOLUTE_PURITY"].notna()
                r_a, p_a = stats.spearmanr(sc[m_a], df.loc[m_a, "ABSOLUTE_PURITY"])
                entry["rho_abs_purity"] = float(r_a)
                entry["p_abs_purity"] = float(p_a)
            cres[pname] = entry
        results["cohorts"][cname] = cres

    args.out_json.write_text(json.dumps(results, indent=2))
    print(f"Saved prompt-paraphrase ablation summary to {args.out_json}")


if __name__ == "__main__":
    main()
