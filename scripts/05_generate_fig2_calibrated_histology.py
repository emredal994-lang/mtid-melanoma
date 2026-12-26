#!/usr/bin/env python3
"""Generate Figure 2: Representative Melanoma H&E Across MTID Quadrants.

5-row layout:
  1. Concordant Hot (Primary FFPE, TCGA-EB-A551-01)
  2. MITC Positive-Logit (Primary FFPE, TCGA-ER-A42H-01; extreme inter-block DNA purity=0.94 vs FFPE TIL+)
  3. MITC Negative-Logit (Cutaneous/Subcutaneous Met FFPE, TCGA-ER-A3ET-06; representative of 80.5% MITC < 0)
  4. Cryptic Hot (Primary FFPE, TCGA-EB-A4OZ-01; frozen DNAm leuk=0.524 vs FFPE TIL-)
  5. Concordant Cold (Primary FFPE, TCGA-EB-A5SF-01)

Extracts exact Aperio MPP (um/px) from SVS headers to draw calibrated 100 um patch scale bars
and 2 mm overview scale bars, and prints multi-modal RNA (STAR-TPM & RSEM), BCR pathology,
SNP-array ABSOLUTE DNA purity, and 450k DNAm leukocyte metrics on each metadata card.
"""

from __future__ import annotations

import glob
import json
import os
import re
import socket
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import requests
import tifffile
import torch

socket.setdefaulttimeout(30)

BASE_DIR = Path(__file__).resolve().parent.parent
SCRATCH = Path(os.environ.get("MTID_WORK_DIR", str(Path(__file__).resolve().parent.parent / "work")))
ASSETS = Path(os.environ.get("MTID_ASSETS_DIR", str(BASE_DIR / "assets")))
DATA_CSV = Path(os.environ.get("MTID_DATA_DIR", str(BASE_DIR / "data"))) / "tcga_skcm_exact_dx_mtid_cohort.csv"
DS_CSV = Path(os.environ.get("MTID_DATA_DIR", str(BASE_DIR / "data"))) / "figure_inputs" / "fig5_dx_dual_shield.csv"
S2_CSV = Path(os.environ.get("MTID_DATA_DIR", str(BASE_DIR / "data"))) / "figure_inputs" / "tcga_dx_pure_score2_scores.csv"
WEIGHTS_DEFAULT = Path(os.environ.get("CONCH_WEIGHTS_PATH", "./weights/conch_pytorch_model.bin"))

for p in [str(Path(__file__).resolve().parent), str(SCRATCH), os.environ.get("CONCH_REPO_DIR", "./CONCH")]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

from worker_extract_conch_mtid import (
    HTTPRangeFile,
    POS_TIL_PROMPTS,
    NEG_TIL_PROMPTS,
    TUMOR_NEST_PROMPTS,
    STROMA_PROMPTS,
    NECROSIS_PROMPTS,
    fetch_coalesced_tiles,
)

SELECTED_CASES = [
    ("Concordant Hot",       "TCGA-EB-A551_01_DX", "#1B7F6E", "Primary FFPE | Brisk H&E TIL + Active Cytolytic RNA"),
    ("MITC (Primary)",       "TCGA-ER-A42H_01_DX", "#C0392B", "Primary FFPE | Brisk H&E TIL + High Dual Shield"),
    ("MITC (Cutaneous Met)", "TCGA-ER-A3ET_06_DX", "#991B1B", "Cutaneous Met | Infiltrated H&E + DNAm Leuk 0.30"),
    ("Cryptic Hot",          "TCGA-EB-A4OZ_01_DX", "#D68910", "Primary FFPE | Sparse FFPE TIL + Active Frozen RNA"),
    ("Concordant Cold",      "TCGA-EB-A5SF_01_DX", "#34495E", "Primary FFPE | Immune-Desert H&E + Low Cytolytic RNA"),
]


def find_weights_path() -> str:
    if WEIGHTS_DEFAULT.exists():
        return str(WEIGHTS_DEFAULT)
    for mf in sorted(glob.glob(str(SCRATCH / "*manifest*.json"))):
        try:
            d = json.loads(Path(mf).read_text())
            if isinstance(d, dict) and d.get("weights_path") and os.path.exists(d["weights_path"]):
                return str(d["weights_path"])
        except Exception:
            continue
    raise FileNotFoundError("Could not locate local CONCH weights_path")


def build_text_bank(weights_path: str) -> dict:
    torch.set_num_threads(2)
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer

    model, _ = create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=weights_path, device="cpu")
    model.eval()
    tokenizer = get_tokenizer()

    def enc_txt(prompts):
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

    bank = {
        "pos_til": enc_txt(POS_TIL_PROMPTS),
        "neg_til": enc_txt(NEG_TIL_PROMPTS),
        "tumor": enc_txt(TUMOR_NEST_PROMPTS),
        "stroma": enc_txt(STROMA_PROMPTS),
        "necrosis": enc_txt(NECROSIS_PROMPTS),
    }
    del model
    return bank


def score_cached_bag(embs_t: torch.Tensor, text_bank: dict):
    e = embs_t.float()
    e = e / e.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    pos_sim = (e @ text_bank["pos_til"].T).numpy().mean(axis=1)
    neg_sim = (e @ text_bank["neg_til"].T).numpy().mean(axis=1)
    til_margin = pos_sim - neg_sim

    s_tumor = (e @ text_bank["tumor"].T).numpy().mean(axis=1)
    s_stroma = (e @ text_bank["stroma"].T).numpy().mean(axis=1)
    s_necr = (e @ text_bank["necrosis"].T).numpy().mean(axis=1)
    comp_idx = np.argmax(np.stack([s_tumor, s_stroma, s_necr], axis=1), axis=1)
    comp_labels = [["Tumor", "Stroma", "Necrosis"][i] for i in comp_idx]
    return til_margin, comp_labels


def pick_three_tiles(quad: str, til_margin: np.ndarray, comp_labels: list, coords: np.ndarray, ov_rgb: np.ndarray | None = None):
    viable = [i for i, c in enumerate(comp_labels) if c != "Necrosis"]
    if len(viable) < 3:
        viable = list(range(len(til_margin)))

    if ov_rgb is not None:
        h, w = ov_rgb.shape[:2]
        hsv = cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2HSV)
        tmask = ((hsv[..., 1] > 18) & (hsv[..., 2] < 238)).astype(np.float32)
        interior = []
        rad_x = max(8, int(0.03 * w))
        rad_y = max(8, int(0.03 * h))
        for i in viable:
            cx, cy = int(coords[i, 0] * w), int(coords[i, 1] * h)
            x0, x1 = max(0, cx - rad_x), min(w, cx + rad_x)
            y0, y1 = max(0, cy - rad_y), min(h, cy + rad_y)
            if tmask[y0:y1, x0:x1].mean() >= 0.78:
                interior.append(i)
        if len(interior) >= 3:
            viable = interior

    if "Hot" in quad and "Cryptic" not in quad:
        order = sorted(viable, key=lambda i: til_margin[i], reverse=True)
    elif "MITC" in quad:
        order = sorted(viable, key=lambda i: til_margin[i], reverse=True)
    else:
        tumor_viable = [i for i in viable if comp_labels[i] == "Tumor"]
        pool = tumor_viable if len(tumor_viable) >= 3 else viable
        order = sorted(pool, key=lambda i: til_margin[i])

    chosen = []
    for min_dist in (0.14, 0.08, 0.0):
        for i in order:
            if i in chosen:
                continue
            if all(np.linalg.norm(coords[i] - coords[j]) >= min_dist for j in chosen):
                chosen.append(i)
            if len(chosen) == 3:
                return chosen
    return chosen[:3]


def parse_mpp_from_page(base_page, base_w: int) -> float:
    """Extract base-level microns per pixel (MPP) from Aperio SVS description or TIFF tags."""
    desc = getattr(base_page, "description", "") or ""
    m = re.search(r"MPP\s*=\s*([0-9.]+)", desc, flags=re.IGNORECASE)
    if m:
        val = float(m.group(1))
        if 0.05 <= val <= 5.0:
            return val
    # Check AppMag fallback
    m2 = re.search(r"AppMag\s*=\s*([0-9.]+)", desc, flags=re.IGNORECASE)
    if m2:
        mag = float(m2.group(1))
        if mag >= 35:
            return 0.25
        if mag >= 15:
            return 0.50
    return 0.25 if base_w > 55000 else 0.50


def stream_overview_and_patches(
    file_id: str,
    file_size_bytes: int,
    target_coords: np.ndarray,
    session: requests.Session,
):
    url = f"https://api.gdc.cancer.gov/data/{file_id}"
    rf = HTTPRangeFile(url, int(file_size_bytes), session=session)

    with tifffile.TiffFile(rf) as tif:
        s0 = tif.series[0]
        levels = s0.levels if hasattr(s0, "levels") and len(s0.levels) > 0 else [s0]
        base_page = levels[0].pages[0]
        base_h, base_w = int(base_page.imagelength), int(base_page.imagewidth)
        base_mpp = parse_mpp_from_page(base_page, base_w)

        ov_candidates = []
        for pg in tif.pages:
            try:
                pw, ph = int(pg.imagewidth), int(pg.imagelength)
                if 200 <= max(pw, ph) <= 4500 and getattr(pg, "samplesperpixel", 3) >= 3:
                    base_ar = base_w / max(base_h, 1)
                    pg_ar = pw / max(ph, 1)
                    ar_err = abs(np.log(max(pg_ar, 1e-4) / max(base_ar, 1e-4)))
                    if ar_err < 0.25:
                        ov_candidates.append((abs(max(pw, ph) - 1024), pw, ph, pg))
            except Exception:
                continue
        ov_page = sorted(ov_candidates, key=lambda x: x[0])[0][3] if ov_candidates else levels[-1].pages[0]
        ov_rgb = ov_page.asarray()
        if ov_rgb.ndim == 2:
            ov_rgb = np.stack([ov_rgb] * 3, axis=-1)
        elif ov_rgb.shape[-1] == 4:
            ov_rgb = ov_rgb[..., :3]
        if max(ov_rgb.shape[:2]) > 1000:
            sc = 1000.0 / max(ov_rgb.shape[:2])
            ov_rgb = cv2.resize(ov_rgb, (int(ov_rgb.shape[1] * sc), int(ov_rgb.shape[0] * sc)), interpolation=cv2.INTER_AREA)

        work_page = base_page
        if base_w > 55000 and len(levels) > 1:
            p1 = levels[1].pages[0]
            if p1.is_tiled and int(p1.imagewidth) >= 8000:
                work_page = p1
        if not work_page.is_tiled:
            work_page = base_page

        wh, ww = int(work_page.imagelength), int(work_page.imagewidth)
        tw, th = int(work_page.tilewidth), int(work_page.tilelength)
        nx = (ww + tw - 1) // tw
        ny = (wh + th - 1) // th
        offsets = work_page.dataoffsets
        bytecounts = work_page.databytecounts
        jpegtables = work_page.jpegtables

        # Exact um/px on rendered 448x448 patch and on overview
        work_mpp = base_mpp * (base_w / max(ww, 1))
        patch_um_per_px = work_mpp * ((tw * 2) / 448.0)
        ov_um_per_px = base_mpp * (base_w / max(ov_rgb.shape[1], 1))

        tile_specs = []
        block_map = []
        seen_tidx = set()
        for cx, cy in target_coords:
            tx0 = int(np.clip(round(float(cx) * nx), 0, nx - 1))
            ty0 = int(np.clip(round(float(cy) * ny), 0, ny - 1))
            tx_start = min(max(0, tx0), max(0, nx - 2))
            ty_start = min(max(0, ty0), max(0, ny - 2))
            coords_2x2 = [(tx_start + dx, ty_start + dy) for dy in (0, 1) for dx in (0, 1)]
            block_map.append((tx_start, ty_start, coords_2x2))
            for tx, ty in coords_2x2:
                if 0 <= tx < nx and 0 <= ty < ny:
                    tidx = ty * nx + tx
                    if tidx not in seen_tidx and tidx < len(offsets) and int(offsets[tidx]) > 0 and int(bytecounts[tidx]) > 0:
                        seen_tidx.add(tidx)
                        tile_specs.append((tidx, tx, ty, int(offsets[tidx]), int(bytecounts[tidx])))

        raw_map = fetch_coalesced_tiles(rf, tile_specs)

        patches = []
        for tx_start, ty_start, coords_2x2 in block_map:
            canvas = np.full((th * 2, tw * 2, 3), 245, dtype=np.uint8)
            for dx_idx, (tx, ty) in enumerate(coords_2x2):
                dy = dx_idx // 2
                dx = dx_idx % 2
                tidx = ty * nx + tx
                raw = raw_map.get(tidx)
                if not raw:
                    continue
                arr, _, _ = work_page.decode(raw, tidx, jpegtables=jpegtables)
                arr = np.squeeze(arr)[..., :3].astype(np.uint8)
                h_use = min(th, arr.shape[0])
                w_use = min(tw, arr.shape[1])
                canvas[dy * th : dy * th + h_use, dx * tw : dx * tw + w_use] = arr[:h_use, :w_use]
            patch_sq = cv2.resize(canvas, (448, 448), interpolation=cv2.INTER_AREA)
            patches.append(patch_sq)

        meta = {
            "base_w": base_w,
            "base_h": base_h,
            "work_w": ww,
            "work_h": wh,
            "tw": tw,
            "th": th,
            "base_mpp": round(base_mpp, 4),
            "work_mpp": round(work_mpp, 4),
            "patch_um_per_px": round(patch_um_per_px, 4),
            "ov_um_per_px": round(ov_um_per_px, 2),
            "mb_fetched": round(rf.bytes_fetched / 1e6, 2),
        }
        return ov_rgb, patches, meta


def crop_overview_to_tissue(ov_rgb: np.ndarray, coords: np.ndarray):
    h, w = ov_rgb.shape[:2]
    hsv = cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2HSV)
    mask = (hsv[..., 1] > 15) & (hsv[..., 2] < 240)
    ys, xs = np.where(mask)
    if len(xs) < 100:
        return ov_rgb, coords[:, 0] * w, coords[:, 1] * h
    pad_x = int(0.06 * w)
    pad_y = int(0.06 * h)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(w, int(xs.max()) + pad_x)
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(h, int(ys.max()) + pad_y)
    cropped = ov_rgb[y0:y1, x0:x1]
    px = coords[:, 0] * w - x0
    py = coords[:, 1] * h - y0
    return cropped, px, py


def draw_scale_bar(ax, img_w: int, img_h: int, um_per_px: float, bar_um: float, label: str):
    bar_px = bar_um / max(um_per_px, 1e-6)
    bar_px = min(bar_px, img_w * 0.42)
    margin_x = img_w * 0.04
    margin_y = img_h * 0.055
    x1 = img_w - margin_x
    x0 = x1 - bar_px
    y_bar = img_h - margin_y
    box_h = max(14, img_h * 0.095)
    ax.add_patch(
        Rectangle(
            (x0 - img_w * 0.025, y_bar - box_h * 0.72),
            bar_px + img_w * 0.05,
            box_h,
            facecolor="white",
            alpha=0.84,
            edgecolor="#111827",
            linewidth=0.5,
            zorder=8,
        )
    )
    ax.plot([x0, x1], [y_bar, y_bar], color="#111827", lw=2.4, solid_capstyle="butt", zorder=9)
    ax.text(
        (x0 + x1) / 2.0,
        y_bar - img_h * 0.018,
        label,
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color="#111827",
        zorder=10,
    )


def safe_val(row, candidates, fmt="{:.2f}", default="N/A"):
    for c in candidates:
        if c in row.index and pd.notna(row[c]):
            v = row[c]
            try:
                return fmt.format(float(v))
            except Exception:
                return str(v)
    return default


def main() -> None:
    import pickle
    t0 = time.time()
    cache_path = SCRATCH / "fig4_panel_cache.pkl"
    dx_raw = pd.read_csv(DATA_CSV)
    if DS_CSV.exists():
        ds_df = pd.read_csv(DS_CSV)
        dx_raw = dx_raw.merge(
            ds_df[[c for c in ds_df.columns if c not in dx_raw.columns or c == "sample_id"]],
            on="sample_id",
            how="left",
        )
    if S2_CSV.exists():
        s2_df = pd.read_csv(S2_CSV)
        dx_raw = dx_raw.merge(
            s2_df[[c for c in s2_df.columns if c not in dx_raw.columns or c == "piece_id"]],
            on="piece_id",
            how="left",
        )
    dx = dx_raw.set_index("piece_id")

    if cache_path.exists():
        print(f"Loading cached panel imagery from {cache_path}")
        with open(cache_path, "rb") as f:
            panel_data = pickle.load(f)
        for item, (quad, piece_id, accent, subtitle_note) in zip(panel_data, SELECTED_CASES):
            item["row"] = dx.loc[piece_id]
            item["quad"] = quad
            item["accent"] = accent
            item["subtitle_note"] = subtitle_note
    else:
        weights_path = find_weights_path()
        print(f"Using CONCH weights: {weights_path}")
        text_bank = build_text_bank(weights_path)
        bags = torch.load(SCRATCH / "dx_bags_accum.pt", map_location="cpu", weights_only=False)

        sess = requests.Session()
        sess.headers.update({"User-Agent": "mtid-histology/2.0"})

        panel_data = []
        for quad, piece_id, accent, subtitle_note in SELECTED_CASES:
            row = dx.loc[piece_id]
            bag = bags[piece_id]
            embs = bag["embeddings"]
            coords = bag["coords"].numpy()
            til_margin, comp_labels = score_cached_bag(embs, text_bank)

            url = f"https://api.gdc.cancer.gov/data/{row['file_id']}"
            rf_ov = HTTPRangeFile(url, int(row["file_size_bytes"]), session=sess)
            with tifffile.TiffFile(rf_ov) as tif:
                s0 = tif.series[0]
                levels = s0.levels if hasattr(s0, "levels") and len(s0.levels) > 0 else [s0]
                base_page = levels[0].pages[0]
                base_h, base_w = int(base_page.imagelength), int(base_page.imagewidth)
                ov_cands = []
                for pg in tif.pages:
                    try:
                        pw, ph = int(pg.imagewidth), int(pg.imagelength)
                        if 200 <= max(pw, ph) <= 4500 and getattr(pg, "samplesperpixel", 3) >= 3:
                            ar_err = abs(np.log(max(pw / max(ph, 1), 1e-4) / max(base_w / max(base_h, 1), 1e-4)))
                            if ar_err < 0.25:
                                ov_cands.append((abs(max(pw, ph) - 1024), pw, ph, pg))
                    except Exception:
                        continue
                ov_pg = sorted(ov_cands, key=lambda x: x[0])[0][3] if ov_cands else levels[-1].pages[0]
                ov_pre = ov_pg.asarray()
                if ov_pre.ndim == 2:
                    ov_pre = np.stack([ov_pre] * 3, axis=-1)
                elif ov_pre.shape[-1] == 4:
                    ov_pre = ov_pre[..., :3]
                if max(ov_pre.shape[:2]) > 1000:
                    sc = 1000.0 / max(ov_pre.shape[:2])
                    ov_pre = cv2.resize(ov_pre, (int(ov_pre.shape[1] * sc), int(ov_pre.shape[0] * sc)), interpolation=cv2.INTER_AREA)

            chosen_idx = pick_three_tiles(quad, til_margin, comp_labels, coords, ov_rgb=ov_pre)
            target_coords = coords[chosen_idx]

            ov_rgb, patches, meta = stream_overview_and_patches(
                row["file_id"], int(row["file_size_bytes"]), target_coords, sess
            )
            print(
                f"[{quad}] {row['sample_id']} | base_mpp={meta['base_mpp']} work_mpp={meta['work_mpp']} "
                f"patch_um_px={meta['patch_um_per_px']} | fetched={meta['mb_fetched']} MB"
            )
            panel_data.append(
                {
                    "quad": quad,
                    "accent": accent,
                    "subtitle_note": subtitle_note,
                    "row": row,
                    "coords": coords,
                    "til_margin": til_margin,
                    "comp_labels": comp_labels,
                    "chosen_idx": chosen_idx,
                    "ov_rgb": ov_rgb,
                    "patches": patches,
                    "meta": meta,
                }
            )
        with open(cache_path, "wb") as f:
            pickle.dump(panel_data, f)
        print(f"Cached panel imagery to {cache_path}")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.titlesize": 9.5,
            "axes.edgecolor": "#CCCCCC",
        }
    )

    fig = plt.figure(figsize=(16.0, 17.5), dpi=220, facecolor="white")
    fig.suptitle(
        "Representative Melanoma H&E Across Immune Quadrants",
        fontsize=13.5,
        fontweight="bold",
        y=0.986,
        color="#111827",
    )

    outer = gridspec.GridSpec(
        5,
        5,
        figure=fig,
        width_ratios=[1.32, 1.40, 1.0, 1.0, 1.0],
        height_ratios=[1, 1, 1, 1, 1],
        left=0.015,
        right=0.988,
        top=0.945,
        bottom=0.072,
        wspace=0.07,
        hspace=0.19,
    )

    vmin, vmax = -0.20, 0.16
    cmap = plt.get_cmap("RdYlBu_r")
    last_sc = None

    col_headers = [
        "Immune State & Clinical Summary",
        "H&E Whole-Slide Overview (K=32 Tiles)",
        "~20x Field 1 (100 µm bar)",
        "~20x Field 2 (100 µm bar)",
        "~20x Field 3 (100 µm bar)",
    ]

    for r_idx, item in enumerate(panel_data):
        quad = item["quad"]
        accent = item["accent"]
        subtitle_note = item["subtitle_note"]
        row = item["row"]
        coords = item["coords"]
        til_margin = item["til_margin"]
        comp_labels = item["comp_labels"]
        chosen_idx = item["chosen_idx"]
        ov_rgb = item["ov_rgb"]
        patches = item["patches"]
        meta = item["meta"]

        # Col 0: Metadata card
        ax_meta = fig.add_subplot(outer[r_idx, 0])
        ax_meta.set_xlim(0, 1)
        ax_meta.set_ylim(0, 1)
        ax_meta.axis("off")
        if r_idx == 0:
            ax_meta.set_title(col_headers[0], fontsize=9.8, fontweight="bold", pad=8, color="#1F2937")

        ax_meta.add_patch(Rectangle((0.01, 0.02), 0.98, 0.96, facecolor="#F9FAFB", edgecolor="#D1D5DB", linewidth=1.0))
        ax_meta.add_patch(Rectangle((0.01, 0.02), 0.038, 0.96, facecolor=accent, edgecolor="none"))

        os_lbl = "Deceased" if int(row["OS_EVENT"]) == 1 else "Living"
        ax_meta.text(0.08, 0.92, quad, fontsize=10.6, fontweight="bold", color=accent, va="top")
        ax_meta.text(0.08, 0.81, f"{row['sample_id']}", fontsize=8.8, fontweight="bold", color="#111827", va="top")
        ax_meta.text(0.08, 0.725, subtitle_note, fontsize=6.9, style="italic", color="#475569", va="top")

        bcr_lym = safe_val(row, ["BCR_percent_lymphocyte_infiltration", "BCR_PCT_LYMPHOCYTE_INFILTRATION"], "{:.0f}%")
        bcr_tum = safe_val(row, ["BCR_percent_tumor_nuclei", "BCR_PCT_TUMOR_NUCLEI"], "{:.0f}%")
        dna_pur = safe_val(row, ["ABSOLUTE_PURITY"], "{:.2f}")
        dnam_lk = safe_val(row, ["DNAM_LEUK_FRAC"], "{:.3f}")
        s_star  = safe_val(row, ["S_CYT_STAR"], "{:.2f}")
        two_ax  = safe_val(row, ["PureS2_TwoAxis_Integrated"], "{:+.2f}")
        d_shld  = safe_val(row, ["DualShield_Polarity_17g"], "{:+.2f}")
        bres_raw = row["BRESLOW_MM"] if "BRESLOW_MM" in row.index and pd.notna(row["BRESLOW_MM"]) else np.nan
        bres    = f"{float(bres_raw):.2f}".rstrip("0").rstrip(".") + " mm" if pd.notna(bres_raw) else "N/A"
        clark   = safe_val(row, ["FH_CLARK_LEVEL_AT_DIAGNOSIS", "CLARK_LEVEL"], "{}")
        stage_r = safe_val(row, ["AJCC_PATHOLOGIC_TUMOR_STAGE", "AJCC_STAGE"], "{}")
        stage   = stage_r.replace("STAGE ", "Stg ").replace("Stage ", "Stg ")
        clk_txt = f"Clk {clark}" if clark != "N/A" else "Clk N/A"

        metrics_lines = [
            f"S_TIL_HE : {row['S_TIL_HE']:+.4f} (med -0.063)",
            f"S_CYT    : {row['S_CYT']:.2f} RSEM | {s_star} STAR",
            f"DNA Pur  : {dna_pur} | DNAm leuk {dnam_lk}",
            f"2-Axis Z : {two_ax} | Shield Z {d_shld}",
            f"Path     : {stage} | {bres} | {clk_txt}",
            f"OS       : {row['OS_MONTHS']:.1f} mo ({os_lbl})",
        ]
        ax_meta.text(
            0.075,
            0.625,
            "\n".join(metrics_lines),
            fontsize=6.95,
            family="DejaVu Sans Mono",
            color="#1F2937",
            va="top",
            linespacing=1.44,
        )

        # Col 1: Overview + K=32 scored tiles + 2 mm scale bar
        ax_ov = fig.add_subplot(outer[r_idx, 1])
        ov_crop, px, py = crop_overview_to_tissue(ov_rgb, coords)
        ax_ov.imshow(ov_crop, rasterized=True)
        last_sc = ax_ov.scatter(
            px, py, c=til_margin, cmap=cmap, vmin=vmin, vmax=vmax,
            s=28, edgecolors="black", linewidths=0.45, alpha=0.92, zorder=3
        )
        for k_num, tidx_k in enumerate(chosen_idx, start=1):
            ax_ov.scatter([px[tidx_k]], [py[tidx_k]], s=125, facecolors="none", edgecolors="#111827", linewidths=1.7, zorder=5)
            ax_ov.text(
                px[tidx_k] + max(ov_crop.shape[1] * 0.025, 6),
                py[tidx_k] - max(ov_crop.shape[0] * 0.025, 6),
                str(k_num),
                fontsize=8.0, fontweight="bold", color="white",
                bbox=dict(boxstyle="circle,pad=0.16", facecolor=accent, edgecolor="white", linewidth=0.8),
                zorder=6,
            )
        draw_scale_bar(ax_ov, ov_crop.shape[1], ov_crop.shape[0], meta["ov_um_per_px"], 2000.0, "2 mm")
        ax_ov.set_xticks([])
        ax_ov.set_yticks([])
        for sp in ax_ov.spines.values():
            sp.set_edgecolor(accent)
            sp.set_linewidth(1.4)
        if r_idx == 0:
            ax_ov.set_title(col_headers[1], fontsize=9.8, fontweight="bold", pad=8, color="#1F2937")

        # Cols 2-4: Real ~20x H&E patches with exact 100 um scale bar
        for p_idx in range(3):
            ax_p = fig.add_subplot(outer[r_idx, 2 + p_idx])
            ax_p.imshow(patches[p_idx], rasterized=True)
            tidx_k = chosen_idx[p_idx]
            tm = til_margin[tidx_k]
            comp = comp_labels[tidx_k]
            badge_txt = f"#{p_idx+1} | TIL {tm:+.3f} | {comp}"
            ax_p.text(
                0.03, 0.96, badge_txt, transform=ax_p.transAxes,
                fontsize=7.4, fontweight="bold", color="white", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#111827", alpha=0.82, edgecolor="none"),
            )
            draw_scale_bar(ax_p, 448, 448, meta["patch_um_per_px"], 100.0, "100 µm")
            ax_p.set_xticks([])
            ax_p.set_yticks([])
            for sp in ax_p.spines.values():
                sp.set_edgecolor("#9CA3AF")
                sp.set_linewidth(0.9)
            if r_idx == 0:
                ax_p.set_title(col_headers[2 + p_idx], fontsize=9.8, fontweight="bold", pad=8, color="#1F2937")

    cax = fig.add_axes([0.28, 0.035, 0.44, 0.013])
    cb = fig.colorbar(last_sc, cax=cax, orientation="horizontal")
    cb.set_label("Per-Tile Fixed-Weight CONCH Lymphocyte Score (Negative = Low TIL, Positive = Dense TIL)", fontsize=8.8, fontweight="bold", labelpad=5)
    cb.ax.tick_params(labelsize=8.2)

    out_png = ASSETS / "fig2_representative_conch_histology.png"
    out_svg = ASSETS / "fig2_representative_conch_histology.svg"
    fig.savefig(out_png, dpi=220, facecolor="white")
    fig.savefig(out_svg, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png} ({out_png.stat().st_size:,d} bytes) and {out_svg} ({out_svg.stat().st_size:,d} bytes) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
