#!/usr/bin/env python3
"""Stage 4B Parallel Worker for CPTAC-CM Locked External Replication (NCI IDC DICOM SM).
Uses chunked HTTP Range downloads (<=16 MB/request) from https://idc-open-data.s3.amazonaws.com/,
assembles the overview tissue mask, selectively decodes <=96 candidate foreground tissue tiles
from the working DICOM pyramid level (supporting TILED_FULL, TILED_SPARSE, JPEG, JPEG2000,
and uncompressed Explicit VR Little Endian), applies K=32 spatial KMeans stratification,
and scores with the EXACT locked zero-shot CONCH ViT-B-16 prompts and formulas from TCGA-SKCM.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import socket
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pydicom
from pydicom.encaps import generate_frames
import requests
import torch
from PIL import Image
from sklearn.cluster import KMeans

socket.setdefaulttimeout(30)

# EXACT LOCKED zero-shot dermatopathology prompts (identical to TCGA-SKCM discovery; zero tuning)
POS_TIL_PROMPTS = [
    "H&E histopathology of melanoma with dense tumor-infiltrating lymphocytes",
    "H&E histopathology of brisk lymphocytic infiltrate surrounding melanoma cells",
    "H&E histopathology of abundant small dark round lymphocytes infiltrating tumor stroma",
    "H&E histopathology of heavy peritumoral and intratumoral lymphocytic inflammation",
]

NEG_TIL_PROMPTS = [
    "H&E histopathology of melanoma with absent tumor-infiltrating lymphocytes",
    "H&E histopathology of solid sheets of melanoma cells without lymphocytic infiltrate",
    "H&E histopathology of immune desert tumor devoid of lymphocytes",
    "H&E histopathology of non-brisk melanoma tumor nests lacking inflammatory cells",
]

TUMOR_NEST_PROMPTS = [
    "H&E histopathology of solid melanoma tumor cells and nests",
    "H&E histopathology of atypical epithelioid or spindled melanoma tumor parenchyma",
]

STROMA_PROMPTS = [
    "H&E histopathology of fibrous collagenous dermis and peritumoral tumor stroma",
    "H&E histopathology of desmoplastic fibrovascular connective tissue stroma",
]

NECROSIS_PROMPTS = [
    "H&E histopathology of necrotic tumor tissue with cellular debris and hemorrhage",
]


def download_s3_chunked(
    key: str,
    total_bytes: int,
    dst_path: Path,
    session: requests.Session,
    chunk_size: int = 16 * 1024 * 1024,
) -> float:
    """Download an IDC S3 DICOM object in <=16 MB HTTP Range chunks to avoid HTTP 413."""
    url = f"https://idc-open-data.s3.amazonaws.com/{key}"
    t0 = time.time()
    with open(dst_path, "wb") as fp:
        offset = 0
        while offset < total_bytes:
            end = min(total_bytes - 1, offset + chunk_size - 1)
            exp_len = end - offset + 1
            ok = False
            for attempt in range(6):
                try:
                    r = session.get(
                        url,
                        headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"},
                        timeout=40,
                    )
                    if r.status_code in (200, 206) and len(r.content) == exp_len:
                        fp.write(r.content)
                        ok = True
                        break
                except Exception:
                    pass
                time.sleep(min(12.0, 0.6 * (1.6 ** attempt)) + float(np.random.uniform(0.1, 0.5)))
            if not ok:
                raise RuntimeError(f"Chunked S3 download failed {key} bytes={offset}-{end}")
            offset = end + 1
    return time.time() - t0


def decode_frame_rgb(frame_bytes: bytes, tsuid: str, rows: int, cols: int, spp: int = 3) -> np.ndarray:
    """Decode a single DICOM SM frame (encapsulated JPEG/JPEG2000 or uncompressed RGB)."""
    if tsuid in ("1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2"):
        arr = np.frombuffer(frame_bytes, dtype=np.uint8)
        if spp == 3:
            return arr.reshape((rows, cols, 3))
        arr2 = arr.reshape((rows, cols))
        return np.stack([arr2] * 3, axis=-1)
    # Encapsulated JPEG / JPEG2000
    try:
        im = Image.open(io.BytesIO(frame_bytes)).convert("RGB")
        return np.asarray(im, dtype=np.uint8)
    except Exception:
        import imagecodecs
        arr = imagecodecs.imread(frame_bytes)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.shape[-1] == 4:
            arr = arr[..., :3]
        return arr.astype(np.uint8)


def get_frame_grid_positions(ds: pydicom.Dataset) -> Tuple[int, int, int, int, int, int, List[Tuple[int, int, int]]]:
    """Return (ww, wh, tw, th, nx, ny, list of (frame_idx, tx, ty))."""
    ww = int(getattr(ds, "TotalPixelMatrixColumns", 0) or ds.Columns)
    wh = int(getattr(ds, "TotalPixelMatrixRows", 0) or ds.Rows)
    tw = int(ds.Columns)
    th = int(ds.Rows)
    n_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    nx = (ww + tw - 1) // tw
    ny = (wh + th - 1) // th

    dim_org = str(getattr(ds, "DimensionOrganizationType", "")).upper()
    positions: List[Tuple[int, int, int]] = []
    if dim_org != "TILED_FULL" and hasattr(ds, "PerFrameFunctionalGroupsSequence") and len(ds.PerFrameFunctionalGroupsSequence) == n_frames:
        ok_pffg = True
        for i, item in enumerate(ds.PerFrameFunctionalGroupsSequence):
            pps = getattr(item, "PlanePositionSlideSequence", None)
            if pps and len(pps) > 0:
                cpos = int(getattr(pps[0], "ColumnPositionInTotalImagePixelMatrix", 1))
                rpos = int(getattr(pps[0], "RowPositionInTotalImagePixelMatrix", 1))
                tx = max(0, (cpos - 1) // tw)
                ty = max(0, (rpos - 1) // th)
                positions.append((i, tx, ty))
            else:
                ok_pffg = False
                break
        if ok_pffg and len(positions) == n_frames:
            return ww, wh, tw, th, nx, ny, positions

    # Row-major TILED_FULL default
    positions = []
    for i in range(n_frames):
        ty = i // nx
        tx = i % nx
        positions.append((i, tx, ty))
    return ww, wh, tw, th, nx, ny, positions


def assemble_dicom_overview_rgb(dcm_path: Path) -> np.ndarray:
    """Reconstruct RGB overview canvas from a low-res DICOM SM VOLUME instance."""
    ds = pydicom.dcmread(str(dcm_path))
    tsuid = str(ds.file_meta.TransferSyntaxUID)
    ww, wh, tw, th, nx, ny, positions = get_frame_grid_positions(ds)
    n_frames = len(positions)
    spp = int(getattr(ds, "SamplesPerPixel", 3))

    canvas = np.full((ny * th, nx * tw, 3), 255, dtype=np.uint8)
    is_encap = tsuid not in ("1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2")
    if is_encap:
        frames_iter = generate_frames(ds.PixelData, number_of_frames=n_frames)
        for (i, tx, ty), fbytes in zip(positions, frames_iter):
            arr = decode_frame_rgb(fbytes, tsuid, th, tw, spp)
            y0, x0 = ty * th, tx * tw
            h_use = min(arr.shape[0], canvas.shape[0] - y0)
            w_use = min(arr.shape[1], canvas.shape[1] - x0)
            if h_use > 0 and w_use > 0:
                canvas[y0 : y0 + h_use, x0 : x0 + w_use] = arr[:h_use, :w_use]
    else:
        raw = ds.PixelData
        frame_len = th * tw * spp
        for i, tx, ty in positions:
            fbytes = raw[i * frame_len : (i + 1) * frame_len]
            if len(fbytes) < frame_len:
                continue
            arr = decode_frame_rgb(fbytes, tsuid, th, tw, spp)
            y0, x0 = ty * th, tx * tw
            canvas[y0 : y0 + th, x0 : x0 + tw] = arr
    ov_rgb = canvas[:wh, :ww]
    if max(ov_rgb.shape[:2]) > 1400:
        scale = 1400.0 / max(ov_rgb.shape[:2])
        ov_rgb = cv2.resize(ov_rgb, (int(ov_rgb.shape[1] * scale), int(ov_rgb.shape[0] * scale)))
    return ov_rgb


def extract_qc_tiles_dicom(
    piece: Dict,
    session: requests.Session,
    k_tiles: int = 32,
    max_candidates: int = 96,
) -> Tuple[List[Image.Image], np.ndarray, Dict]:
    with tempfile.TemporaryDirectory(prefix="cptac_dcm_") as tmpdir:
        tmp = Path(tmpdir)
        ov_path = tmp / "ov.dcm"
        work_path = tmp / "work.dcm"

        dl_ov_sec = download_s3_chunked(piece["ov_key"], int(piece["ov_size_bytes"]), ov_path, session)
        ov_rgb = assemble_dicom_overview_rgb(ov_path)
        ov_path.unlink(missing_ok=True)

        ov_h, ov_w = ov_rgb.shape[:2]
        hsv = cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2LAB)
        # IDENTICAL tissue mask thresholds to TCGA-SKCM worker
        tissue_mask = (hsv[..., 1] > 18) & (hsv[..., 2] < 238) & (lab[..., 0] < 232) & (hsv[..., 2] > 35)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tissue_mask = cv2.morphologyEx(tissue_mask.astype(np.uint8), cv2.MORPH_OPEN, k3)
        tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_CLOSE, k3)
        tissue_cov = float(tissue_mask.mean())
        del ov_rgb, hsv, lab

        dl_work_sec = download_s3_chunked(piece["work_key"], int(piece["work_size_bytes"]), work_path, session)
        ds = pydicom.dcmread(str(work_path))
        tsuid = str(ds.file_meta.TransferSyntaxUID)
        ww, wh, tw, th, nx, ny, positions = get_frame_grid_positions(ds)
        n_frames = len(positions)
        spp = int(getattr(ds, "SamplesPerPixel", 3))

        cand_list = []
        for thr in (0.40, 0.20, 0.08, 0.02):
            cand_list = []
            for fidx, tx, ty in positions:
                x0 = max(0, int((tx * tw / ww) * ov_w))
                x1 = min(ov_w, max(x0 + 1, int(((tx + 1) * tw / ww) * ov_w)))
                y0 = max(0, int((ty * th / wh) * ov_h))
                y1 = min(ov_h, max(y0 + 1, int(((ty + 1) * th / wh) * ov_h)))
                frac = float(tissue_mask[y0:y1, x0:x1].mean())
                if frac >= thr:
                    cand_list.append((fidx, tx, ty, frac))
            if len(cand_list) >= k_tiles:
                break
        del tissue_mask

        if not cand_list:
            # Ultimate fallback: uniformly sample from all frames
            cand_list = [(fidx, tx, ty, 0.01) for fidx, tx, ty in positions]

        rng = np.random.default_rng(42)
        if len(cand_list) > max_candidates:
            pick = rng.choice(len(cand_list), size=max_candidates, replace=False)
            cand_list = [cand_list[i] for i in sorted(pick)]

        want_map = {fidx: (tx, ty) for fidx, tx, ty, _ in cand_list}
        is_encap = tsuid not in ("1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2")

        decoded_all = []
        qc_passed = []

        def process_decoded(fidx: int, tx: int, ty: int, tile_rgb: np.ndarray) -> None:
            if tile_rgb.ndim != 3 or tile_rgb.shape[-1] < 3:
                return
            tile_rgb = tile_rgb[..., :3].astype(np.uint8)
            if tile_rgb.shape[0] < 64 or tile_rgb.shape[1] < 64:
                return
            if max(tile_rgb.shape[:2]) > 384:
                tile_rgb = cv2.resize(tile_rgb, (384, 384))
            thsv = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2HSV)
            t_frac = float(((thsv[..., 1] > 18) & (thsv[..., 2] < 238) & (thsv[..., 2] > 35)).mean())
            t_frac_rel = float(((thsv[..., 1] > 12) & (thsv[..., 2] < 245)).mean())
            gray = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2GRAY)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            od = -np.log10((tile_rgb.astype(np.float32) + 1.0) / 256.0)
            h_od = float(od[..., 0].mean())
            rec = (fidx, tx, ty, t_frac, lap_var, h_od, tile_rgb, t_frac_rel)
            decoded_all.append(rec)
            # IDENTICAL QC thresholds to TCGA-SKCM worker
            if t_frac >= 0.40 and lap_var >= 20.0 and h_od >= 0.035:
                qc_passed.append(rec)

        if is_encap:
            for fidx, fbytes in enumerate(generate_frames(ds.PixelData, number_of_frames=n_frames)):
                if fidx in want_map:
                    tx, ty = want_map[fidx]
                    try:
                        tile_rgb = decode_frame_rgb(fbytes, tsuid, th, tw, spp)
                        process_decoded(fidx, tx, ty, tile_rgb)
                    except Exception:
                        continue
        else:
            raw = ds.PixelData
            frame_len = th * tw * spp
            for fidx, (tx, ty) in sorted(want_map.items()):
                fbytes = raw[fidx * frame_len : (fidx + 1) * frame_len]
                if len(fbytes) == frame_len:
                    try:
                        tile_rgb = decode_frame_rgb(fbytes, tsuid, th, tw, spp)
                        process_decoded(fidx, tx, ty, tile_rgb)
                    except Exception:
                        continue

        del ds
        work_path.unlink(missing_ok=True)

        if len(qc_passed) < 8:
            qc_passed = [r for r in decoded_all if r[7] >= 0.22 and r[4] >= 8.0]
        if len(qc_passed) < 4:
            qc_passed = sorted(decoded_all, key=lambda r: r[7] * r[4], reverse=True)[:k_tiles]
        if len(qc_passed) < 4:
            raise RuntimeError(f"Only {len(qc_passed)} tiles decoded/passed QC")

        n_select = min(k_tiles, len(qc_passed))
        coords = np.array([[r[1] / max(nx, 1), r[2] / max(ny, 1)] for r in qc_passed], dtype=np.float32)
        if len(qc_passed) > n_select:
            km = KMeans(n_clusters=n_select, random_state=42, n_init=3)
            clusters = km.fit_predict(coords)
            chosen = []
            chosen_coords = []
            for c_id in range(n_select):
                members = [i for i, cl in enumerate(clusters) if cl == c_id]
                best_i = max(members, key=lambda i: qc_passed[i][4] * max(qc_passed[i][5], 0.01))
                chosen.append(qc_passed[best_i])
                chosen_coords.append(coords[best_i])
            chosen_coords_arr = np.asarray(chosen_coords, dtype=np.float32)
        else:
            chosen = qc_passed[:n_select]
            chosen_coords_arr = coords[:n_select]

        pil_tiles = [Image.fromarray(r[6]) for r in chosen]
        qc_stats = {
            "work_width_px": ww,
            "work_height_px": wh,
            "tissue_coverage_pct": round(100.0 * tissue_cov, 2),
            "candidates_decoded": len(decoded_all),
            "qc_passed_count": len(qc_passed),
            "selected_tiles_k": len(pil_tiles),
            "median_lap_var": round(float(np.median([r[4] for r in chosen])), 2),
            "median_h_od": round(float(np.median([r[5] for r in chosen])), 4),
            "dl_ov_sec": round(dl_ov_sec, 2),
            "dl_work_sec": round(dl_work_sec, 2),
        }
        return pil_tiles, chosen_coords_arr, qc_stats


@torch.inference_mode()
def encode_and_score_slide(
    model,
    preprocess,
    text_bank: Dict[str, torch.Tensor],
    pil_tiles: List[Image.Image],
    coords_norm: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    tensors = torch.stack([preprocess(im.convert("RGB")) for im in pil_tiles])
    all_embs = []
    for i in range(0, len(tensors), 4):
        emb = model.encode_image(tensors[i : i + 4], proj_contrast=True, normalize=True)
        all_embs.append(emb.detach().cpu().numpy().astype(np.float32))
    embs = np.concatenate(all_embs, axis=0)
    embs_t = torch.from_numpy(embs)
    embs_t = embs_t / embs_t.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    # 1. Locked TIL scores per tile (BIT-FOR-BIT IDENTICAL to TCGA-SKCM)
    pos_sim = (embs_t @ text_bank["pos_til"].T).numpy().mean(axis=1)
    neg_sim = (embs_t @ text_bank["neg_til"].T).numpy().mean(axis=1)
    til_margin = pos_sim - neg_sim

    logits_til = np.stack([pos_sim, neg_sim], axis=1) * 20.0
    logits_til = logits_til - logits_til.max(axis=1, keepdims=True)
    probs_til = np.exp(logits_til)
    til_prob = probs_til[:, 0] / probs_til.sum(axis=1)

    # 2. Locked tissue compartment probabilities per tile
    s_tumor = (embs_t @ text_bank["tumor"].T).numpy().mean(axis=1)
    s_stroma = (embs_t @ text_bank["stroma"].T).numpy().mean(axis=1)
    s_necr = (embs_t @ text_bank["necrosis"].T).numpy().mean(axis=1)
    comp_logits = np.stack([s_tumor, s_stroma, s_necr], axis=1) * 20.0
    comp_logits = comp_logits - comp_logits.max(axis=1, keepdims=True)
    comp_exp = np.exp(comp_logits)
    comp_probs = comp_exp / comp_exp.sum(axis=1, keepdims=True)
    p_tumor = comp_probs[:, 0]
    p_stroma = comp_probs[:, 1]
    p_necr = comp_probs[:, 2]

    viable = p_necr < 0.50
    if viable.sum() < 4:
        viable = np.ones(len(til_margin), dtype=bool)

    vm = til_margin[viable]
    vp = til_prob[viable]

    w_tum = p_tumor[viable]
    w_str = p_stroma[viable]
    s_til_intra = float(np.sum(w_tum * vm) / max(np.sum(w_tum), 1e-6))
    s_til_stroma = float(np.sum(w_str * vm) / max(np.sum(w_str), 1e-6))
    stromal_excl_idx = s_til_stroma - s_til_intra

    moran_proxy = 0.0
    if len(coords_norm) >= 6 and np.std(til_margin) > 1e-6:
        dmat = np.linalg.norm(coords_norm[:, None, :] - coords_norm[None, :, :], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        k_nn = min(4, len(coords_norm) - 1)
        nn_idx = np.argsort(dmat, axis=1)[:, :k_nn]
        z_t = (til_margin - til_margin.mean()) / til_margin.std()
        nn_mean = z_t[nn_idx].mean(axis=1)
        moran_proxy = float(np.mean(z_t * nn_mean))

    scores = {
        "S_TIL_HE": round(float(np.mean(vm)), 5),
        "S_TIL_HE_all": round(float(np.mean(til_margin)), 5),
        "S_TIL_HE_top25": round(float(np.mean(np.sort(vm)[-max(1, len(vm) // 4) :])), 5),
        "S_TIL_HE_frac_pos": round(float(np.mean(vm > 0.0)), 4),
        "S_TIL_HE_prob_mean": round(float(np.mean(vp)), 4),
        "S_TIL_HE_tile_sd": round(float(np.std(vm, ddof=1)) if len(vm) > 1 else 0.0, 5),
        "S_TIL_intratumoral": round(s_til_intra, 5),
        "S_TIL_stromal": round(s_til_stroma, 5),
        "Stromal_Exclusion_Index": round(stromal_excl_idx, 5),
        "Frac_Tumor_Tiles": round(float(np.mean(p_tumor)), 4),
        "Frac_Stroma_Tiles": round(float(np.mean(p_stroma)), 4),
        "Frac_Necrosis_Tiles": round(float(np.mean(p_necr)), 4),
        "Spatial_TIL_Clustering": round(moran_proxy, 4),
    }
    return embs.astype(np.float16), scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    idx = int(os.environ.get("VMPARALLEL_INSTANCE_INDEX", "0"))
    total = int(os.environ.get("VMPARALLEL_TOTAL_INSTANCES", "1"))
    out_dir = Path(os.environ.get("VMPARALLEL_INSTANCE_DIR", "/tmp/cptac_worker_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.manifest.read_text())
    pieces = manifest["pieces"]
    k_tiles = int(manifest["k_tiles_per_slide"])
    max_cand = int(manifest.get("max_candidates_decoded", 96))
    mine = pieces[idx * len(pieces) // total : (idx + 1) * len(pieces) // total]
    if args.limit > 0:
        mine = mine[: args.limit]

    t_start = time.time()
    torch.set_num_threads(2)

    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer

    model, preprocess = create_model_from_pretrained(
        "conch_ViT-B-16", checkpoint_path=str(manifest["weights_path"]), device="cpu"
    )
    model.eval()
    tokenizer = get_tokenizer()

    def enc_txt(prompts: List[str]) -> torch.Tensor:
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

    text_bank = {
        "pos_til": enc_txt(POS_TIL_PROMPTS),
        "neg_til": enc_txt(NEG_TIL_PROMPTS),
        "tumor": enc_txt(TUMOR_NEST_PROMPTS),
        "stroma": enc_txt(STROMA_PROMPTS),
        "necrosis": enc_txt(NECROSIS_PROMPTS),
    }
    gc.collect()

    sess = requests.Session()
    sess.headers.update({"User-Agent": "mtid-conch-cptac-worker/1.0"})
    time.sleep(idx * 0.6)

    records = []
    bags_dict = {}
    failed = []

    for piece in mine:
        pid = piece["piece_id"]
        t0 = time.time()
        try:
            pil_tiles, coords_norm, qc_stats = extract_qc_tiles_dicom(
                piece,
                session=sess,
                k_tiles=k_tiles,
                max_candidates=max_cand,
            )
            tile_sec = time.time() - t0

            t2 = time.time()
            embs_f16, scores = encode_and_score_slide(model, preprocess, text_bank, pil_tiles, coords_norm)
            enc_sec = time.time() - t2
            del pil_tiles

            bags_dict[pid] = {"embeddings": torch.from_numpy(embs_f16), "coords": torch.from_numpy(coords_norm)}
            records.append(
                {
                    **piece,
                    **qc_stats,
                    **scores,
                    "worker_idx": idx,
                    "tile_sec": round(tile_sec, 2),
                    "encode_sec": round(enc_sec, 2),
                }
            )
            torch.save(bags_dict, out_dir / f"bags_w{idx:03d}.pt")
            with open(out_dir / f"meta_w{idx:03d}.json", "w") as f:
                json.dump(
                    {
                        "worker_idx": idx,
                        "assigned": len(mine),
                        "succeeded": len(records),
                        "failed": failed,
                        "elapsed_sec": round(time.time() - t_start, 2),
                        "records": records,
                    },
                    f,
                    indent=2,
                )
        except Exception as exc:
            failed.append({"piece_id": pid, "reason": f"{type(exc).__name__}: {str(exc)[:180]}"})
        finally:
            gc.collect()

    torch.save(bags_dict, out_dir / f"bags_w{idx:03d}.pt")
    with open(out_dir / f"meta_w{idx:03d}.json", "w") as f:
        json.dump(
            {
                "worker_idx": idx,
                "assigned": len(mine),
                "succeeded": len(records),
                "failed": failed,
                "elapsed_sec": round(time.time() - t_start, 2),
                "records": records,
            },
            f,
            indent=2,
        )

    print(f"worker {idx:02d}: ok={len(records)}/{len(mine)}, failed={len(failed)}, elapsed={time.time()-t_start:.1f}s")
    if failed:
        print(f"worker {idx:02d} failures:", failed)


if __name__ == "__main__":
    main()
