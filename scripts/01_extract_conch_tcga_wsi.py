#!/usr/bin/env python3
"""Parallel low-memory HTTP byte-range worker:
Streams only TIFF headers, low-res overview, and <=192 candidate tissue tiles
from GDC SVS slides via HTTP Range requests (~4-12 MB/slide instead of 1-3 GB),
selects K=32 spatially KMeans-stratified QC-filtered tiles with (x, y) coords,
encodes with frozen CONCH ViT-B-16 (zero RNA supervision), and computes locked
global TIL density + spatial stromal-exclusion metrics.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import socket
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import requests
import tifffile
import torch
from PIL import Image
from sklearn.cluster import KMeans

socket.setdefaulttimeout(30)

# Locked zero-shot dermatopathology prompts (identical TIL prompts to pilot; zero RNA supervision)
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


class HTTPRangeFile(io.RawIOBase):
    """Seekable HTTP Range file-like stream with small block cache for tifffile."""

    def __init__(self, url: str, size: int, session: requests.Session, block_size: int = 131072):
        self.url = url
        self.size = int(size)
        self.sess = session
        self.pos = 0
        self.block_size = block_size
        self.cache: Dict[int, bytes] = {}
        self.max_blocks = 64
        self.bytes_fetched = 0
        self.n_requests = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def fetch_exact(self, start: int, end: int) -> bytes:
        exp_len = end - start + 1
        for attempt in range(8):
            try:
                r = self.sess.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                    timeout=35,
                )
                if r.status_code in (200, 206) and len(r.content) == exp_len:
                    self.bytes_fetched += exp_len
                    self.n_requests += 1
                    return r.content
            except Exception:
                pass
            if attempt >= 3:
                try:
                    self.sess.close()
                except Exception:
                    pass
                self.sess = requests.Session()
                self.sess.headers.update({"User-Agent": "mtid-conch-worker/2.1"})
            time.sleep(min(15.0, 0.7 * (1.6 ** attempt)) + float(np.random.uniform(0.1, 0.7)))
        raise RuntimeError(f"Range fetch failed bytes={start}-{end}")

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        n = min(n, self.size - self.pos)
        if n > self.block_size * 2:
            data = self.fetch_exact(self.pos, self.pos + n - 1)
            self.pos += len(data)
            return data
        out = bytearray()
        rem = n
        while rem > 0 and self.pos < self.size:
            bidx = self.pos // self.block_size
            boff = self.pos % self.block_size
            if bidx not in self.cache:
                if len(self.cache) >= self.max_blocks:
                    self.cache.pop(next(iter(self.cache)))
                bstart = bidx * self.block_size
                bend = min(self.size - 1, bstart + self.block_size - 1)
                self.cache[bidx] = self.fetch_exact(bstart, bend)
            blk = self.cache[bidx]
            take = min(rem, len(blk) - boff)
            out.extend(blk[boff : boff + take])
            self.pos += take
            rem -= take
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def fetch_coalesced_tiles(
    rf: HTTPRangeFile,
    tile_specs: List[Tuple[int, int, int, int, int]],  # (tidx, tx, ty, offset, bytecount)
    max_gap: int = 262144,
    max_span: int = 4 * 1024 * 1024,
) -> Dict[int, bytes]:
    """Coalesce sorted tile byte ranges into bounded HTTP Range spans (<=4 MB each)."""
    valid = [t for t in tile_specs if t[3] > 0 and t[4] > 0 and t[3] + t[4] <= rf.size]
    valid.sort(key=lambda t: t[3])
    raw_map: Dict[int, bytes] = {}
    i = 0
    while i < len(valid):
        g_start = valid[i][3]
        g_end = valid[i][3] + valid[i][4] - 1
        grp = [valid[i]]
        j = i + 1
        while j < len(valid):
            nxt_s = valid[j][3]
            nxt_e = valid[j][3] + valid[j][4] - 1
            if (nxt_s - g_end <= max_gap) and (nxt_e - g_start + 1 <= max_span):
                g_end = max(g_end, nxt_e)
                grp.append(valid[j])
                j += 1
            else:
                break
        try:
            buf = rf.fetch_exact(g_start, g_end)
            for tidx, _, _, off, bc in grp:
                rel = off - g_start
                raw_map[tidx] = buf[rel : rel + bc]
        except Exception:
            for tidx, _, _, off, bc in grp:
                try:
                    raw_map[tidx] = rf.fetch_exact(off, off + bc - 1)
                except Exception:
                    pass
        i = j
    return raw_map


def extract_qc_tiles_remote(
    file_id: str,
    file_size_bytes: int,
    session: requests.Session,
    k_tiles: int = 32,
    max_candidates: int = 192,
) -> Tuple[List[Image.Image], np.ndarray, Dict]:
    url = f"https://api.gdc.cancer.gov/data/{file_id}"
    rf = HTTPRangeFile(url, file_size_bytes, session=session)

    with tifffile.TiffFile(rf) as tif:
        s0 = tif.series[0]
        levels = s0.levels if hasattr(s0, "levels") and len(s0.levels) > 0 else [s0]
        base_page = levels[0].pages[0]
        base_h, base_w = int(base_page.imagelength), int(base_page.imagewidth)

        # Pick compact overview page <= 2400 px (prefer Aperio thumbnail or smallest pyramid level)
        ov_candidates = []
        for pg in tif.pages:
            try:
                pw, ph = int(pg.imagewidth), int(pg.imagelength)
                if 200 <= max(pw, ph) <= 4500 and getattr(pg, "samplesperpixel", 3) >= 3:
                    # Prefer aspect ratio matching base_page (excludes macro/label images)
                    base_ar = base_w / max(base_h, 1)
                    pg_ar = pw / max(ph, 1)
                    ar_err = abs(np.log(max(pg_ar, 1e-4) / max(base_ar, 1e-4)))
                    if ar_err < 0.25:
                        ov_candidates.append((abs(max(pw, ph) - 1024), pw, ph, pg))
            except Exception:
                continue
        if ov_candidates:
            ov_candidates.sort(key=lambda x: x[0])
            ov_page = ov_candidates[0][3]
        else:
            ov_page = levels[-1].pages[0]

        if max(int(ov_page.imagewidth), int(ov_page.imagelength)) > 6000:
            raise RuntimeError(f"No compact overview page available (smallest={ov_page.imagewidth}x{ov_page.imagelength})")

        ov_rgb = ov_page.asarray()
        if ov_rgb.ndim == 2:
            ov_rgb = np.stack([ov_rgb] * 3, axis=-1)
        elif ov_rgb.shape[-1] == 4:
            ov_rgb = ov_rgb[..., :3]
        if max(ov_rgb.shape[:2]) > 1400:
            scale = 1400.0 / max(ov_rgb.shape[:2])
            ov_rgb = cv2.resize(ov_rgb, (int(ov_rgb.shape[1] * scale), int(ov_rgb.shape[0] * scale)))

        ov_h, ov_w = ov_rgb.shape[:2]
        hsv = cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2LAB)
        tissue_mask = (hsv[..., 1] > 18) & (hsv[..., 2] < 238) & (lab[..., 0] < 232) & (hsv[..., 2] > 35)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tissue_mask = cv2.morphologyEx(tissue_mask.astype(np.uint8), cv2.MORPH_OPEN, k3)
        tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_CLOSE, k3)
        tissue_cov = float(tissue_mask.mean())
        del ov_rgb, hsv, lab

        # Choose ~20x pyramid level (for 40x slides base_w > 55000, use level 1 if tiled & >= 8000 px)
        work_page = base_page
        if base_w > 55000 and len(levels) > 1:
            p1 = levels[1].pages[0]
            if p1.is_tiled and int(p1.imagewidth) >= 8000:
                work_page = p1
        if not work_page.is_tiled:
            work_page = base_page
        if not work_page.is_tiled:
            raise RuntimeError("No tiled SVS pyramid page available")

        wh, ww = int(work_page.imagelength), int(work_page.imagewidth)
        tw, th = int(work_page.tilewidth), int(work_page.tilelength)
        nx = (ww + tw - 1) // tw
        ny = (wh + th - 1) // th

        cand_indices = []
        for thr in (0.40, 0.20, 0.08, 0.02):
            cand_indices = []
            for ty in range(ny):
                y0 = max(0, int((ty * th / wh) * ov_h))
                y1 = min(ov_h, max(y0 + 1, int(((ty + 1) * th / wh) * ov_h)))
                for tx in range(nx):
                    x0 = max(0, int((tx * tw / ww) * ov_w))
                    x1 = min(ov_w, max(x0 + 1, int(((tx + 1) * tw / ww) * ov_w)))
                    frac = float(tissue_mask[y0:y1, x0:x1].mean())
                    if frac >= thr:
                        cand_indices.append((ty * nx + tx, tx, ty, frac))
            if len(cand_indices) >= k_tiles:
                break

        del tissue_mask
        if not cand_indices:
            raise RuntimeError("No foreground tissue tiles detected")

        rng = np.random.default_rng(42)
        if len(cand_indices) > max_candidates:
            pick = rng.choice(len(cand_indices), size=max_candidates, replace=False)
            cand_indices = [cand_indices[i] for i in sorted(pick)]

        offsets = work_page.dataoffsets
        bytecounts = work_page.databytecounts
        jpegtables = work_page.jpegtables

        tile_specs = []
        for tidx, tx, ty, _ in cand_indices:
            if tidx < len(offsets) and int(offsets[tidx]) > 0 and int(bytecounts[tidx]) > 0:
                tile_specs.append((tidx, tx, ty, int(offsets[tidx]), int(bytecounts[tidx])))

        raw_map = fetch_coalesced_tiles(rf, tile_specs)

        decoded_all = []
        qc_passed = []
        for tidx, tx, ty, _, _ in tile_specs:
            raw = raw_map.get(tidx)
            if not raw:
                continue
            try:
                tile_arr, _, _ = work_page.decode(raw, tidx, jpegtables=jpegtables)
            except Exception:
                continue
            tile_arr = np.squeeze(tile_arr)
            if tile_arr.ndim != 3 or tile_arr.shape[-1] < 3:
                continue
            tile_rgb = tile_arr[..., :3].astype(np.uint8)
            if tile_rgb.shape[0] < 64 or tile_rgb.shape[1] < 64:
                continue
            if max(tile_rgb.shape[:2]) > 384:
                tile_rgb = cv2.resize(tile_rgb, (384, 384))

            thsv = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2HSV)
            t_frac = float(((thsv[..., 1] > 18) & (thsv[..., 2] < 238) & (thsv[..., 2] > 35)).mean())
            t_frac_rel = float(((thsv[..., 1] > 12) & (thsv[..., 2] < 245)).mean())
            gray = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2GRAY)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            od = -np.log10((tile_rgb.astype(np.float32) + 1.0) / 256.0)
            h_od = float(od[..., 0].mean())

            rec = (tidx, tx, ty, t_frac, lap_var, h_od, tile_rgb, t_frac_rel)
            decoded_all.append(rec)
            if t_frac >= 0.40 and lap_var >= 20.0 and h_od >= 0.035:
                qc_passed.append(rec)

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
            "base_width_px": base_w,
            "base_height_px": base_h,
            "work_width_px": ww,
            "work_height_px": wh,
            "tissue_coverage_pct": round(100.0 * tissue_cov, 2),
            "candidates_decoded": len(decoded_all),
            "qc_passed_count": len(qc_passed),
            "selected_tiles_k": len(pil_tiles),
            "median_lap_var": round(float(np.median([r[4] for r in chosen])), 2),
            "median_h_od": round(float(np.median([r[5] for r in chosen])), 4),
            "range_mb_fetched": round(rf.bytes_fetched / 1e6, 2),
            "range_http_reqs": rf.n_requests,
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

    # 1. Locked TIL scores per tile
    pos_sim = (embs_t @ text_bank["pos_til"].T).numpy().mean(axis=1)
    neg_sim = (embs_t @ text_bank["neg_til"].T).numpy().mean(axis=1)
    til_margin = pos_sim - neg_sim

    logits_til = np.stack([pos_sim, neg_sim], axis=1) * 20.0
    logits_til = logits_til - logits_til.max(axis=1, keepdims=True)
    probs_til = np.exp(logits_til)
    til_prob = probs_til[:, 0] / probs_til.sum(axis=1)

    # 2. Locked tissue compartment probabilities per tile (Tumor Nest vs Stroma vs Necrosis)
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
    parser.add_argument("--limit", type=int, default=0, help="Optional max slides for smoke testing")
    args = parser.parse_args()

    idx = int(os.environ.get("VMPARALLEL_INSTANCE_INDEX", "0"))
    total = int(os.environ.get("VMPARALLEL_TOTAL_INSTANCES", "1"))
    out_dir = Path(os.environ.get("VMPARALLEL_INSTANCE_DIR", "/tmp/worker_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.manifest.read_text())
    pieces = manifest["pieces"]
    k_tiles = int(manifest["k_tiles_per_slide"])
    max_cand = int(manifest.get("max_candidates_decoded", 192))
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
    sess.headers.update({"User-Agent": "mtid-conch-worker/2.1"})
    time.sleep(idx * 0.9)

    records = []
    bags_dict = {}
    failed = []

    for piece in mine:
        pid = piece["piece_id"]
        t0 = time.time()
        try:
            pil_tiles, coords_norm, qc_stats = extract_qc_tiles_remote(
                piece["file_id"],
                int(piece["file_size_bytes"]),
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
            failed.append({"piece_id": pid, "reason": f"{type(exc).__name__}: {str(exc)[:140]}"})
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


if __name__ == "__main__":
    main()
