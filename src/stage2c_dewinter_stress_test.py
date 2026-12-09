"""Stage 2C forensic shortcut & confound stress-test on Regime 2 (de Winter, n=160 images / 80 pairs)."""

from __future__ import annotations

import argparse
import io
import json
import struct
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_wavelets import DWTForward
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torchvision import transforms

from src.detectors import load_detector

OUT_DIR = Path("outputs/stage2c_stress_test")
README_PATH = Path("data/dewinter/raw/Experiment_Material/Image stimuli/readme resize real images.txt")
DEWINTER_CACHE = Path("outputs/cache/predictions/dewinter.parquet")
DEWINTER_TRIALS = Path("data/processed/dewinter/trials.parquet")

ALL_PERTURBATIONS = (
    "clean",
    "jpeg_q95",
    "jpeg_q85",
    "jpeg_q75",
    "bicubic_075x",
    "bicubic_050x",
    "bicubic_075x_up_1344x896",
    "gaussian_blur_05",
    "gaussian_blur_10",
    "gaussian_noise_2_255",
)
UFD_PERTURBATIONS = ("clean", "jpeg_q85", "bicubic_075x")


def _parse_png_chunks(path: Path) -> dict[str, Any]:
    """Parse raw PNG chunks + PIL metadata without missing any ancillary header chunks."""
    chunks: list[str] = []
    text_keys: list[str] = []
    icc_len = 0
    phys_info: tuple[int, int, int] | None = None

    with open(path, "rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Not a PNG file: {path}")
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            length, ctype_b = struct.unpack(">I4s", hdr)
            ctype = ctype_b.decode("latin1")
            data = f.read(length)
            _crc = f.read(4)
            chunks.append(ctype)
            if ctype == "iCCP":
                icc_len = length
            elif ctype == "pHYs" and length == 9:
                ppu_x, ppu_y, unit = struct.unpack(">IIB", data)
                phys_info = (int(ppu_x), int(ppu_y), int(unit))
            elif ctype in ("tEXt", "zTXt", "iTXt"):
                key = data.split(b"\x00", 1)[0].decode("latin1", errors="replace")
                text_keys.append(f"{ctype}:{key}")
            if ctype == "IEND":
                break

    with Image.open(path) as im:
        pil_mode = im.mode
        w, h = im.size
        dpi = im.info.get("dpi")
        pil_keys = sorted(str(k) for k in im.info.keys())

    return {
        "file_bytes": int(path.stat().st_size),
        "width": int(w),
        "height": int(h),
        "mode": pil_mode,
        "chunks": chunks,
        "has_iCCP": icc_len > 0,
        "icc_bytes": icc_len,
        "has_eXIf": "eXIf" in chunks,
        "has_pHYs": "pHYs" in chunks,
        "phys_info": phys_info,
        "dpi": [round(float(x), 2) for x in dpi] if dpi is not None else None,
        "text_keys": text_keys,
        "pil_info_keys": pil_keys,
    }


def run_provenance_and_metadata_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Task 1: Verify zero label swaps, read Photoshop readme verbatim, and inspect all 160 PNGs."""
    # Strict 1:1 label vs image_uid vs raw path vs Left_real verification
    for row in df.itertuples():
        fname = Path(row.image_path).name
        if row.label == 0:
            assert str(row.image_uid).endswith("__real"), row.image_uid
            assert "_Real" in fname, fname
        else:
            assert str(row.image_uid).endswith("__ai"), row.image_uid
            assert f"_{row.pair_cat}" in fname, fname

    trials = pd.read_parquet(DEWINTER_TRIALS)
    assert len(trials) == 10200
    assert set(trials["left_real"].unique()) == {0, 1}
    assert trials["pair_id"].nunique() == 80

    # Verify all 160 PNGs
    meta_rows = []
    for row in df.itertuples():
        m = _parse_png_chunks(Path(row.image_path))
        m["image_uid"] = row.image_uid
        m["pair_id"] = int(row.pair_id)
        m["label"] = int(row.label)
        meta_rows.append(m)
    mdf = pd.DataFrame(meta_rows)

    def _summarize_group(sub: pd.DataFrame) -> dict[str, Any]:
        chunk_counter = Counter()
        text_counter = Counter()
        for cs in sub["chunks"]:
            for c in set(cs):
                chunk_counter[c] += 1
        for ts in sub["text_keys"]:
            for t in ts:
                text_counter[t] += 1
        return {
            "n": int(len(sub)),
            "modes": dict(Counter(sub["mode"])),
            "sizes": {f"{k[0]}x{k[1]}": v for k, v in Counter(zip(sub["width"], sub["height"])).items()},
            "n_has_iCCP": int(sub["has_iCCP"].sum()),
            "n_has_eXIf": int(sub["has_eXIf"].sum()),
            "n_has_pHYs": int(sub["has_pHYs"].sum()),
            "dpi_values": dict(Counter(str(x) for x in sub["dpi"])),
            "chunk_presence_counts": dict(chunk_counter),
            "text_chunk_keys": dict(text_counter),
            "file_bytes_mean": round(float(sub["file_bytes"].mean()), 1),
            "file_bytes_median": round(float(sub["file_bytes"].median()), 1),
            "file_bytes_min": int(sub["file_bytes"].min()),
            "file_bytes_max": int(sub["file_bytes"].max()),
        }

    # Pairs where BOTH Real and AI are exact 1344x896
    pair_exact = mdf.groupby("pair_id").apply(
        lambda g: bool(((g["width"] == 1344) & (g["height"] == 896)).all()),
        include_groups=False,
    )
    exact_76_pair_ids = sorted(int(pid) for pid, ok in pair_exact.items() if ok)
    assert len(exact_76_pair_ids) == 76, f"Expected 76 exact 1344x896 pairs, got {len(exact_76_pair_ids)}"

    readme_text = README_PATH.read_text(encoding="utf-8", errors="replace")
    return {
        "provenance_verified": True,
        "exact_1344x896_pair_count": len(exact_76_pair_ids),
        "exact_1344x896_pair_ids": exact_76_pair_ids,
        "offsize_real_images": [
            {
                "image_uid": r["image_uid"],
                "pair_id": int(r["pair_id"]),
                "size": f"{r['width']}x{r['height']}",
            }
            for r in mdf[(mdf["width"] != 1344) | (mdf["height"] != 896)].to_dict(orient="records")
        ],
        "readme_resize_real_images_txt": readme_text,
        "png_metadata_real": _summarize_group(mdf[mdf["label"] == 0]),
        "png_metadata_ai": _summarize_group(mdf[mdf["label"] == 1]),
        "per_image_bytes": dict(zip(mdf["image_uid"], mdf["file_bytes"])),
    }


def _compute_2afc_acc(df_with_score: pd.DataFrame, score_col: str, pair_ids_subset: set[int] | None = None) -> float:
    hits = []
    for pid, grp in df_with_score.groupby("pair_id"):
        if pair_ids_subset is not None and int(pid) not in pair_ids_subset:
            continue
        r = float(grp[grp["label"] == 0][score_col].iloc[0])
        a = float(grp[grp["label"] == 1][score_col].iloc[0])
        hits.append(1.0 if a > r else (0.5 if a == r else 0.0))
    return float(np.mean(hits))


def run_trivial_shortcut_baselines(df: pd.DataFrame, exact_pair_ids: set[int]) -> dict[str, Any]:
    """Task 2: Compute low-level shortcut baselines and Spearman correlations with detector logits."""
    dwt = DWTForward(J=1, mode="symmetric", wave="bior1.3")
    to_ten = transforms.ToTensor()
    imgnet_norm = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    rows: list[dict[str, Any]] = []
    for row in df.itertuples():
        p = Path(row.image_path)
        fbytes = float(p.stat().st_size)
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        rgb_f = rgb.astype(np.float64)
        # ITU-R BT.601 luma for 8x8 JPEG blockiness & Laplacian
        gray = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

        # (b) 8x8 JPEG blockiness: mean boundary jump minus mean interior jump
        dh = np.abs(np.diff(gray, axis=1))
        h_bnd = (np.arange(1, gray.shape[1]) % 8) == 0
        bh = float(dh[:, h_bnd].mean() - dh[:, ~h_bnd].mean())

        dv = np.abs(np.diff(gray, axis=0))
        v_bnd = (np.arange(1, gray.shape[0]) % 8) == 0
        bv = float(dv[v_bnd, :].mean() - dv[~v_bnd, :].mean())
        blockiness = 0.5 * (bh + bv)

        # (c1) Discrete 4-neighbor Laplacian mean abs energy on [0, 1] luma
        g01 = gray / 255.0
        lap = (
            4.0 * g01[1:-1, 1:-1]
            - g01[:-2, 1:-1]
            - g01[2:, 1:-1]
            - g01[1:-1, :-2]
            - g01[1:-1, 2:]
        )
        hf_laplacian = float(np.mean(np.abs(lap)))

        # (c2) Exact SAFE bior1.3 DWT HH subband mean abs energy on [0, 1] ToTensor()
        ten01 = to_ten(Image.fromarray(rgb)).unsqueeze(0)  # [1, 3, H, W]
        h_even = ten01.shape[2] - (ten01.shape[2] % 2)
        w_even = ten01.shape[3] - (ten01.shape[3] % 2)
        ten_e = ten01[:, :, :h_even, :w_even]
        with torch.no_grad():
            _, yh = dwt(ten_e)
            hh = yh[0][:, :, 2, :, :]
            dwt_hh = float(hh.abs().mean().item())

            # (d) Exact NPR raw pixel residual |x - NN_up(NN_down(x, 0.5))|
            ten_imgnet = imgnet_norm(ten01[0]).unsqueeze(0)[:, :, :h_even, :w_even]
            x_half = F.interpolate(ten_imgnet, scale_factor=0.5, mode="nearest")
            x_re = F.interpolate(x_half, scale_factor=2.0, mode="nearest")
            npr_res_norm = float((ten_imgnet - x_re).abs().mean().item())

            # Also unnormalized [0, 1] NPR residual
            u_half = F.interpolate(ten_e, scale_factor=0.5, mode="nearest")
            u_re = F.interpolate(u_half, scale_factor=2.0, mode="nearest")
            npr_res_01 = float((ten_e - u_re).abs().mean().item())

        rows.append(
            {
                "image_uid": row.image_uid,
                "pair_id": int(row.pair_id),
                "label": int(row.label),
                "file_bytes": fbytes,
                "jpeg_blockiness_8x8": blockiness,
                "hf_laplacian": hf_laplacian,
                "dwt_bior13_hh": dwt_hh,
                "npr_raw_residual_norm": npr_res_norm,
                "npr_raw_residual_01": npr_res_01,
            }
        )

    sdf = pd.DataFrame(rows).merge(
        df[["image_uid", "safe_logit", "npr_logit", "ufd_logit"]], on="image_uid", how="left"
    )
    feats = [
        "file_bytes",
        "jpeg_blockiness_8x8",
        "hf_laplacian",
        "dwt_bior13_hh",
        "npr_raw_residual_norm",
        "npr_raw_residual_01",
    ]
    y = sdf["label"].to_numpy()
    baselines: dict[str, Any] = {}
    for feat in feats:
        v = sdf[feat].to_numpy()
        auc_pos = float(roc_auc_score(y, v))
        acc_pos = _compute_2afc_acc(sdf, feat)
        real_mean = float(v[y == 0].mean())
        ai_mean = float(v[y == 1].mean())

        best_sign = "+1 (AI > Real)" if auc_pos >= 0.5 else "-1 (Real > AI)"
        sdf["_tmp_signed"] = v if auc_pos >= 0.5 else -v
        acc_opt = _compute_2afc_acc(sdf, "_tmp_signed")

        corrs: dict[str, Any] = {}
        for det_col in ("safe_logit", "npr_logit", "ufd_logit"):
            dvals = sdf[det_col].to_numpy()
            r_all, p_all = spearmanr(v, dvals)
            r_real, p_real = spearmanr(v[y == 0], dvals[y == 0])
            r_ai, p_ai = spearmanr(v[y == 1], dvals[y == 1])
            corrs[det_col] = {
                "overall": {"r": round(float(r_all), 4), "p": float(f"{p_all:.3e}")},
                "real_only": {"r": round(float(r_real), 4), "p": float(f"{p_real:.3e}")},
                "ai_only": {"r": round(float(r_ai), 4), "p": float(f"{p_ai:.3e}")},
            }

        baselines[feat] = {
            "real_mean": float(f"{real_mean:.6g}"),
            "ai_mean": float(f"{ai_mean:.6g}"),
            "auroc_ai_gt_real": round(auc_pos, 4),
            "auroc_best_dir": round(max(auc_pos, 1.0 - auc_pos), 4),
            "best_direction": best_sign,
            "2afc_acc_ai_gt_real": round(acc_pos, 4),
            "2afc_acc_best_dir": round(acc_opt, 4),
            "exact76_2afc_best_dir": round(_compute_2afc_acc(sdf, "_tmp_signed", exact_pair_ids), 4),
            "spearman_with_logits": corrs,
        }
    return baselines


def apply_perturbation(pil_img: Image.Image, cond: str, img_idx: int) -> Image.Image:
    """Apply deterministic matched image perturbation identically to Real and AI images."""
    if cond == "clean":
        return pil_img
    if cond.startswith("jpeg_q"):
        q = int(cond.split("_q")[1])
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=q, subsampling="4:2:0")
        buf.seek(0)
        with Image.open(buf) as j_im:
            return j_im.convert("RGB")
    w, h = pil_img.size
    if cond == "bicubic_075x":
        return pil_img.resize((int(round(w * 0.75)), int(round(h * 0.75))), Image.Resampling.BICUBIC)
    if cond == "bicubic_050x":
        return pil_img.resize((int(round(w * 0.50)), int(round(h * 0.50))), Image.Resampling.BICUBIC)
    if cond == "bicubic_075x_up_1344x896":
        down = pil_img.resize((int(round(w * 0.75)), int(round(h * 0.75))), Image.Resampling.BICUBIC)
        return down.resize((1344, 896), Image.Resampling.BICUBIC)
    if cond in ("gaussian_blur_05", "gaussian_blur_10"):
        sigma = 0.5 if cond == "gaussian_blur_05" else 1.0
        arr = np.asarray(pil_img, dtype=np.float32)
        blurred = gaussian_filter(arr, sigma=(sigma, sigma, 0.0), mode="reflect")
        return Image.fromarray(np.clip(np.rint(blurred), 0, 255).astype(np.uint8), mode="RGB")
    if cond == "gaussian_noise_2_255":
        rng = np.random.default_rng(42 + img_idx)
        arr = np.asarray(pil_img, dtype=np.float32)
        noisy = arr + rng.normal(0.0, 2.0, size=arr.shape).astype(np.float32)
        return Image.fromarray(np.clip(np.rint(noisy), 0, 255).astype(np.uint8), mode="RGB")
    raise ValueError(f"Unknown perturbation: {cond}")


def evaluate_detector_perturbations(
    df: pd.DataFrame,
    detector_name: str,
    use_fp16: bool,
    conditions: tuple[str, ...],
    exact_pair_ids: set[int],
    device: str = "cuda",
) -> dict[str, Any]:
    """Run score-only perturbation stress-test and report deltas vs clean baseline."""
    det = load_detector(detector_name, device=device, use_fp16=use_fp16)
    results: dict[str, Any] = {}
    pil_cache = {row.image_uid: Image.open(row.image_path).convert("RGB") for row in df.itertuples()}

    try:
        clean_auroc = None
        clean_2afc = None
        for cond in conditions:
            t0 = time.perf_counter()
            records = []
            for idx, row in enumerate(df.itertuples()):
                pert_img = apply_perturbation(pil_cache[row.image_uid], cond, idx)
                out = det.predict_score_only(pert_img)
                records.append(
                    {
                        "image_uid": row.image_uid,
                        "pair_id": int(row.pair_id),
                        "label": int(row.label),
                        "logit": float(out.logit),
                        "prob": float(out.prob),
                    }
                )
            elapsed_s = time.perf_counter() - t0
            rdf = pd.DataFrame(records)
            y = rdf["label"].to_numpy()
            logits = rdf["logit"].to_numpy()

            auroc_all = float(roc_auc_score(y, logits))
            acc_p05_all = float(np.mean((logits > 0.0).astype(int) == y))
            acc_2afc_all = _compute_2afc_acc(rdf, "logit")

            # Restricted 76 exact-1344x896 pairs
            rdf76 = rdf[rdf["pair_id"].isin(exact_pair_ids)]
            y76 = rdf76["label"].to_numpy()
            l76 = rdf76["logit"].to_numpy()
            auroc_76 = float(roc_auc_score(y76, l76))
            acc_p05_76 = float(np.mean((l76 > 0.0).astype(int) == y76))
            acc_2afc_76 = _compute_2afc_acc(rdf76, "logit")

            if cond == "clean":
                clean_auroc = auroc_all
                clean_2afc = acc_2afc_all

            entry = {
                "fp16": use_fp16,
                "elapsed_s": round(elapsed_s, 1),
                "auroc": round(auroc_all, 4),
                "delta_auroc": round(auroc_all - float(clean_auroc), 4),
                "acc_p05": round(acc_p05_all, 4),
                "acc_2afc": round(acc_2afc_all, 4),
                "delta_2afc": round(acc_2afc_all - float(clean_2afc), 4),
                "exact76_auroc": round(auroc_76, 4),
                "exact76_acc_p05": round(acc_p05_76, 4),
                "exact76_acc_2afc": round(acc_2afc_76, 4),
                "real_mean_logit": round(float(logits[y == 0].mean()), 4),
                "ai_mean_logit": round(float(logits[y == 1].mean()), 4),
            }
            results[cond] = entry
            print(
                f"  [{detector_name} fp16={use_fp16}] {cond:25s} ({elapsed_s:5.1f}s) | "
                f"AUROC={entry['auroc']:.4f} ({entry['delta_auroc']:+.4f}) | "
                f"p>0.5={entry['acc_p05']:.4f} | 2AFC={entry['acc_2afc']:.4f} ({entry['delta_2afc']:+.4f}) | "
                f"exact76: AUROC={entry['exact76_auroc']:.4f}, 2AFC={entry['exact76_acc_2afc']:.4f}",
                flush=True,
            )
    finally:
        for im in pil_cache.values():
            im.close()
        del det
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2C forensic shortcut & perturbation stress-test.")
    parser.add_argument("--phase", choices=["all", "fast", "ufd"], default="all")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "stress_test_report.json"
    report: dict[str, Any] = {}
    if report_path.is_file():
        with open(report_path) as f:
            report = json.load(f)

    df = pd.read_parquet(DEWINTER_CACHE)

    if args.phase in ("all", "fast"):
        print("=== TASK 1: PROVENANCE & PNG METADATA AUDIT ===", flush=True)
        prov = run_provenance_and_metadata_audit(df)
        report["task1_provenance_and_metadata"] = {
            k: v for k, v in prov.items() if k != "per_image_bytes"
        }
        exact_ids = set(prov["exact_1344x896_pair_ids"])

        print("\n=== TASK 2: TRIVIAL NON-ML SHORTCUT BASELINES ===", flush=True)
        shortcuts = run_trivial_shortcut_baselines(df, exact_ids)
        report["task2_shortcut_baselines"] = shortcuts

        print("\n=== TASK 3A: SAFE & NPR MATCHED-PIPELINE PERTURBATIONS (FP32) ===", flush=True)
        pert_dict = report.get("task3_perturbations", {})
        pert_dict["safe_fp32"] = evaluate_detector_perturbations(
            df, "safe", False, ALL_PERTURBATIONS, exact_ids, device=args.device
        )
        pert_dict["npr_fp32"] = evaluate_detector_perturbations(
            df, "npr", False, ALL_PERTURBATIONS, exact_ids, device=args.device
        )
        report["task3_perturbations"] = pert_dict

        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved intermediate {report_path}", flush=True)

    if args.phase in ("all", "ufd"):
        if "task1_provenance_and_metadata" not in report:
            prov = run_provenance_and_metadata_audit(df)
            report["task1_provenance_and_metadata"] = {
                k: v for k, v in prov.items() if k != "per_image_bytes"
            }
        exact_ids = set(report["task1_provenance_and_metadata"]["exact_1344x896_pair_ids"])
        print("\n=== TASK 3B: UFD MATCHED-PIPELINE PERTURBATIONS (FP16) ===", flush=True)
        pert_dict = report.get("task3_perturbations", {})
        pert_dict["ufd_fp16"] = evaluate_detector_perturbations(
            df, "ufd", True, UFD_PERTURBATIONS, exact_ids, device=args.device
        )
        report["task3_perturbations"] = pert_dict

        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved final {report_path}", flush=True)


if __name__ == "__main__":
    main()
