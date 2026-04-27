"""Step 1: Preprocessing — raw NIfTI to unified NPZ format.

Usage:
    python -m src.preprocessing.preprocess --config configs/datasets/nlst.yaml
    python -m src.preprocessing.preprocess --config configs/datasets/nlst.yaml --cases 0001,0002
    python -m src.preprocessing.preprocess --config configs/datasets/l2r_task1.yaml --cases 3
"""

import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from src.evaluation.metrics import compute_tre, compute_dice, compute_hd95
from src.preprocessing.intensity import normalize_volume
from src.preprocessing.pairs import discover_pairs, filter_pairs
from src.utils.logging import setup_logging, save_resolved_config


def load_volume(path: Path) -> tuple:
    """Load a NIfTI volume and return (data, header info).

    Returns:
        (data, spacing, affine) where data is float64 numpy array
    """
    img = nib.load(str(path))
    data = img.get_fdata()
    spacing = np.array(img.header.get_zooms(), dtype=np.float64)
    affine = img.affine
    return data, spacing, affine


def intensity_stats(volume: np.ndarray) -> dict:
    """Compute intensity statistics for logging."""
    return {
        "min": float(volume.min()),
        "max": float(volume.max()),
        "mean": float(volume.mean()),
        "std": float(volume.std()),
    }


def process_pair(pair: dict, config: dict, output_dir: Path, logger) -> dict:
    """Process a single image pair.

    Returns:
        meta dict for this pair
    """
    pair_id = pair["pair_id"]
    pair_dir = output_dir / f"pair_{pair_id}"
    pair_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    dataset_cfg = config["dataset"]
    spacing = np.array(dataset_cfg["spacing"], dtype=np.float64)

    # --- Load and normalize fixed volume ---
    logger.info(f"[pair_{pair_id}] Loading fixed: {pair['fixed_image'].name}")
    fixed_raw, fixed_spacing, fixed_affine = load_volume(pair["fixed_image"])
    logger.debug(
        f"[pair_{pair_id}] Fixed raw: shape={fixed_raw.shape}, dtype={fixed_raw.dtype}, "
        f"range=[{fixed_raw.min():.1f}, {fixed_raw.max():.1f}], mean={fixed_raw.mean():.1f}"
    )

    fixed_norm = normalize_volume(fixed_raw, dataset_cfg["intensity"]["fixed"])
    logger.debug(
        f"[pair_{pair_id}] Fixed after normalization: "
        f"range=[{fixed_norm.min():.3f}, {fixed_norm.max():.3f}], "
        f"mean={fixed_norm.mean():.3f}, std={fixed_norm.std():.3f}"
    )

    # --- Load and normalize moving volume ---
    logger.info(f"[pair_{pair_id}] Loading moving: {pair['moving_image'].name}")
    moving_raw, moving_spacing, moving_affine = load_volume(pair["moving_image"])
    logger.debug(
        f"[pair_{pair_id}] Moving raw: shape={moving_raw.shape}, dtype={moving_raw.dtype}, "
        f"range=[{moving_raw.min():.1f}, {moving_raw.max():.1f}], mean={moving_raw.mean():.1f}"
    )

    moving_norm = normalize_volume(moving_raw, dataset_cfg["intensity"]["moving"])
    logger.debug(
        f"[pair_{pair_id}] Moving after normalization: "
        f"range=[{moving_norm.min():.3f}, {moving_norm.max():.3f}], "
        f"mean={moving_norm.mean():.3f}, std={moving_norm.std():.3f}"
    )

    # --- Load masks ---
    fixed_mask = np.ones_like(fixed_norm, dtype=np.float32)
    moving_mask = np.ones_like(moving_norm, dtype=np.float32)

    if pair["fixed_mask"] and Path(pair["fixed_mask"]).exists():
        fixed_mask = nib.load(str(pair["fixed_mask"])).get_fdata()
        fixed_mask = (fixed_mask > 0.5).astype(np.float32)
    if pair["moving_mask"] and Path(pair["moving_mask"]).exists():
        moving_mask = nib.load(str(pair["moving_mask"])).get_fdata()
        moving_mask = (moving_mask > 0.5).astype(np.float32)

    fixed_fg_ratio = float(fixed_mask.mean())
    moving_fg_ratio = float(moving_mask.mean())
    logger.debug(
        f"[pair_{pair_id}] Fixed mask: {fixed_fg_ratio*100:.1f}% foreground "
        f"({int(fixed_mask.sum())} voxels)"
    )
    logger.debug(
        f"[pair_{pair_id}] Moving mask: {moving_fg_ratio*100:.1f}% foreground "
        f"({int(moving_mask.sum())} voxels)"
    )

    # Warn on unusual foreground ratios
    if fixed_fg_ratio < 0.05:
        logger.warning(
            f"[pair_{pair_id}] Fixed mask foreground ratio unusually low: {fixed_fg_ratio*100:.1f}%"
        )
    if moving_fg_ratio < 0.05:
        logger.warning(
            f"[pair_{pair_id}] Moving mask foreground ratio unusually low: {moving_fg_ratio*100:.1f}%"
        )

    # --- Save volumes ---
    np.savez_compressed(pair_dir / "fixed.npz", volume=fixed_norm, mask=fixed_mask)
    np.savez_compressed(pair_dir / "moving.npz", volume=moving_norm, mask=moving_mask)

    # --- Load evaluation data and compute initial metrics ---
    eval_data = {}
    meta_eval = {}
    eval_type = dataset_cfg.get("evaluation", {}).get("type")

    if eval_type == "landmarks":
        if pair["eval_fixed"] and Path(pair["eval_fixed"]).exists():
            kp_fixed = np.loadtxt(str(pair["eval_fixed"]), delimiter=",")
            kp_moving = np.loadtxt(str(pair["eval_moving"]), delimiter=",")

            initial_tre = compute_tre(kp_fixed, kp_moving, spacing)

            eval_data["landmarks_fixed"] = kp_fixed
            eval_data["landmarks_moving"] = kp_moving
            eval_data["initial_tre"] = initial_tre
            eval_data["initial_tre_mean"] = float(initial_tre.mean())

            meta_eval["n_landmarks"] = len(kp_fixed)
            meta_eval["initial_tre_mean"] = float(initial_tre.mean())
            meta_eval["initial_tre_std"] = float(initial_tre.std())
            meta_eval["initial_tre_min"] = float(initial_tre.min())
            meta_eval["initial_tre_max"] = float(initial_tre.max())

            logger.info(
                f"[pair_{pair_id}] Initial TRE: {initial_tre.mean():.2f} mm "
                f"(std={initial_tre.std():.2f}, min={initial_tre.min():.2f}, "
                f"max={initial_tre.max():.2f}, n={len(kp_fixed)})"
            )
            logger.debug(
                f"[pair_{pair_id}] Keypoint ranges: "
                f"x=[{kp_fixed[:,0].min():.0f},{kp_fixed[:,0].max():.0f}] "
                f"y=[{kp_fixed[:,1].min():.0f},{kp_fixed[:,1].max():.0f}] "
                f"z=[{kp_fixed[:,2].min():.0f},{kp_fixed[:,2].max():.0f}]"
            )

    elif eval_type == "segmentation":
        label_values = [int(k) for k in dataset_cfg.get("labels", {}).keys()]
        label_names = dataset_cfg.get("labels", {})

        if pair["eval_fixed"] and Path(pair["eval_fixed"]).exists():
            labels_fixed = nib.load(str(pair["eval_fixed"])).get_fdata()
            labels_moving = nib.load(str(pair["eval_moving"])).get_fdata()

            initial_dice = compute_dice(labels_fixed, labels_moving, label_values)
            initial_hd95 = compute_hd95(labels_fixed, labels_moving, spacing, label_values)

            eval_data["labels_fixed"] = labels_fixed.astype(np.uint8)
            eval_data["labels_moving"] = labels_moving.astype(np.uint8)
            eval_data["initial_dice"] = np.array(
                [initial_dice[l] for l in label_values], dtype=np.float32
            )
            eval_data["initial_hd95"] = np.array(
                [initial_hd95[l] for l in label_values], dtype=np.float32
            )
            eval_data["label_values"] = np.array(label_values, dtype=np.int32)

            dice_mean = float(np.mean(list(initial_dice.values())))
            hd95_finite = [v for v in initial_hd95.values() if np.isfinite(v)]
            hd95_mean = float(np.mean(hd95_finite)) if hd95_finite else float("inf")

            meta_eval["label_names"] = {str(k): v for k, v in label_names.items()}
            meta_eval["initial_dice"] = {str(k): v for k, v in initial_dice.items()}
            meta_eval["initial_dice_mean"] = dice_mean
            meta_eval["initial_hd95"] = {str(k): v for k, v in initial_hd95.items()}
            meta_eval["initial_hd95_mean"] = hd95_mean

            logger.info(
                f"[pair_{pair_id}] Initial Dice: {dice_mean:.3f} "
                f"(per-organ: {', '.join(f'{label_names[k]}={v:.3f}' for k, v in initial_dice.items())})"
            )
            logger.info(
                f"[pair_{pair_id}] Initial HD95: {hd95_mean:.1f} mm "
                f"(per-organ: {', '.join(f'{label_names[k]}={v:.1f}' for k, v in initial_hd95.items())})"
            )

    np.savez_compressed(pair_dir / "eval.npz", **eval_data)

    # --- Save metadata ---
    elapsed = time.time() - t0
    meta = {
        "pair_id": pair_id,
        "case_id": pair["case_id"],
        "dataset": dataset_cfg["name"],
        "split": pair["split"],
        "original_fixed": pair["fixed_image"].name,
        "original_moving": pair["moving_image"].name,
        "shape": list(fixed_norm.shape),
        "spacing": list(spacing),
        "fixed_foreground_ratio": fixed_fg_ratio,
        "moving_foreground_ratio": moving_fg_ratio,
        "fixed_intensity": intensity_stats(fixed_norm),
        "moving_intensity": intensity_stats(moving_norm),
        "processing_time_s": round(elapsed, 2),
        **meta_eval,
    }

    with open(pair_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Log file sizes
    total_size = sum(fp.stat().st_size for fp in pair_dir.iterdir()) / (1024 * 1024)
    logger.info(f"[pair_{pair_id}] Saved: {pair_dir.name}/ ({total_size:.1f} MB, {elapsed:.1f}s)")

    return meta


def main():
    parser = argparse.ArgumentParser(description="Preprocess L2R dataset")
    parser.add_argument("--config", required=True, help="Path to dataset YAML config")
    parser.add_argument("--cases", default="all", help="'all', N (first N), or comma-separated IDs")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    dataset_cfg = config["dataset"]
    raw_dir = Path(dataset_cfg["raw_dir"])
    output_dir = Path(dataset_cfg["output_dir"])

    # Set up logging
    logger = setup_logging(output_dir, "preprocess")

    # Discover and filter pairs
    all_pairs = discover_pairs(raw_dir, dataset_cfg)
    pairs = filter_pairs(all_pairs, args.cases)

    logger.info(f"Starting preprocessing: {dataset_cfg['name']} ({len(pairs)}/{len(all_pairs)} pairs)")
    logger.info(f"Config: {args.config}")
    logger.info(f"Output: {output_dir}")
    if args.cases != "all":
        logger.info(f"Case filter: {args.cases}")
    logger.info("---")

    # Save resolved config
    command = f"python -m src.preprocessing.preprocess --config {args.config} --cases {args.cases}"
    save_resolved_config(config, output_dir, command=command, overrides={"cases": args.cases})

    # Process all pairs
    t_start = time.time()
    all_meta = []
    warnings_count = 0

    for i, pair in enumerate(pairs):
        meta = process_pair(pair, config, output_dir, logger)
        all_meta.append(meta)
        logger.info("---")

    t_total = time.time() - t_start

    # Write pairs.json index
    pairs_index = [
        {"pair_id": m["pair_id"], "split": m["split"], "dir": f"pair_{m['pair_id']}"}
        for m in all_meta
    ]
    with open(output_dir / "pairs.json", "w") as f:
        json.dump(pairs_index, f, indent=2)

    # Summary
    logger.info(f"Preprocessing complete: {len(all_meta)}/{len(all_meta)} pairs")

    eval_type = dataset_cfg.get("evaluation", {}).get("type")
    if eval_type == "landmarks":
        tres = [m["initial_tre_mean"] for m in all_meta if "initial_tre_mean" in m]
        if tres:
            logger.info(
                f"Initial TRE summary: mean={np.mean(tres):.2f}mm, "
                f"range=[{np.min(tres):.2f}, {np.max(tres):.2f}]mm"
            )
    elif eval_type == "segmentation":
        dices = [m["initial_dice_mean"] for m in all_meta if "initial_dice_mean" in m]
        if dices:
            logger.info(
                f"Initial Dice summary: mean={np.mean(dices):.3f}, "
                f"range=[{np.min(dices):.3f}, {np.max(dices):.3f}]"
            )

    logger.info(f"Total time: {t_total:.0f}s ({t_total/len(all_meta):.1f}s/pair)")


if __name__ == "__main__":
    main()
