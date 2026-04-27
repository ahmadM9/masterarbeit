"""Step 3: Registration — features to displacement fields + evaluation metrics.

Usage:
    python -m src.registration.register \
        --config configs/datasets/nlst.yaml \
        --encoder configs/encoders/sam.yaml \
        --n-components 15 \
        --lambda-weight 0.5 \
        --cases 0001

    # Explicit feature path
    python -m src.registration.register \
        --config configs/datasets/nlst.yaml \
        --encoder configs/encoders/sam.yaml \
        --features sam__single_axis_z_gap1__bilinear/pca_15 \
        --lambda-weight 0.5

    # Cross-encoder features
    python -m src.registration.register \
        --config configs/datasets/nlst.yaml \
        --encoder configs/encoders/sam.yaml \
        --features-convex medsam__single_axis_z_gap1__bilinear/pca_12 \
        --features-adam sam__single_axis_z_gap1__bilinear/pca_15 \
        --lambda-weight 0.5
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from src.evaluation.metrics import (
    compute_tre, compute_dice, compute_hd95, compute_jacobian_metrics
)
from src.preprocessing.pairs import filter_pairs
from src.registration.optimizers import get_optimizer
from src.registration.warp import warp_landmarks, warp_labels
from src.utils.logging import setup_logging, save_resolved_config


def format_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS or MM:SS."""
    seconds = int(seconds)
    h, remainder = divmod(seconds, 3600)
    m, s = divmod(remainder, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def build_feature_slug(encoder_cfg: dict, n_components: int) -> str:
    """Build feature directory path from encoder config.

    Must match extract.py's path logic exactly.
    Handcrafted encoders: just '{name}' (no strategy/upsampling/pca)
    Neural encoders: '{name}__{strategy}_{axes}_gap{N}__{upsampling}/pca_{n_components}'
    """
    from src.feature_extraction.extract import build_feature_slug as _build_slug

    base_slug = _build_slug(encoder_cfg)

    if encoder_cfg["type"] == "handcrafted":
        return base_slug  # e.g., "mind" — no pca subdirectory
    return f"{base_slug}/pca_{n_components}"


def build_registration_slug(config: dict) -> str:
    """Build registration results directory slug."""
    adam_cfg = config["adam"]
    metric = adam_cfg["metric"]
    lam = adam_cfg["lambda_weight"]

    if metric == "lcc":
        w = adam_cfg["lcc_window"]
        return f"lcc_w{w}__lambda{lam}"
    return f"{metric}__lambda{lam}"


def load_features(features_dir: Path, pair_id: str) -> dict:
    """Load feature arrays for a pair.

    Returns dict with convex_fixed, convex_moving, adam_fixed, adam_moving.
    """
    npz_path = features_dir / f"pair_{pair_id}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Features not found: {npz_path}. Run 'make extract' first."
        )
    data = np.load(npz_path)
    return {
        "convex_fixed": data["convex_fixed"].astype(np.float32),
        "convex_moving": data["convex_moving"].astype(np.float32),
        "adam_fixed": data["adam_fixed"].astype(np.float32),
        "adam_moving": data["adam_moving"].astype(np.float32),
        "cls_fixed": data["cls_fixed"].astype(np.float32) if "cls_fixed" in data else None,
        "cls_moving": data["cls_moving"].astype(np.float32) if "cls_moving" in data else None,
    }


def evaluate_pair(
    displacement: np.ndarray,
    eval_data: dict,
    dataset_cfg: dict,
    logger,
    pair_id: str,
) -> dict:
    """Evaluate registration result for a single pair.

    Args:
        displacement: (3, H, W, D) displacement field
        eval_data: Loaded eval.npz contents
        dataset_cfg: Dataset config dict
        logger: Logger instance
        pair_id: Pair ID for logging

    Returns:
        Dict with all metrics
    """
    spacing = np.array(dataset_cfg["spacing"])
    eval_type = dataset_cfg["evaluation"]["type"]
    metrics = {}

    if eval_type == "landmarks":
        kp_fixed = eval_data["landmarks_fixed"]
        kp_moving = eval_data["landmarks_moving"]
        kp_moving_warped = warp_landmarks(kp_moving, displacement)
        tre = compute_tre(kp_fixed, kp_moving_warped, spacing)

        metrics["tre_mean"] = float(tre.mean())
        metrics["tre_std"] = float(tre.std())
        metrics["tre_median"] = float(np.median(tre))
        metrics["tre_max"] = float(tre.max())
        metrics["tre_per_landmark"] = tre.tolist()

        logger.info(
            f"  [pair_{pair_id}] TRE: {tre.mean():.2f} mm "
            f"(std={tre.std():.2f}, max={tre.max():.2f})"
        )

    elif eval_type == "segmentation":
        label_values = eval_data["label_values"].tolist() if "label_values" in eval_data else [1, 2, 3, 4]
        labels_fixed = eval_data["labels_fixed"]
        labels_moving = eval_data["labels_moving"]
        labels_moving_warped = warp_labels(labels_moving, displacement)

        dice = compute_dice(labels_fixed, labels_moving_warped, label_values)
        hd95 = compute_hd95(labels_fixed, labels_moving_warped, spacing, label_values)

        dice_mean = float(np.nanmean(list(dice.values())))
        hd95_finite = [v for v in hd95.values() if np.isfinite(v)]
        hd95_mean = float(np.mean(hd95_finite)) if hd95_finite else float("inf")

        metrics["dice_mean"] = dice_mean
        metrics["dice_per_organ"] = {str(k): v for k, v in dice.items()}
        metrics["hd95_mean"] = hd95_mean
        metrics["hd95_per_organ"] = {str(k): v for k, v in hd95.items()}

        logger.info(
            f"  [pair_{pair_id}] Dice: {dice_mean:.3f}, HD95: {hd95_mean:.1f} mm"
        )

    # Jacobian metrics
    jac = compute_jacobian_metrics(displacement)
    metrics["sd_log_j"] = jac["sd_log_j"]
    metrics["pct_neg_jac"] = jac["pct_neg_jac"]

    logger.info(
        f"  [pair_{pair_id}] sdLogJ: {jac['sd_log_j']:.3f}, "
        f"negJac: {jac['pct_neg_jac']:.2f}%"
    )

    return metrics


def process_pair(
    pair_id: str,
    features: dict,
    eval_data: dict,
    optimizer_fn,
    reg_config: dict,
    dataset_cfg: dict,
    output_dir: Path,
    logger,
    device: str = "cuda",
    save_warped: bool = False,
    init_disp: np.ndarray = None,
) -> dict:
    """Register and evaluate a single pair."""
    t0 = time.time()
    pair_dir = output_dir / f"pair_{pair_id}"
    pair_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[pair_{pair_id}] Registering...")

    # Run optimizer
    if init_disp is not None:
        displacement = optimizer_fn(
            features["convex_fixed"], features["convex_moving"],
            features["adam_fixed"], features["adam_moving"],
            reg_config, device=device, init_disp=init_disp,
        )
    else:
        displacement = optimizer_fn(
            features["convex_fixed"], features["convex_moving"],
            features["adam_fixed"], features["adam_moving"],
            reg_config, device=device,
        )

    t_reg = time.time() - t0

    # Evaluate
    t_eval = time.time()
    metrics = evaluate_pair(displacement, eval_data, dataset_cfg, logger, pair_id)
    t_eval = time.time() - t_eval

    elapsed = time.time() - t0
    metrics["pair_id"] = pair_id
    metrics["runtime_registration"] = format_time(t_reg)
    metrics["runtime_eval"] = format_time(t_eval)
    metrics["runtime_total"] = format_time(elapsed)

    # Save displacement
    np.savez_compressed(pair_dir / "displacement.npz", displacement=displacement)

    # Save metrics
    with open(pair_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    # Optionally save warped volume
    if save_warped:
        from src.registration.warp import warp_volume
        preprocessed_dir = Path(dataset_cfg["output_dir"]) / f"pair_{pair_id}"
        if (preprocessed_dir / "moving.npz").exists():
            moving_vol = np.load(preprocessed_dir / "moving.npz")["volume"]
            warped = warp_volume(moving_vol, displacement)
            np.savez_compressed(pair_dir / "warped_moving.npz", volume=warped)

    file_size = sum(f.stat().st_size for f in pair_dir.iterdir()) / (1024 * 1024)
    logger.info(f"  [pair_{pair_id}] Saved ({file_size:.1f} MB, total={format_time(elapsed)})")

    return metrics


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Register image pairs using extracted features")
    parser.add_argument("--config", required=True, help="Path to dataset YAML config")
    parser.add_argument("--encoder", required=True, help="Path to encoder YAML config")
    parser.add_argument("--n-components", type=int, default=None)
    parser.add_argument("--lambda-weight", type=float, default=None, help="Override lambda")
    parser.add_argument("--metric", default=None, help="Override similarity metric (ssd/lcc)")
    parser.add_argument("--lcc-window", type=int, default=None, help="Override LCC window size")
    parser.add_argument("--cases", default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-warped", default="false")
    parser.add_argument("--features", default=None, help="Explicit feature path (relative to data/features/{dataset}/)")
    parser.add_argument("--features-convex", default=None, help="Convex stage feature path")
    parser.add_argument("--features-adam", default=None, help="Adam stage feature path")
    args = parser.parse_args()

    # Load configs
    with open(args.config) as f:
        dataset_config = yaml.safe_load(f)
    with open(args.encoder) as f:
        encoder_config = yaml.safe_load(f)

    dataset_cfg = dataset_config["dataset"]
    encoder_cfg = encoder_config["encoder"]
    reg_config = encoder_cfg["registration"]

    # Apply overrides (adam section is required and must already exist)
    if args.lambda_weight is not None:
        reg_config["adam"]["lambda_weight"] = args.lambda_weight
    if args.metric is not None:
        reg_config["adam"]["metric"] = args.metric
    if args.lcc_window is not None:
        reg_config["adam"]["lcc_window"] = args.lcc_window

    n_components = args.n_components
    if n_components is None:
        n_components = encoder_cfg["stages"]["convex"]["pca"]["n_components"]

    save_warped = args.save_warped.lower() == "true"

    # Resolve feature paths
    features_base = Path("data/features") / dataset_cfg["name"]

    if args.features_convex and args.features_adam:
        # Cross-encoder mode
        features_dir_convex = features_base / args.features_convex
        features_dir_adam = features_base / args.features_adam
        cross_encoder = True
        feature_slug = f"mix__{args.features_convex.replace('/', '_')}__{args.features_adam.replace('/', '_')}"
    elif args.features:
        # Explicit single path
        features_dir_convex = features_base / args.features
        features_dir_adam = features_dir_convex
        cross_encoder = False
        feature_slug = args.features.replace("/", "__")
    else:
        # Auto-resolve from encoder config
        feat_slug = build_feature_slug(encoder_cfg, n_components)
        features_dir_convex = features_base / feat_slug
        features_dir_adam = features_dir_convex
        cross_encoder = False
        feature_slug = feat_slug.replace("/", "__")

    # Build output path
    reg_slug = build_registration_slug(reg_config)
    results_base = Path("data/results") / dataset_cfg["name"]
    output_dir = results_base / feature_slug / reg_slug

    # Set up logging
    log_dir = output_dir
    logger = setup_logging(log_dir, "register")

    # Load pairs
    preprocessed_dir = Path(dataset_cfg["output_dir"])
    pairs_json = preprocessed_dir / "pairs.json"
    if not pairs_json.exists():
        logger.error(f"pairs.json not found: {pairs_json}. Run 'make preprocess' first.")
        return

    with open(pairs_json) as f:
        all_pairs = json.load(f)
    pairs = filter_pairs(
        [{"pair_id": p["pair_id"], "split": p.get("split", "train")} for p in all_pairs],
        args.cases
    )

    # Log setup
    optimizer_name = reg_config["optimizer"]
    logger.info(f"Registration: {optimizer_name} on {dataset_cfg['name']}")
    logger.info(f"  Features (convex): {features_dir_convex}")
    if cross_encoder:
        logger.info(f"  Features (adam):   {features_dir_adam}")
    logger.info(f"  Lambda: {reg_config['adam']['lambda_weight']}")
    logger.info(f"  Metric: {reg_config['adam']['metric']}")
    logger.info(f"  Output: {output_dir}")
    logger.info(f"  Pairs: {len(pairs)}/{len(all_pairs)}")
    logger.info("---")

    # Load encoder config from feature extraction run_config (the config that
    # actually produced these features), not from the current YAML which may
    # have changed since extraction. Fall back to current YAML if not found.
    feat_run_config_path = features_dir_convex.parent / "run_config.json"
    if not feat_run_config_path.exists():
        # Features might be directly in the dir (e.g., MIND with no PCA subdir)
        feat_run_config_path = features_dir_convex / "run_config.json"
    if feat_run_config_path.exists():
        with open(feat_run_config_path) as f:
            feat_run_config = json.load(f)
        encoder_cfg_from_features = feat_run_config.get("config", {}).get("encoder", encoder_cfg)
    else:
        encoder_cfg_from_features = encoder_cfg
        logger.warning("Feature run_config.json not found — using current YAML for encoder config snapshot")

    # Save resolved config
    resolved = {
        "dataset": dataset_cfg,
        "encoder_from_features": encoder_cfg_from_features,
        "registration": reg_config,
        "n_components": n_components,
        "features_convex": str(features_dir_convex),
        "features_adam": str(features_dir_adam),
        "cross_encoder": cross_encoder,
    }
    command = f"python -m src.registration.register --config {args.config} --encoder {args.encoder}"
    save_resolved_config(resolved, output_dir, command=command,
                         overrides={"lambda": args.lambda_weight, "metric": args.metric, "cases": args.cases})

    # Get optimizer
    optimizer_fn = get_optimizer(optimizer_name)

    # Handle CLS initialization for adam_only
    init_method = reg_config["initialization"]

    # Process pairs
    t_start = time.time()
    all_metrics = []

    for pair_info in pairs:
        pair_id = pair_info["pair_id"]

        # Load features
        try:
            if cross_encoder:
                feat_convex = load_features(features_dir_convex, pair_id)
                feat_adam = load_features(features_dir_adam, pair_id)
                features = {
                    "convex_fixed": feat_convex["convex_fixed"],
                    "convex_moving": feat_convex["convex_moving"],
                    "adam_fixed": feat_adam["adam_fixed"],
                    "adam_moving": feat_adam["adam_moving"],
                    "cls_fixed": feat_convex.get("cls_fixed") if feat_convex.get("cls_fixed") is not None else feat_adam.get("cls_fixed"),
                    "cls_moving": feat_convex.get("cls_moving") if feat_convex.get("cls_moving") is not None else feat_adam.get("cls_moving"),
                }
            else:
                features = load_features(features_dir_convex, pair_id)
        except FileNotFoundError as e:
            logger.error(str(e))
            continue

        # Load eval data
        eval_path = preprocessed_dir / f"pair_{pair_id}" / "eval.npz"
        if not eval_path.exists():
            logger.warning(f"[pair_{pair_id}] eval.npz not found, skipping evaluation")
            eval_data = {}
        else:
            eval_data = dict(np.load(eval_path, allow_pickle=True))

        # Handle CLS initialization
        init_disp = None
        if optimizer_name == "adam_only" and init_method == "cls_slice_match":
            if features.get("cls_fixed") is not None:
                from src.registration.initialization.cls_slice_match import cls_slice_match
                cls_cfg = reg_config["cls"]
                volume_shape = tuple(dataset_cfg["shape"])
                init_disp = cls_slice_match(
                    features["cls_fixed"], features["cls_moving"],
                    n_matches=cls_cfg["n_matches"],
                    volume_shape=volume_shape,
                )
                logger.info(f"  [pair_{pair_id}] CLS init: z-shift={init_disp[2, 0, 0, 0]:.1f} slices")
            else:
                logger.warning(f"  [pair_{pair_id}] CLS tokens not available, using identity init")

        metrics = process_pair(
            pair_id, features, eval_data, optimizer_fn, reg_config,
            dataset_cfg, output_dir, logger,
            device=args.device, save_warped=save_warped, init_disp=init_disp,
        )
        all_metrics.append(metrics)
        logger.info("---")

    t_total = time.time() - t_start

    # Write summary
    eval_type = dataset_cfg["evaluation"]["type"]
    summary = {"n_pairs": len(all_metrics)}

    if eval_type == "landmarks":
        tres = [m["tre_mean"] for m in all_metrics if "tre_mean" in m]
        if tres:
            summary["tre_mean"] = float(np.mean(tres))
            summary["tre_std"] = float(np.std(tres))
            summary["tre_per_pair"] = {m["pair_id"]: m["tre_mean"] for m in all_metrics if "tre_mean" in m}
    elif eval_type == "segmentation":
        dices = [m["dice_mean"] for m in all_metrics if "dice_mean" in m]
        if dices:
            summary["dice_mean"] = float(np.mean(dices))
            summary["dice_std"] = float(np.std(dices))
            summary["dice_per_pair"] = {m["pair_id"]: m["dice_mean"] for m in all_metrics if "dice_mean" in m}

    sdlogjs = [m["sd_log_j"] for m in all_metrics if "sd_log_j" in m]
    negjacs = [m["pct_neg_jac"] for m in all_metrics if "pct_neg_jac" in m]
    if sdlogjs:
        summary["sd_log_j_mean"] = float(np.mean(sdlogjs))
    if negjacs:
        summary["pct_neg_jac_mean"] = float(np.mean(negjacs))
    summary["runtime_total"] = format_time(t_total)

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Log summary
    logger.info(f"Registration complete: {len(all_metrics)} pairs")
    if eval_type == "landmarks" and "tre_mean" in summary:
        logger.info(f"  TRE: {summary['tre_mean']:.2f} +/- {summary.get('tre_std', 0):.2f} mm")
    elif eval_type == "segmentation" and "dice_mean" in summary:
        logger.info(f"  Dice: {summary['dice_mean']:.3f} +/- {summary.get('dice_std', 0):.3f}")
    if "sd_log_j_mean" in summary:
        logger.info(f"  sdLogJ: {summary['sd_log_j_mean']:.3f}, negJac: {summary.get('pct_neg_jac_mean', 0):.2f}%")
    logger.info(f"  Total time: {format_time(t_total)}")


if __name__ == "__main__":
    main()
