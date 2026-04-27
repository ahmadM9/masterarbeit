"""Step 2: Feature Extraction — preprocessed volumes to PCA-reduced, upsampled feature maps.

Usage:
    python -m src.feature_extraction.extract \
        --config configs/datasets/nlst.yaml \
        --encoder configs/encoders/sam.yaml \
        --n-components 15 \
        --cases 0001
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

from src.feature_extraction.pca import apply_joint_pca
from src.feature_extraction.strategies.single_axis import extract_single_axis
from src.feature_extraction.upsampling import get_upsampler
from src.feature_extraction.upsampling.anyup import fused_anyup_upsample_pca
from src.preprocessing.pairs import filter_pairs
from src.utils.logging import setup_logging, save_resolved_config, get_environment_info


def format_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS or MM:SS."""
    seconds = int(seconds)
    h, remainder = divmod(seconds, 3600)
    m, s = divmod(remainder, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# ==============================================================================
# ENCODER LOADING
# ==============================================================================

def load_encoder(encoder_config: dict, device: str = "cuda"):
    """Instantiate and load an encoder from config.

    Args:
        encoder_config: The 'encoder' section from encoder YAML
        device: torch device

    Returns:
        Loaded encoder instance
    """
    enc_type = encoder_config["type"]
    name = encoder_config["name"]

    if enc_type == "handcrafted":
        from src.feature_extraction.encoders.mind import MINDEncoder
        encoder = MINDEncoder(encoder_config, device=device)
    elif name == "sam":
        from src.feature_extraction.encoders.sam import SAMEncoder
        encoder = SAMEncoder(encoder_config, device=device)
    elif name == "medsam":
        from src.feature_extraction.encoders.medsam import MedSAMEncoder
        encoder = MedSAMEncoder(encoder_config, device=device)
    elif name == "medsam2":
        from src.feature_extraction.encoders.medsam2 import MedSAM2Encoder
        encoder = MedSAM2Encoder(encoder_config, device=device)
    elif name == "dinov2":
        from src.feature_extraction.encoders.dinov2 import DINOv2Encoder
        encoder = DINOv2Encoder(encoder_config, device=device)
    elif name == "dinov3":
        from src.feature_extraction.encoders.dinov3 import DINOv3Encoder
        encoder = DINOv3Encoder(encoder_config, device=device)
    else:
        raise ValueError(f"Unknown encoder: {name}")

    encoder.load_model()
    return encoder


def get_checkpoint_md5(path: str) -> str:
    """Compute MD5 hash of a checkpoint file (first 1MB for speed)."""
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read(1024 * 1024)).hexdigest()
    except (FileNotFoundError, TypeError):
        return "N/A"


# ==============================================================================
# SLUG GENERATION
# ==============================================================================

def build_feature_slug(encoder_config: dict) -> str:
    """Build directory slug from encoder config.

    Format: {encoder}__{strategy}_{axes}_gap{N}__{upsampling}
    Example: sam__single_axis_z_gap1__bilinear
    Handcrafted: mind (no strategy/upsampling details)
    """
    enc = encoder_config
    name = enc["name"]

    if enc["type"] == "handcrafted":
        return name  # Just "mind" — no encoding strategy or upsampling

    encoding = enc["encoding"]
    strategy = encoding["strategy"]
    axes = "".join(encoding["axes"])
    gap = encoding["gap"]
    upsampling = enc["stages"]["convex"]["upsampling"]["method"]
    pipeline_order = enc["stages"]["convex"]["upsampling"]["pipeline_order"]
    norm = enc["input"]["normalization"]

    # When pipeline_order is upsample_first (AnyUp paper-aligned mode), tag the slug
    # so it doesn't collide with the pca_first output of the same upsampling method.
    # fused_upsample_pca produces the same output semantics (AnyUp on raw features +
    # joint PCA projection) and shares the same slug tag for directory compatibility
    # with existing L2R anyup_upfirst runs.
    if pipeline_order in ("upsample_first", "fused_upsample_pca"):
        upsampling = f"{upsampling}_upfirst"

    # Include input size to distinguish different resolutions
    input_size = enc["input"]["size"]
    if input_size is not None and len(input_size) == 2:
        size_tag = f"__res{input_size[0]}x{input_size[1]}"
    else:
        size_tag = ""

    slug = f"{name}__{strategy}_{axes}_gap{gap}__{upsampling}{size_tag}"

    # Include FPN level when present (MedSAM2 only — genuinely optional feature flag)
    if "fpn_level" in enc["architecture"]:
        slug += f"__fpn{enc['architecture']['fpn_level']}"

    if norm != "none":
        slug += f"__norm_{norm}"
    return slug


# ==============================================================================
# PAIR PROCESSING
# ==============================================================================

def process_pair(
    pair_dir: Path,
    encoder,
    encoder_config: dict,
    n_components: int,
    output_dir: Path,
    pair_id: str,
    logger,
) -> dict:
    """Extract features for a single pair.

    Args:
        pair_dir: Path to preprocessed pair directory
        encoder: Loaded encoder instance
        encoder_config: Encoder config dict
        n_components: PCA components
        output_dir: Where to save features (e.g., data/features/nlst/sam__single_z.../pca_15/)
        pair_id: Pair identifier for logging
        logger: Logger instance

    Returns:
        Dict with extraction stats
    """
    t0 = time.time()

    # Load preprocessed volumes
    fixed_data = np.load(pair_dir / "fixed.npz")
    moving_data = np.load(pair_dir / "moving.npz")
    fixed_volume = fixed_data["volume"]
    moving_volume = moving_data["volume"]
    fixed_mask = fixed_data["mask"]
    moving_mask = moving_data["mask"]

    target_shape = fixed_volume.shape  # Full image resolution
    encoding_cfg = encoder_config["encoding"]
    is_handcrafted = encoder_config["type"] == "handcrafted"

    # --- Handle handcrafted encoders (MIND) separately ---
    if is_handcrafted:
        logger.info(f"[pair_{pair_id}] Computing {encoder.name} features (handcrafted, 3D)...")
        t_enc = time.time()
        fixed_features = encoder.extract_volume(fixed_volume)   # (H, W, D, C)
        moving_features = encoder.extract_volume(moving_volume)  # (H, W, D, C)
        t_enc_total = time.time() - t_enc

        logger.info(
            f"[pair_{pair_id}] Features: {fixed_features.shape}, "
            f"encoding={format_time(t_enc_total)}"
        )

        # No PCA, no upsampling — save directly
        output_arrays = {
            "convex_fixed": fixed_features.astype(np.float16),
            "convex_moving": moving_features.astype(np.float16),
            "adam_fixed": fixed_features.astype(np.float16),
            "adam_moving": moving_features.astype(np.float16),
        }

        # Save
        output_dir.mkdir(parents=True, exist_ok=True)
        npz_path = output_dir / f"pair_{pair_id}.npz"
        np.savez_compressed(npz_path, **output_arrays)

        elapsed = time.time() - t0
        file_size = npz_path.stat().st_size / (1024 * 1024)
        logger.info(
            f"[pair_{pair_id}] Saved: {npz_path.name} ({file_size:.1f} MB, "
            f"encoding={format_time(t_enc_total)}, total={format_time(elapsed)})"
        )

        return {
            "pair_id": pair_id,
            "encoding_time_s": round(t_enc_total, 2),
            "total_time_s": round(time.time() - t0, 2),
            "file_size_mb": round(file_size, 1),
            "pca_stats": {},
        }

    # --- Neural encoder path ---
    logger.info(f"[pair_{pair_id}] Encoding fixed...")
    t_enc = time.time()
    fixed_raw, fixed_cls = extract_single_axis(
        fixed_volume, encoder,
        axis=encoding_cfg["axes"][0],
        gap=encoding_cfg["gap"],
        skip_uniform=encoding_cfg["skip_uniform"],
        extract_cls=encoding_cfg["extract_cls"],
    )
    logger.info(f"[pair_{pair_id}] Encoding moving...")
    moving_raw, moving_cls = extract_single_axis(
        moving_volume, encoder,
        axis=encoding_cfg["axes"][0],
        gap=encoding_cfg["gap"],
        skip_uniform=encoding_cfg["skip_uniform"],
        extract_cls=encoding_cfg["extract_cls"],
    )
    t_enc_total = time.time() - t_enc

    logger.debug(
        f"[pair_{pair_id}] Raw features: fixed={fixed_raw.shape}, moving={moving_raw.shape}, "
        f"encoding time={format_time(t_enc_total)}"
    )

    # --- Process stages (convex, adam) with PCA reuse ---
    output_arrays = {}
    pca_stats = {}

    convex_cfg = encoder_config["stages"]["convex"]
    adam_cfg = encoder_config["stages"]["adam"]
    stages_identical = (convex_cfg == adam_cfg)

    if stages_identical:
        logger.info(f"[pair_{pair_id}] Convex and adam configs identical — computing PCA once")

    stages_to_process = ["convex"] if stages_identical else ["convex", "adam"]
    cached_results = {}

    for stage_name in stages_to_process:
        stage_cfg = encoder_config["stages"][stage_name]
        pca_cfg = stage_cfg["pca"]
        up_cfg = stage_cfg["upsampling"]
        pipeline_order = up_cfg["pipeline_order"]

        # Forward all YAML upsampling kwargs (e.g. alpha, q_chunk_size, radius, epsilon)
        # to the upsampler. Keys 'method' and 'pipeline_order' are consumed by extract.py.
        up_kwargs = {k: v for k, v in up_cfg.items() if k not in ("method", "pipeline_order")}

        if pipeline_order == "pca_first":
            logger.info(f"[pair_{pair_id}] [{stage_name}] PCA ({n_components} components)...")
            t_pca = time.time()
            pca_fixed, pca_moving, stats = apply_joint_pca(
                fixed_raw, moving_raw,
                fixed_mask, moving_mask,
                n_components=n_components,
                mask_threshold=pca_cfg["mask_threshold"],
                solver=pca_cfg["solver"],
                random_state=pca_cfg["random_state"],
            )
            t_pca = time.time() - t_pca

            logger.info(f"[pair_{pair_id}] [{stage_name}] Upsampling ({up_cfg['method']})...")
            t_up = time.time()
            upsampler = get_upsampler(up_cfg["method"], **up_kwargs)
            logger.info(f"[pair_{pair_id}] [{stage_name}]   fixed (1/2)...")
            up_fixed = upsampler(pca_fixed, target_shape, image=fixed_volume)
            logger.info(f"[pair_{pair_id}] [{stage_name}]   moving (2/2)...")
            up_moving = upsampler(pca_moving, target_shape, image=moving_volume)
            t_up = time.time() - t_up

        elif pipeline_order == "upsample_first":
            logger.info(f"[pair_{pair_id}] [{stage_name}] Upsampling ({up_cfg['method']}) on raw features...")
            t_up = time.time()
            upsampler = get_upsampler(up_cfg["method"], **up_kwargs)
            logger.info(f"[pair_{pair_id}] [{stage_name}]   fixed (1/2)...")
            up_raw_fixed = upsampler(fixed_raw, target_shape, image=fixed_volume)
            logger.info(f"[pair_{pair_id}] [{stage_name}]   moving (2/2)...")
            up_raw_moving = upsampler(moving_raw, target_shape, image=moving_volume)
            t_up = time.time() - t_up

            logger.info(f"[pair_{pair_id}] [{stage_name}] PCA ({n_components} components) on upsampled...")
            t_pca = time.time()
            up_fixed, up_moving, stats = apply_joint_pca(
                up_raw_fixed, up_raw_moving,
                fixed_mask, moving_mask,
                n_components=n_components,
                mask_threshold=pca_cfg["mask_threshold"],
                solver=pca_cfg["solver"],
                random_state=pca_cfg["random_state"],
            )
            t_pca = time.time() - t_pca

        elif pipeline_order == "fused_upsample_pca":
            if up_cfg["method"] != "anyup":
                raise ValueError(
                    f"fused_upsample_pca is only supported for method=anyup, "
                    f"got method={up_cfg['method']!r}"
                )
            logger.info(f"[pair_{pair_id}] [{stage_name}] Fused AnyUp upsample + joint PCA "
                        f"({n_components} components) on raw features...")
            t_fused = time.time()
            up_fixed, up_moving, stats = fused_anyup_upsample_pca(
                fixed_raw, moving_raw, target_shape,
                image_fixed=fixed_volume, image_moving=moving_volume,
                mask_fixed=fixed_mask, mask_moving=moving_mask,
                n_components=n_components,
                mask_threshold=pca_cfg["mask_threshold"],
                solver=pca_cfg["solver"],
                random_state=pca_cfg["random_state"],
                q_chunk_size=up_cfg["q_chunk_size"],
                max_fit_samples=pca_cfg.get("max_fit_samples", 2_000_000),
                logger=logger,
            )
            t_up = time.time() - t_fused  # fused = upsample + PCA combined
            t_pca = 0.0

        else:
            raise ValueError(
                f"Unknown pipeline_order: {pipeline_order!r}. "
                f"Expected one of: pca_first, upsample_first, fused_upsample_pca"
            )

        cached_results[stage_name] = (up_fixed, up_moving, stats)
        logger.debug(
            f"[pair_{pair_id}] [{stage_name}] PCA: {format_time(t_pca)}, "
            f"Upsample: {format_time(t_up)}, output shape={up_fixed.shape}"
        )

    # If stages identical, reuse convex results for adam
    if stages_identical:
        cached_results["adam"] = cached_results["convex"]

    for stage_name in ["convex", "adam"]:
        up_fixed, up_moving, stats = cached_results[stage_name]
        output_arrays[f"{stage_name}_fixed"] = up_fixed.astype(np.float16)
        output_arrays[f"{stage_name}_moving"] = up_moving.astype(np.float16)
        pca_stats[stage_name] = stats

    # Add PCA explained variance
    output_arrays["pca_explained_variance"] = np.array(
        pca_stats["convex"]["explained_variance_ratio"], dtype=np.float32
    )

    # Add CLS tokens if extracted
    if fixed_cls is not None:
        output_arrays["cls_fixed"] = fixed_cls.astype(np.float16)
        output_arrays["cls_moving"] = moving_cls.astype(np.float16)

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / f"pair_{pair_id}.npz"
    np.savez_compressed(npz_path, **output_arrays)

    elapsed = time.time() - t0
    file_size = npz_path.stat().st_size / (1024 * 1024)
    logger.info(
        f"[pair_{pair_id}] Saved: {npz_path.name} ({file_size:.1f} MB, "
        f"encoding={format_time(t_enc_total)}, total={format_time(elapsed)})"
    )

    return {
        "pair_id": pair_id,
        "encoding_time_s": round(t_enc_total, 2),
        "total_time_s": round(elapsed, 2),
        "file_size_mb": round(file_size, 1),
        "pca_stats": pca_stats,
    }


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Extract features from preprocessed volumes")
    parser.add_argument("--config", required=True, help="Path to dataset YAML config")
    parser.add_argument("--encoder", required=True, help="Path to encoder YAML config")
    parser.add_argument("--n-components", type=int, default=None, help="Override PCA components")
    parser.add_argument("--cases", default="all", help="Case filter (all, N, or comma-separated IDs)")
    parser.add_argument("--device", default="cuda", help="torch device")
    args = parser.parse_args()

    # Load configs
    with open(args.config) as f:
        dataset_config = yaml.safe_load(f)
    with open(args.encoder) as f:
        encoder_config = yaml.safe_load(f)

    dataset_cfg = dataset_config["dataset"]
    encoder_cfg = encoder_config["encoder"]

    # Apply n_components override
    is_handcrafted = encoder_cfg["type"] == "handcrafted"
    n_components = args.n_components
    if n_components is None and not is_handcrafted:
        n_components = encoder_cfg["stages"]["convex"]["pca"]["n_components"]

    # Build output path
    preprocessed_dir = Path(dataset_cfg["output_dir"])
    features_base = Path("data/features") / dataset_cfg["name"]
    slug = build_feature_slug(encoder_cfg)
    if is_handcrafted:
        output_dir = features_base / slug  # No PCA subdirectory for handcrafted
    else:
        pca_slug = f"pca_{n_components}"
        output_dir = features_base / slug / pca_slug

    # Set up logging
    log_dir = features_base / slug
    logger = setup_logging(log_dir, "extract")

    # Load pairs from preprocessed output
    pairs_json = preprocessed_dir / "pairs.json"
    if not pairs_json.exists():
        logger.error(f"pairs.json not found at {pairs_json}. Run 'make preprocess' first.")
        return

    with open(pairs_json) as f:
        all_pairs = json.load(f)

    # Filter
    pairs = filter_pairs(
        [{"pair_id": p["pair_id"], "split": p.get("split", "train")} for p in all_pairs],
        args.cases
    )

    # Log setup
    logger.info(f"Feature extraction: {encoder_cfg['name']} on {dataset_cfg['name']}")
    logger.info(f"  Encoder: {args.encoder}")
    logger.info(f"  Strategy: {encoder_cfg['encoding']['strategy']}, "
                f"gap={encoder_cfg['encoding']['gap']}")
    logger.info(f"  PCA: {n_components} components")
    logger.info(f"  Output: {output_dir}")
    logger.info(f"  Pairs: {len(pairs)}/{len(all_pairs)}")
    logger.info("---")

    # Save resolved config (unwrap YAML top-level keys to avoid double nesting)
    # Only save encoder keys relevant to feature extraction — exclude registration config
    # checkpoint is optional — handcrafted encoders (MIND) don't have one
    checkpoint_path = encoder_cfg.get("checkpoint") or ""
    encoder_cfg_extract = {k: v for k, v in encoder_cfg.items() if k != "registration"}
    resolved = {
        "dataset": dataset_cfg,
        "encoder": encoder_cfg_extract,
        "n_components": n_components,
        "checkpoint_md5": get_checkpoint_md5(checkpoint_path),
    }
    command = (f"python -m src.feature_extraction.extract --config {args.config} "
               f"--encoder {args.encoder} --n-components {n_components} --cases {args.cases}")
    save_resolved_config(resolved, log_dir, command=command,
                         overrides={"n_components": n_components, "cases": args.cases})

    # Load encoder
    logger.info(f"Loading encoder: {encoder_cfg['name']}...")
    encoder = load_encoder(encoder_cfg, device=args.device)
    logger.info(f"  {encoder}")

    # Process pairs
    t_start = time.time()
    all_stats = []

    for pair_info in pairs:
        pair_id = pair_info["pair_id"]
        pair_dir = preprocessed_dir / f"pair_{pair_id}"

        if not pair_dir.exists():
            logger.warning(f"[pair_{pair_id}] Preprocessed directory not found, skipping")
            continue

        stats = process_pair(
            pair_dir, encoder, encoder_cfg, n_components,
            output_dir, pair_id, logger
        )
        all_stats.append(stats)
        logger.info("---")

    t_total = time.time() - t_start

    # Summary
    logger.info(f"Extraction complete: {len(all_stats)} pairs")
    if all_stats:
        enc_times = [s["encoding_time_s"] for s in all_stats]
        logger.info(f"  Encoding time: mean={format_time(np.mean(enc_times))}, "
                    f"total={format_time(np.sum(enc_times))}")
        logger.info(f"  Total time: {format_time(t_total)} "
                    f"({format_time(np.mean([s['total_time_s'] for s in all_stats]))}/pair)")

        # Report PCA variance from first pair (skip for handcrafted encoders)
        pca_stats = all_stats[0].get("pca_stats", {})
        if pca_stats and "convex" in pca_stats:
            var = pca_stats["convex"]["total_variance_explained"]
            logger.info(f"  PCA variance explained: {var*100:.1f}%")


if __name__ == "__main__":
    main()
