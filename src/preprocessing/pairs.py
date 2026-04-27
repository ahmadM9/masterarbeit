"""Discover and validate image pairs from pairs.csv in raw dataset directory."""

import csv
from pathlib import Path
from typing import List, Dict


def discover_pairs(raw_dir: Path, config: dict) -> List[Dict]:
    """Read pairs from pairs.csv in the raw dataset directory.

    The CSV is the single source of truth for which pairs to process.
    Only pairs listed in the CSV will be preprocessed.

    Expected CSV format:
        NLST:  pair_id,fixed,moving
        L2R:   pair_id,fixed,moving,split

    Paths in CSV are relative to raw_dir.

    Args:
        raw_dir: Path to raw dataset directory (e.g., data/raw/NLST)
        config: Dataset config dict (the 'dataset' section from YAML)

    Returns:
        List of pair dicts, each with:
            pair_id, split, fixed_image, moving_image,
            fixed_mask, moving_mask, eval_fixed, eval_moving
    """
    raw_dir = Path(raw_dir)
    pairs_csv = raw_dir / "pairs.csv"

    if not pairs_csv.exists():
        raise FileNotFoundError(
            f"pairs.csv not found in {raw_dir}. "
            f"Create it with columns: pair_id,fixed,moving[,split]"
        )

    pairs = []
    with open(pairs_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            pair_id = row["pair_id"]
            fixed_path = raw_dir / row["fixed"]
            moving_path = raw_dir / row["moving"]
            split = row.get("split", "train")

            # Derive case_id from the fixed filename
            case_id = fixed_path.stem.replace("_0000", "")

            pair = {
                "pair_id": pair_id,
                "case_id": case_id,
                "split": split,
                "fixed_image": fixed_path,
                "moving_image": moving_path,
                "fixed_mask": None,
                "moving_mask": None,
                "eval_fixed": None,
                "eval_moving": None,
            }

            # Resolve mask paths
            masks_cfg = config.get("masks", {})
            if masks_cfg.get("source") == "provided":
                mask_dir_key = "train_dir" if split == "train" else "test_dir"
                mask_dir_name = masks_cfg.get(mask_dir_key, masks_cfg.get("train_dir"))
                if mask_dir_name:
                    mask_dir = raw_dir / mask_dir_name
                    pair["fixed_mask"] = mask_dir / fixed_path.name
                    pair["moving_mask"] = mask_dir / moving_path.name

            # Resolve evaluation data paths
            eval_cfg = config.get("evaluation", {})
            eval_type = eval_cfg.get("type")
            if eval_type == "landmarks":
                eval_dir = raw_dir / eval_cfg.get("train_dir", "")
                pair["eval_fixed"] = eval_dir / fixed_path.name.replace(".nii.gz", ".csv")
                pair["eval_moving"] = eval_dir / moving_path.name.replace(".nii.gz", ".csv")
            elif eval_type == "segmentation":
                eval_dir_key = "train_dir" if split == "train" else "test_dir"
                eval_dir_name = eval_cfg.get(eval_dir_key)
                if eval_dir_name:
                    eval_dir = raw_dir / eval_dir_name
                    pair["eval_fixed"] = eval_dir / fixed_path.name
                    pair["eval_moving"] = eval_dir / moving_path.name

            pairs.append(pair)

    return pairs


def filter_pairs(pairs: List[Dict], cases: str) -> List[Dict]:
    """Filter pairs by case specification.

    Args:
        pairs: Full list of pairs from discover_pairs()
        cases: One of:
            'all' — return all pairs
            '0024' — return the single pair with this ID (matches pair_id first)
            '10' — return first 10 pairs (integer fallback, only if not a pair_id)
            '0001,0002,0003' — return specific pair IDs

    Returns:
        Filtered list of pairs
    """
    if cases == "all":
        return pairs

    # Match a single pair_id exactly — takes priority over integer parsing so that
    # zero-padded IDs like "0024" are treated as pair IDs, not as "first 24 pairs".
    all_ids = {p["pair_id"] for p in pairs}
    if cases in all_ids:
        return [p for p in pairs if p["pair_id"] == cases]

    # Integer N (first N) — only reached if cases does not match a pair_id
    try:
        n = int(cases)
        return pairs[:n]
    except ValueError:
        pass

    # Comma-separated IDs
    requested_ids = {c.strip() for c in cases.split(",")}
    filtered = [p for p in pairs if p["pair_id"] in requested_ids]

    missing = requested_ids - {p["pair_id"] for p in filtered}
    if missing:
        raise ValueError(f"Requested pair IDs not found in pairs.csv: {sorted(missing)}")

    return filtered
