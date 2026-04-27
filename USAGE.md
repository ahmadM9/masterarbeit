# Running the pipeline

For results and context, see [README.md](./README.md).

Foundation-model registration pipeline: frozen FM encoder → PCA feature reduction → ConvexAdam registration.

## Setup

```bash
# Create and activate the conda environment
conda env create -f environment.yml
conda activate ma_foundationreg

# Clone encoder repos + download checkpoints
make setup

# Verify everything is in place
make check
```

Encoder source trees (SAM, MedSAM, MedSAM2, DINOv2, DINOv3) are cloned into the parent directory by `make clone-repos` — they are not pip packages.

### Optional: fire-and-forget `make` on the lab server

By default `make` expects the conda environment to be active in the calling shell. To let `make` activate it for you, set `CONDA_ACTIVATE` once in your `~/.bashrc`:

```bash
# Example for the lab dev server
export CONDA_ACTIVATE='source /home/aimedi/Scripts/miniforge_init.sh && conda activate masterarbeit'
```

Leave it unset on any other machine — `make` defaults to a shell no-op and uses whatever environment is active.

## Pipeline

Three independent steps. Each reads from disk and writes to disk — run them separately.

### Step 1: Preprocessing

Converts raw Learn2Reg datasets into a unified format. Normalizes intensities, loads provided masks, computes initial metrics.

**Input:** `data/raw/{NLST,AbdomenMRCT}/` — raw NIfTI files + `pairs.csv` defining which pairs to process

**Output:** `data/preprocessed/{nlst,l2r}/` — NPZ + JSON per pair

```bash
make preprocess DATASET=nlst
make preprocess DATASET=l2r_task1
make preprocess DATASET=nlst CASES="0001,0002,0003"
```

Each pair directory contains:
- `fixed.npz` — normalized volume [0,1] + binary mask
- `moving.npz` — normalized volume [0,1] + binary mask
- `eval.npz` — landmarks (NLST) or segmentation labels (L2R) + initial metrics
- `meta.json` — shape, spacing, intensity stats, foreground ratios

### Step 2: Feature Extraction

Encodes preprocessed volumes with foundation model encoders, applies PCA, and upsamples to full resolution. PCA components default to the value in the encoder YAML config.

**Input:** `data/preprocessed/{nlst,l2r}/` (NPZ from Step 1)

**Output:** `data/features/{nlst,l2r}/` (NPZ per encoder per pair)

```bash
# Uses PCA from encoder YAML (e.g., 24 for DINOv2, 12 for MIND)
make extract DATASET=l2r_task1 ENCODER=dinov2

# Override PCA components
make extract DATASET=l2r_task1 ENCODER=sam N_COMPONENTS=15

# Specific cases
make extract DATASET=l2r_task1 ENCODER=sam CASES=0001,0002

# Available encoders: sam, medsam, medsam2, dinov2, dinov3, mind
```

Features saved as: `data/features/{dataset}/{encoder_slug}/pca_{N}/pair_{ID}.npz`

MIND baseline has no PCA: `data/features/{dataset}/mind/pair_{ID}.npz`

### Step 3: Registration

Runs ConvexAdam (or Adam-only) on extracted features. Evaluates with Dice/HD95 (L2R) or TRE (NLST) and deformation quality metrics (sdLogJ, %negJac).

**Input:** Features from Step 2 + eval data from Step 1

**Output:** `data/results/{nlst,l2r}/` — displacement fields + metrics per pair

```bash
# Default registration config from encoder YAML
make register DATASET=l2r_task1 ENCODER=mind

# Override lambda
make register DATASET=l2r_task1 ENCODER=sam LAMBDA=0.5

# Override similarity metric
make register DATASET=l2r_task1 ENCODER=dinov2 LAMBDA=2.0 METRIC=lcc LCC_W=9

# Explicit feature path
make register DATASET=l2r_task1 FEATURES=sam__single_axis_z_gap1__bilinear/pca_15 LAMBDA=0.5

# Cross-encoder: different features per stage
make register DATASET=l2r_task1 \
  FEATURES_CONVEX=medsam__single_axis_z_gap1__bilinear/pca_12 \
  FEATURES_ADAM=sam__single_axis_z_gap1__bilinear/pca_15 \
  LAMBDA=0.5
```

Results saved as: `data/results/{dataset}/{feature_slug}/{metric}__lambda{value}/`

Each pair: `displacement.npz` + `metrics.json`. Experiment level: `summary.json` + `run_config.json` + `register.log`.

## Running on a SLURM cluster

See [`slurm/README.md`](./slurm/README.md) for submission scripts (single extraction + lambda-sweep array job). The day-to-day development used a shared GPU workstation over SSH; the SLURM scripts are provided for portability to HPC sites.

## Datasets

| Dataset | Config name | Modality | Shape | Spacing | Pairs | Evaluation |
|---------|-------------|----------|-------|---------|-------|------------|
| NLST | `nlst` | CT-CT (lung) | 224x192x224 | 1.5mm iso | 210 | TRE (landmarks) |
| L2R Task 1 | `l2r_task1` | MR-CT (abdomen) | 192x160x192 | 2.0mm iso | 8 train + 8 test | Dice + HD95 (segmentation) |

**Note:** L2R test set labels are held back by the challenge organizers. Local evaluation uses the 8 training pairs (0001-0008) which have labels in `labelsTr/`. The `pairs.csv` in each raw data directory defines which pairs to process.

## Project Structure

```
configs/
  datasets/                Dataset-specific preprocessing configs
  encoders/                Per-encoder configs (encoding + registration)
src/
  preprocessing/           Step 1: raw NIfTI -> preprocessed NPZ
  feature_extraction/      Step 2: preprocessed -> encoder features
    encoders/              Encoder wrappers (SAM, MedSAM, DINOv2, etc.)
    strategies/            Encoding strategies (single-axis, multi-axis)
    upsampling/            Upsampling methods (bilinear, guided filter, AnyUp)
  registration/            Step 3: features -> displacement fields + metrics
    optimizers/            ConvexAdam, Adam-only
    initialization/        CLS slice matching (for DINO-Reg reproduction)
  evaluation/              Shared metrics (TRE, Dice, HD95, Jacobian)
  utils/                   Logging, plotting, config utilities
data/
  raw/                     Original downloads (read-only) + pairs.csv
  preprocessed/            Step 1 output
  features/                Step 2 output
  results/                 Step 3 output
scripts/                   Analysis + figure-generation utilities, bash sweep drivers
slurm/                     SLURM sbatch templates (single job + lambda array)
```
