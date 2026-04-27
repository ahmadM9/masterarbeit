# SLURM submission scripts

Templates for running the pipeline on a SLURM-managed HPC cluster. The
day-to-day development of this project happened on a shared GPU workstation
via SSH, not on a SLURM cluster — these scripts exist for portability and
for reproducing the experiments on sites that do use SLURM (for example,
most academic clusters).

## What's here

| File | Purpose |
|---|---|
| `extract_features.slurm` | Single job: run `make extract` for one (dataset, encoder). |
| `sweep_lambda.slurm` | SLURM array job: fan out a 5-value lambda sweep for one (dataset, encoder, metric) across parallel tasks. |

Both scripts activate the `ma_foundationreg` conda environment created from
`../environment.yml` and delegate to the Makefile. They do not replace the
Makefile — they wrap it.

## Submission

From the repository root:

```bash
# Single extraction
sbatch slurm/extract_features.slurm nlst dinov2

# Lambda sweep (5 parallel tasks, one per lambda value)
sbatch slurm/sweep_lambda.slurm l2r_task1 dinov3 lcc
```

Logs land in `slurm-logs/`; the directory is created automatically.

## Adapting to your cluster

The `#SBATCH` headers are sensible defaults, not cluster-specific settings.
Likely edits:

- `--partition=<name>` if your cluster requires explicit partition selection.
- `--account=<name>` if allocations are charged per account.
- `--gres=gpu:<type>:1` if multiple GPU types are available and you want a
  specific one.
- `--time` — a DINOv2 / DINOv3 / MedSAM2 extraction fits comfortably in 2 h
  on an A100; tighter or looser caps may suit your site.
- Environment activation — if your cluster uses `module load` and a venv
  rather than conda, replace the `conda` block accordingly.

## Why these specific examples

Feature extraction is the natural single-job unit: each (dataset, encoder)
combination produces one feature tree on disk, consumed by downstream
registration. Lambda sweeping is the natural array-job unit: the
ConvexAdam regularization weight is the hyperparameter most often swept
during experiments (see `scripts/sweep_medsam2_upsampling_fpn0.sh` for the
bash-only sequential equivalent).
