# Foundation-Model Features for Medical Image Registration: Feature Upsampling and Stage-Specific Scale Allocation

*Master's thesis (2026) · Universität zu Lübeck, Institut für Medizinische Informatik · Supervised at DFKI AIMedI.*

## Overview

This thesis investigates frozen vision foundation models as feature sources for deformable medical image registration with ConvexAdam, and contributes two methodological axes on the feature side of the pipeline.

The **first contribution** is a controlled study of feature upsampling. Five operators are compared on three frozen encoders (DINOv2, DINOv3, MedSAM2) and a MIND-SSC handcrafted baseline: bilinear interpolation, the guided filter, two novel variants termed *hybrid-guided* and *blended-guided* introduced in this thesis, and the learned AnyUp operator. ConvexAdam is held at the defaults of Siebert et al. throughout, and only the regularisation weight λ is re-tuned per configuration, so that observed differences attribute to the feature choice rather than to optimiser settings.

The **second contribution** is a stage-specific scale-allocation experiment on MedSAM2's Feature Pyramid Network. The convex stage and the Adam stage have different feature requirements, and ConvexAdam's two-stage architecture admits independent feature volumes; the experiment tests whether feeding the coarse, semantic FPN level 2 to the convex stage and the fine, textural FPN level 0 to the Adam stage relaxes the compromise that a single feature volume imposes.

## Benchmark datasets

![Representative pairs from the NLST and L2R AbdomenMRCT benchmarks.](./figures/dataset_pairs.png)

Evaluation uses two Learn2Reg datasets. **NLST** (lung CT–CT) provides 210 intra-patient inhale–exhale pairs; experiments use a 25-pair subset stratified by MIND target registration error into easy, medium, and hard terciles, with five extreme outliers excluded. **L2R AbdomenMRCT** (cross-modal MR–CT) provides eight intra-patient pairs with liver, spleen, and kidney segmentations; the held-back test split is not accessed here, so evaluation reports on the eight training pairs.

## Upsampling methods

Five operators bridge the encoder grid to the voxel grid. **Bilinear** is the de-facto baseline. The **guided filter** fits a local linear model against the high-resolution medical image and snaps the output to anatomical edges. **Hybrid-guided**, introduced in this thesis, applies the guided filter only where the Sobel gradient of the guidance image is strong and falls back to bilinear interpolation elsewhere. **Blended-guided**, also introduced in this thesis, avoids the edge decision entirely and mixes bilinear and full guided with a fixed scalar α at every voxel. **AnyUp** is a learned cross-attention upsampler applied with the released pre-trained checkpoint and no encoder-specific fine-tuning.

## Results

Quantitative results, statistical analysis, qualitative figures, and the comparison against the MIND-SSC handcrafted baseline are reported in the master's thesis (Universität zu Lübeck, 2026) and in a manuscript in preparation with the DFKI AIMedI team. Access can be discussed on request.

## Running the code

See [USAGE.md](./USAGE.md) for environment setup, Makefile targets, and a step-by-step walkthrough of the preprocessing → extraction → registration pipeline. SLURM submission templates for HPC clusters are under [`slurm/`](./slurm/).

## Contact

Ahmad Mohammad — ahmad.mmd26@gmail.com
