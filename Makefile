# Makefile for Foundation Model Registration Pipeline
# Usage: make <target> [DATASET=...] [ENCODER=...]

# ==============================================================================
# CONFIGURATION
# ==============================================================================

SHELL := /bin/bash
.ONESHELL:

# Conda activation. Default is a shell no-op — caller is expected to have their env active.
# The `true` default keeps `$(CONDA_ACTIVATE) && python ...` valid when no prefix is needed.
# On the lab server, export a prefix in ~/.bashrc for fire-and-forget `make`:
#   export CONDA_ACTIVATE='source /home/aimedi/Scripts/miniforge_init.sh && conda activate masterarbeit'
CONDA_ACTIVATE ?= true

# Default values
DATASET ?= nlst
CASES ?= all
ENCODER ?= sam
N_COMPONENTS ?=
LAMBDA ?=
METRIC ?=
LCC_W ?=
FEATURES ?=
FEATURES_CONVEX ?=
FEATURES_ADAM ?=
SAVE_WARPED ?= false
VARIANTS ?= $(ENCODER)__*
OUTPUT ?= results/$(ENCODER)_feature_quality_$(DATASET).json
MARKDOWN ?=
LCC_WINDOW ?=

# ==============================================================================
# HELP
# ==============================================================================

.PHONY: help
help:
	@echo "Foundation Model Registration Pipeline"
	@echo ""
	@echo "Usage: make <target> [DATASET=...] [ENCODER=...] [CASES=...]"
	@echo ""
	@echo "Variables:"
	@echo "  DATASET        Dataset config name: nlst, l2r_task1 (default: nlst)"
	@echo "  CASES          Case filter: all, N (first N), or comma-separated IDs (default: all)"
	@echo "  ENCODER        Encoder config name: sam, medsam, medsam2, dinov2, dinov3 (default: sam)"
	@echo "  N_COMPONENTS   PCA components (default: 15)"
	@echo ""
	@echo "Step 1 — Preprocessing:"
	@echo "  preprocess     Preprocess raw dataset to unified NPZ format"
	@echo ""
	@echo "Step 2 — Feature Extraction:"
	@echo "  extract        Extract encoder features (ENCODER=..., N_COMPONENTS=...)"
	@echo ""
	@echo "Step 3 — Registration:"
	@echo "  register       Run ConvexAdam registration (LAMBDA=..., METRIC=...)"
	@echo ""
	@echo "Analysis:"
	@echo "  analyze-features  Feature-quality diagnostics (paper criteria + LCC-era)"
	@echo "                    Vars: DATASET, ENCODER, VARIANTS, OUTPUT, MARKDOWN, LCC_WINDOW"
	@echo ""
	@echo "Setup:"
	@echo "  setup          Clone repos + download checkpoints"
	@echo "  clone-repos    Clone encoder repos into parent directory"
	@echo "  download-checkpoints  Download model weights"
	@echo ""
	@echo "Utilities:"
	@echo "  check          Check environment and dependencies"
	@echo "  clean          Remove __pycache__ and temp files"
	@echo ""
	@echo "Examples:"
	@echo "  make preprocess DATASET=nlst"
	@echo "  make preprocess DATASET=l2r_task1 CASES=0001,0002"
	@echo "  make extract DATASET=nlst ENCODER=sam N_COMPONENTS=15"
	@echo "  make extract DATASET=nlst ENCODER=dinov2 N_COMPONENTS=6 CASES=0001"
	@echo "  make register DATASET=nlst ENCODER=sam N_COMPONENTS=15 LAMBDA=0.5"
	@echo "  make register DATASET=nlst ENCODER=sam N_COMPONENTS=15 LAMBDA=1.0 METRIC=lcc LCC_W=9"
	@echo "  make register DATASET=nlst FEATURES=sam__single_axis_z_gap1__bilinear/pca_15 LAMBDA=0.5"
	@echo "  make analyze-features DATASET=l2r_task1 ENCODER=medsam2 \\"
	@echo "      VARIANTS='medsam2__*__norm_imagenet' \\"
	@echo "      MARKDOWN=thesis/results/l2r/medsam2_feature_quality.md"

# Directories
PARENT_DIR := $(shell cd .. && pwd)
CHECKPOINTS_DIR := checkpoints

# ==============================================================================
# SETUP
# ==============================================================================

.PHONY: setup
setup: clone-repos download-checkpoints
	@echo "Setup complete!"

.PHONY: clone-repos
clone-repos:
	@echo "Cloning repos into $(PARENT_DIR)/..."
	@test -d $(PARENT_DIR)/segment-anything || git clone https://github.com/facebookresearch/segment-anything.git $(PARENT_DIR)/segment-anything
	@test -d $(PARENT_DIR)/MedSAM || git clone https://github.com/bowang-lab/MedSAM.git $(PARENT_DIR)/MedSAM
	@test -d $(PARENT_DIR)/MedSAM2 || git clone https://github.com/MedSAM2/MedSAM2.git $(PARENT_DIR)/MedSAM2
	@test -d $(PARENT_DIR)/dinov2 || git clone https://github.com/facebookresearch/dinov2.git $(PARENT_DIR)/dinov2
	@test -d $(PARENT_DIR)/dinov3 || git clone https://github.com/facebookresearch/dinov3.git $(PARENT_DIR)/dinov3
	@test -d $(PARENT_DIR)/anyup || git clone https://github.com/wimmerth/anyup.git $(PARENT_DIR)/anyup
	@test -d $(PARENT_DIR)/convexAdam || git clone https://github.com/multimodallearning/convexAdam.git $(PARENT_DIR)/convexAdam
	@echo "All repos cloned."

.PHONY: download-checkpoints
download-checkpoints:
	@echo "Downloading model checkpoints..."
	@mkdir -p $(CHECKPOINTS_DIR)
	@test -f $(CHECKPOINTS_DIR)/sam_vit_b_01ec64.pth || \
		wget -q --show-progress -O $(CHECKPOINTS_DIR)/sam_vit_b_01ec64.pth \
		https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
	@echo "  SAM ViT-B: OK"
	@test -f $(CHECKPOINTS_DIR)/medsam_vit_b.pth || \
		echo "  MedSAM: Download manually — gdown 1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_ -O $(CHECKPOINTS_DIR)/medsam_vit_b.pth"
	@test -f $(CHECKPOINTS_DIR)/MedSAM2_latest.pt || \
		echo "  MedSAM2: Download manually from MedSAM2 repo releases -> $(CHECKPOINTS_DIR)/MedSAM2_latest.pt"
	@echo "  DINOv2/DINOv3: Auto-downloaded via torch.hub on first use (no manual download needed)"
	@echo "Checkpoint setup complete."

.PHONY: check
check:
	@echo "Checking environment..."
	@$(CONDA_ACTIVATE) && python -c "import numpy; print(f'numpy: {numpy.__version__}')"
	@$(CONDA_ACTIVATE) && python -c "import nibabel; print(f'nibabel: {nibabel.__version__}')"
	@$(CONDA_ACTIVATE) && python -c "import scipy; print(f'scipy: {scipy.__version__}')"
	@$(CONDA_ACTIVATE) && python -c "import yaml; print(f'pyyaml: OK')"
	@$(CONDA_ACTIVATE) && python -c "import torch; print(f'torch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')" 2>/dev/null || echo "  torch: NOT INSTALLED (needed for Step 2+)"
	@$(CONDA_ACTIVATE) && python -c "import sklearn; print(f'sklearn: {sklearn.__version__}')" 2>/dev/null || echo "  sklearn: NOT INSTALLED (needed for Step 2+)"
	@echo ""
	@echo "Repos (in $(PARENT_DIR)/):"
	@test -d $(PARENT_DIR)/segment-anything && echo "  segment-anything: OK" || echo "  segment-anything: MISSING"
	@test -d $(PARENT_DIR)/MedSAM && echo "  MedSAM: OK" || echo "  MedSAM: MISSING"
	@test -d $(PARENT_DIR)/MedSAM2 && echo "  MedSAM2: OK" || echo "  MedSAM2: MISSING"
	@test -d $(PARENT_DIR)/dinov2 && echo "  dinov2: OK" || echo "  dinov2: MISSING"
	@test -d $(PARENT_DIR)/dinov3 && echo "  dinov3: OK" || echo "  dinov3: MISSING"
	@echo ""
	@echo "Checkpoints:"
	@test -f $(CHECKPOINTS_DIR)/sam_vit_b_01ec64.pth && echo "  SAM: OK" || echo "  SAM: MISSING"
	@test -f $(CHECKPOINTS_DIR)/medsam_vit_b.pth && echo "  MedSAM: OK" || echo "  MedSAM: MISSING"
	@test -f $(CHECKPOINTS_DIR)/MedSAM2_latest.pt && echo "  MedSAM2: OK" || echo "  MedSAM2: MISSING"
	@echo "  DINOv2/v3: via torch.hub (auto-download)"
	@echo ""
	@echo "Environment check complete!"

# ==============================================================================
# STEP 1: PREPROCESSING
# ==============================================================================

.PHONY: preprocess
preprocess:
	@echo "Preprocessing dataset: $(DATASET) (cases: $(CASES))"
	$(CONDA_ACTIVATE) && python -m src.preprocessing.preprocess \
		--config configs/datasets/$(DATASET).yaml \
		--cases $(CASES)

# ==============================================================================
# STEP 2: FEATURE EXTRACTION
# ==============================================================================

.PHONY: extract
extract:
	@echo "Extracting features: $(ENCODER) on $(DATASET) (cases: $(CASES))"
	$(CONDA_ACTIVATE) && python -m src.feature_extraction.extract \
		--config configs/datasets/$(DATASET).yaml \
		--encoder configs/encoders/$(ENCODER).yaml \
		--cases $(CASES) \
		$(if $(N_COMPONENTS),--n-components $(N_COMPONENTS))

# ==============================================================================
# STEP 3: REGISTRATION
# ==============================================================================

.PHONY: register
register:
	@echo "Registering: $(ENCODER) on $(DATASET) (cases: $(CASES))"
	$(CONDA_ACTIVATE) && python -m src.registration.register \
		--config configs/datasets/$(DATASET).yaml \
		--encoder configs/encoders/$(ENCODER).yaml \
		--cases $(CASES) \
		--save-warped $(SAVE_WARPED) \
		$(if $(N_COMPONENTS),--n-components $(N_COMPONENTS)) \
		$(if $(LAMBDA),--lambda-weight $(LAMBDA)) \
		$(if $(METRIC),--metric $(METRIC)) \
		$(if $(LCC_W),--lcc-window $(LCC_W)) \
		$(if $(FEATURES),--features $(FEATURES)) \
		$(if $(FEATURES_CONVEX),--features-convex $(FEATURES_CONVEX)) \
		$(if $(FEATURES_ADAM),--features-adam $(FEATURES_ADAM))

# ==============================================================================
# ANALYSIS: FEATURE-QUALITY DIAGNOSTICS
# ==============================================================================

.PHONY: analyze-features
analyze-features:
	@echo "Analyzing feature quality: $(ENCODER) on $(DATASET) (variants: $(VARIANTS))"
	$(CONDA_ACTIVATE) && python scripts/analyze_feature_quality.py \
		--dataset $(DATASET) \
		--encoder $(ENCODER) \
		--variants '$(VARIANTS)' \
		--output $(OUTPUT) \
		$(if $(MARKDOWN),--markdown $(MARKDOWN)) \
		$(if $(LCC_WINDOW),--lcc-window $(LCC_WINDOW))

# ==============================================================================
# UTILITIES
# ==============================================================================

.PHONY: clean
clean:
	@echo "Cleaning temporary files..."
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@find . -type f -name ".DS_Store" -delete 2>/dev/null || true
	@echo "Done!"
