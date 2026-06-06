#!/usr/bin/env bash
# Environment setup for Pediatric Brain Tumor AI
set -e

echo "=== Pediatric Brain Tumor AI — Environment Setup ==="

# Python version check
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment if not inside one
if [[ -z "$VIRTUAL_ENV" && -z "$CONDA_DEFAULT_ENV" ]]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
    source .venv/bin/activate
    echo "Activated .venv"
fi

echo "Installing dependencies..."
pip install --upgrade pip -q

# Core ML
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 -q || \
  pip install torch torchvision torchaudio -q  # CPU fallback

pip install \
  monai[all] \
  nnunetv2 \
  timm \
  lifelines \
  pycox \
  pyradiomics \
  nibabel \
  torchio \
  SimpleITK \
  scikit-learn \
  scikit-survival \
  pandas \
  numpy \
  matplotlib \
  seaborn \
  tqdm \
  wandb \
  dvc \
  captum \
  -q

# TCIA downloader
pip install tcia_utils -q

# Synapse client (for BraTS challenge data)
pip install synapseclient -q

# nnU-Net specific setup
echo "Setting up nnU-Net environment variables..."
PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export nnUNet_raw="$PROJ_ROOT/data/raw/nnunet_raw"
export nnUNet_preprocessed="$PROJ_ROOT/data/processed/nnunet_preprocessed"
export nnUNet_results="$PROJ_ROOT/models/nnunet_results"
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

echo ""
echo "Add these to your shell profile:"
echo "  export nnUNet_raw=$nnUNet_raw"
echo "  export nnUNet_preprocessed=$nnUNet_preprocessed"
echo "  export nnUNet_results=$nnUNet_results"

echo ""
echo "=== Setup complete ==="
echo "Activate with: source .venv/bin/activate"
