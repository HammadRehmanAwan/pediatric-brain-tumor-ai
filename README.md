# Pediatric Brain Tumor AI

**Multi-task AI for Detection, Segmentation, Classification & Prognosis of Pediatric Brain Tumors**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-latest-green.svg)](https://monai.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Pediatric brain tumors (PBTs) are the #1 cause of cancer-related death in children. This project builds a purpose-built AI pipeline — not retrofitted adult models — targeting the unique biology and data constraints of the pediatric population.

---

## Overview

| Task | Architecture | Target Metric |
|------|-------------|---------------|
| **Segmentation** | nnU-Net v2 (3D + ensemble) | DSC ≥ 0.88 (whole tumor) |
| **Classification** | ResNet50 + ViT-B/16 + age fusion | AUC-ROC ≥ 0.90 |
| **Prognosis** | DeepSurv / SurvTRACE + radiomics | C-index ≥ 0.70 |
| **Federated Learning** | NVIDIA FLARE (FedAvg / FedProx) | <5% perf drop vs centralised |

**Target tumor types:** DMG/DIPG · Medulloblastoma · Ependymoma · Low-grade Astrocytoma · ATRT

**Primary modality:** Multiparametric MRI — T1, T1CE, T2, T2-FLAIR

---

## Project Structure

```
pediatric-brain-tumor-ai/
├── configs/                    # YAML configs for training runs
├── data/
│   ├── raw/                    # Downloaded datasets (gitignored)
│   ├── processed/              # Preprocessed NIfTI files
│   └── splits/                 # Train/val/test JSON splits
├── models/                     # Saved checkpoints (gitignored)
├── notebooks/                  # EDA and result analysis
├── results/                    # Evaluation outputs, plots
├── scripts/
│   ├── download_brats_peds.sh  # TCIA BraTS-PEDs downloader
│   ├── download_tcia.py        # Generic TCIA downloader
│   └── setup_env.sh            # Environment setup
├── src/
│   ├── preprocessing/          # MRI preprocessing pipeline
│   ├── segmentation/           # nnU-Net training & inference
│   ├── classification/         # CNN-ViT classification model
│   ├── prognosis/              # Survival prediction
│   ├── federated/              # FL orchestration
│   ├── explainability/         # Grad-CAM, SHAP
│   └── utils/                  # Shared utilities
└── tests/
```

---

## Datasets

Most datasets require free registration and a Data Use Agreement (DUA). Run the setup script:

```bash
python scripts/download_datasets.py --list       # show all datasets
python scripts/download_datasets.py --dataset brats_peds   # download BraTS-PEDs
python scripts/download_datasets.py --dataset brats_2024   # BraTS 2024 challenge
```

| Dataset | Size | Access | Script |
|---------|------|--------|--------|
| **BraTS-PEDs** (TCIA) | ~50 GB | Free, no registration | `--dataset brats_peds` |
| **BraTS 2024 PED** (Synapse) | ~20 GB | Free registration | `--dataset brats_2024` |
| **BraTS Lighthouse 2025** | ~25 GB | Free registration | `--dataset brats_2025` |
| **CBTN** | 4,700+ subjects | Application required | [cbtn.org](https://cbtn.org) |
| **Kids First DRC** | Multi-omic | Application required | [kidsfirstdrc.org](https://kidsfirstdrc.org) |
| **OpenPedCan** | Genomics | Free (CAVATICA) | [cavatica.sbgenomics.com](https://cavatica.sbgenomics.com) |

See [`scripts/README_DATASETS.md`](scripts/README_DATASETS.md) for detailed access instructions.

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/HammadRehmanAwan/pediatric-brain-tumor-ai.git
cd pediatric-brain-tumor-ai
bash scripts/setup_env.sh

# 2. Download BraTS-PEDs (no registration needed)
python scripts/download_datasets.py --dataset brats_peds --output data/raw/

# 3. Preprocess
python src/preprocessing/run_preprocessing.py --input data/raw/brats_peds --output data/processed/

# 4. Train segmentation model
python src/segmentation/train.py --config configs/segmentation_nnunet.yaml

# 5. Evaluate
python src/segmentation/evaluate.py --checkpoint models/best_seg.pth --split test
```

---

## 18-Month Roadmap

| Phase | Months | Goals |
|-------|--------|-------|
| **Phase 1** | 1–3 | Data curation, preprocessing pipeline, IRB/DUA |
| **Phase 2** | 4–8 | nnU-Net segmentation, DSC ≥ 0.88 |
| **Phase 3** | 9–13 | CNN-ViT classification + survival model |
| **Phase 4** | 14–18 | Federated learning, Grad-CAM/SHAP, clinical prototype |

---

## Tech Stack

- **DL Framework:** PyTorch 2.x + MONAI
- **Segmentation:** nnU-Net v2
- **Classification:** timm (ViT, EfficientNet, ResNet)
- **Survival:** lifelines, pycox, SurvTRACE
- **Radiomics:** PyRadiomics
- **Federated Learning:** NVIDIA FLARE
- **Explainability:** Captum (Grad-CAM, SHAP)
- **Experiment Tracking:** Weights & Biases
- **Data Versioning:** DVC

---

## Ethical & Regulatory Notes

- All data access requires institutional IRB approval and DUA compliance
- Patient data must remain de-identified; face-strip 3D volumes before processing
- Clinical deployment requires FDA 510(k) or CE-MDR clearance
- Bias audits required across age, sex, scanner site, and geographic region

---

## Citation

If you use this codebase, please cite the foundational works:

```bibtex
@article{brats_peds_2024,
  title={BraTS-PEDs: Results of the Multi-Parametric MRI Brain Tumor Segmentation Challenge},
  journal={arXiv:2404.15009},
  year={2024}
}
@article{fl_pedbrain_2024,
  title={Federated Learning for Pediatric Brain Tumors},
  journal={Nature Communications},
  year={2024}
}
```

---

## License

MIT License — see [LICENSE](LICENSE). Dataset licenses vary; consult each source's DUA.
