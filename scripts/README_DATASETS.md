# Dataset Access Guide

## Automatically Downloadable (No Registration)

### BraTS-PEDs (TCIA)
457 pediatric patients, mpMRI with expert segmentation labels.

```bash
python scripts/download_datasets.py --dataset brats_peds --output data/raw/
```

## Requires Free Registration

### BraTS 2024 PED Challenge (Synapse)
1. Register at https://www.synapse.org/
2. Accept the data use conditions for syn53708249
3. Run: `synapse login` then `python scripts/download_datasets.py --dataset brats_2024`

### BraTS Lighthouse 2025 (Synapse)
Same steps — Synapse ID: syn64153130

```bash
python scripts/download_datasets.py --dataset brats_2025
```

### BraTS 2023 Adult Glioma (for transfer learning)
Synapse ID: syn51156910 — large (~120 GB), download selectively.

```bash
python scripts/download_datasets.py --dataset brats_2023_adult
```

## Requires Application / DUA

### Children's Brain Tumor Network (CBTN)
- **URL:** https://cbtn.org/
- **Size:** 4,700+ subjects
- **Process:**
  1. Complete the CBTN Data Access application at https://cbtn.org/data-access
  2. Institutional review/sign-off required (typically 2–4 weeks)
  3. Data delivered via CAVATICA platform
  4. Download with SBG CLI: `sbg files download <file_id>`

### Kids First Data Resource Center
- **URL:** https://kidsfirstdrc.org/
- **Process:**
  1. Register and link your eRA Commons or ORCID
  2. Apply for specific study access via the portal
  3. Access via CAVATICA or dbGaP

### OpenPedCan
- **URL:** https://cavatica.sbgenomics.com/
- **Process:** Free CAVATICA account; search "OpenPedCan"

## TCIA Manual Download (Alternative to Python client)

If the Python client fails, use NBIA Data Retriever:
1. Download from https://wiki.cancerimagingarchive.net/display/NBIA/NBIA+Data+Retriever+Command-Line+Interface+Guide
2. Get the manifest file from https://www.cancerimagingarchive.net/collection/brats-peds/
3. Run: `NBIADataRetriever -l manifest.tcia -d data/raw/brats_peds/`

## Data Directory Structure After Download

```
data/raw/
├── brats_peds/          # BraTS-PEDs TCIA download
│   └── BraTS-PEDs/
│       └── <SubjectID>/
│           └── <StudyDate>/
│               ├── T1/
│               ├── T1CE/
│               ├── T2/
│               └── FLAIR/
├── syn53708249/         # BraTS 2024 PED
│   ├── ASNR-MICCAI-BraTS2024-PED-TrainingData/
│   └── ASNR-MICCAI-BraTS2024-PED-ValidationData/
└── syn64153130/         # BraTS Lighthouse 2025
```
