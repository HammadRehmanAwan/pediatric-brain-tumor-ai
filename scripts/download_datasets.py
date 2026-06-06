#!/usr/bin/env python3
"""
Dataset downloader for Pediatric Brain Tumor AI project.

Handles:
- BraTS-PEDs (TCIA) — no registration required
- BraTS 2024 PED (Synapse) — requires free Synapse account
- BraTS Lighthouse 2025 (Synapse) — requires free Synapse account
- BraTS 2023 Adult (Synapse) — for transfer learning pre-training

Usage:
    python scripts/download_datasets.py --list
    python scripts/download_datasets.py --dataset brats_peds --output data/raw/
    python scripts/download_datasets.py --all --output data/raw/
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

DATASETS = {
    "brats_peds": {
        "name": "BraTS-PEDs 2024 (TCIA)",
        "description": "457 pediatric patients, mpMRI + expert segmentation labels",
        "size": "~50 GB",
        "access": "Free, no registration",
        "method": "tcia",
        "collection": "BraTS-PEDs",
        "url": "https://www.cancerimagingarchive.net/collection/brats-peds/",
    },
    "brats_2024": {
        "name": "BraTS 2024 PED Challenge (Synapse)",
        "description": "BraTS 2024 pediatric challenge: training, validation, test splits",
        "size": "~20 GB",
        "access": "Free Synapse registration required",
        "method": "synapse",
        "synapse_id": "syn53708249",
        "url": "https://www.synapse.org/#!Synapse:syn53708249/wiki/",
    },
    "brats_2025": {
        "name": "BraTS Lighthouse 2025 (Synapse)",
        "description": "BraTS 2025 PED task — latest benchmark challenge data",
        "size": "~25 GB",
        "access": "Free Synapse registration required",
        "method": "synapse",
        "synapse_id": "syn64153130",
        "url": "https://www.synapse.org/Synapse:syn64153130/",
    },
    "brats_2023_adult": {
        "name": "BraTS 2023 Adult Glioma (Synapse)",
        "description": "1,470 adult MRI labels — useful for transfer learning pre-training",
        "size": "~120 GB",
        "access": "Free Synapse registration required",
        "method": "synapse",
        "synapse_id": "syn51156910",
        "url": "https://www.synapse.org/#!Synapse:syn51156910/wiki/",
    },
}

MANUAL_ACCESS_DATASETS = {
    "cbtn": {
        "name": "Children's Brain Tumor Network (CBTN)",
        "description": "4,700+ subjects; largest open-access pediatric brain tumor dataset; longitudinal clinical + imaging",
        "access": "Application required",
        "url": "https://cbtn.org/",
        "instructions": (
            "1. Go to https://cbtn.org/\n"
            "2. Click 'Data Access' and submit an application\n"
            "3. Once approved, data is available via CAVATICA platform\n"
            "4. Use CAVATICA API or SBG CLI to download"
        ),
    },
    "kids_first": {
        "name": "Kids First Data Resource Center",
        "description": "NIH-funded; WGS, RNA-seq, proteomics, MRI, histology for pediatric cancers",
        "access": "Application required",
        "url": "https://kidsfirstdrc.org/",
        "instructions": (
            "1. Register at https://kidsfirstdrc.org/\n"
            "2. Apply for data access via the portal\n"
            "3. Access approved datasets via CAVATICA or dbGaP"
        ),
    },
    "openped_can": {
        "name": "OpenPedCan (CAVATICA)",
        "description": "Open Pediatric Cancer project; genomics + clinical data",
        "access": "Free CAVATICA account",
        "url": "https://cavatica.sbgenomics.com/",
        "instructions": (
            "1. Register at https://cavatica.sbgenomics.com/\n"
            "2. Search for 'OpenPedCan' project\n"
            "3. Copy data to your project and use SBG CLI to download"
        ),
    },
}


def list_datasets():
    print("\n=== Automatically Downloadable Datasets ===\n")
    for key, ds in DATASETS.items():
        print(f"  [{key}]")
        print(f"    Name:   {ds['name']}")
        print(f"    Size:   {ds['size']}")
        print(f"    Access: {ds['access']}")
        print(f"    URL:    {ds['url']}")
        print()

    print("=== Datasets Requiring Manual Application ===\n")
    for key, ds in MANUAL_ACCESS_DATASETS.items():
        print(f"  [{key}]")
        print(f"    Name:        {ds['name']}")
        print(f"    Access:      {ds['access']}")
        print(f"    URL:         {ds['url']}")
        print(f"    Instructions:\n      " + "\n      ".join(ds["instructions"].split("\n")))
        print()


def check_tool(tool: str) -> bool:
    return subprocess.run(["which", tool], capture_output=True).returncode == 0


def install_tcia_client():
    print("Installing tcia-utils (TCIA Python client)...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "tcia_utils", "-q"])


def download_tcia(dataset: dict, output_dir: Path):
    try:
        from tcia_utils import nbia
    except ImportError:
        install_tcia_client()
        from tcia_utils import nbia

    collection = dataset["collection"]
    out = output_dir / collection
    out.mkdir(parents=True, exist_ok=True)

    # BraTS-PEDs requires TCIA account login
    print(f"\nNOTE: {collection} requires a free TCIA account.")
    print("Register at: https://www.cancerimagingarchive.net/")
    username = input("TCIA username (or press Enter to skip): ").strip()
    if not username:
        print(f"Skipping {collection}. See scripts/README_DATASETS.md for manual download.")
        return
    password = input("TCIA password: ").strip()

    print(f"\nQuerying TCIA for collection: {collection}")
    series = nbia.getSeries(collection=collection, username=username, password=password)
    if not series:
        print("No series found. Check your credentials and collection name.")
        return
    print(f"Found {len(series)} series")

    print(f"Downloading to {out} ...")
    nbia.downloadSeries(series, path=str(out), format="dcm", username=username, password=password)
    print(f"Done. Files saved to {out}")


def download_synapse(dataset: dict, output_dir: Path):
    try:
        import synapseclient
    except ImportError:
        print("Installing synapseclient...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "synapseclient", "-q"])
        import synapseclient

    syn_id = dataset["synapse_id"]
    out = output_dir / syn_id
    out.mkdir(parents=True, exist_ok=True)

    print(f"\nNOTE: Synapse requires a free account. Register at: https://www.synapse.org/")
    print("Get your auth token at: https://www.synapse.org/#!PersonalAccessTokens")
    auth_token = input("Synapse auth token (or press Enter to skip): ").strip()
    if not auth_token:
        print(f"Skipping. See scripts/README_DATASETS.md for manual download instructions.")
        return

    syn = synapseclient.Synapse()
    syn.login(authToken=auth_token, silent=True)
    print(f"Logged in to Synapse. Downloading {syn_id} → {out}")

    entity = syn.get(syn_id, downloadLocation=str(out))
    print(f"Done. Files saved to {out}")


def download_dataset(key: str, output_dir: Path):
    if key in MANUAL_ACCESS_DATASETS:
        ds = MANUAL_ACCESS_DATASETS[key]
        print(f"\n{ds['name']} requires manual access:\n")
        print(ds["instructions"])
        return

    if key not in DATASETS:
        print(f"Unknown dataset: {key}")
        print("Run with --list to see available datasets.")
        sys.exit(1)

    ds = DATASETS[key]
    print(f"\nDownloading: {ds['name']}")
    print(f"Description: {ds['description']}")
    print(f"Estimated size: {ds['size']}")

    output_dir.mkdir(parents=True, exist_ok=True)

    if ds["method"] == "tcia":
        download_tcia(ds, output_dir)
    elif ds["method"] == "synapse":
        download_synapse(ds, output_dir)


def main():
    parser = argparse.ArgumentParser(description="Download pediatric brain tumor datasets")
    parser.add_argument("--list", action="store_true", help="List all available datasets")
    parser.add_argument("--dataset", type=str, help="Dataset key to download (see --list)")
    parser.add_argument("--all", action="store_true", help="Download all auto-downloadable datasets")
    parser.add_argument(
        "--output", type=str, default="data/raw", help="Output directory (default: data/raw)"
    )
    args = parser.parse_args()

    if args.list:
        list_datasets()
        return

    output_dir = Path(args.output)

    if args.all:
        for key in DATASETS:
            download_dataset(key, output_dir)
    elif args.dataset:
        download_dataset(args.dataset, output_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
