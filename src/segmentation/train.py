"""
nnU-Net v2 training wrapper for pediatric brain tumor segmentation.

Segmentation targets:
  - ET: Enhancing Tumor
  - NETC: Non-Enhancing Tumor Core
  - CC: Cystic Component
  - ED: Surrounding Edema

Usage:
    python src/segmentation/train.py --config configs/segmentation_nnunet.yaml
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

import yaml

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


LABEL_MAP = {
    0: "background",
    1: "NETC",    # Non-Enhancing Tumor Core
    2: "CC",      # Cystic Component
    3: "ET",      # Enhancing Tumor
    4: "ED",      # Edema
}


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def verify_nnunet_env():
    required = ["nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"]
    missing = [v for v in required if not os.environ.get(v)]
    if missing:
        raise EnvironmentError(
            f"Missing nnU-Net environment variables: {missing}\n"
            "Run: source scripts/setup_env.sh"
        )


def convert_to_nnunet_format(input_dir: Path, dataset_id: int, dataset_name: str):
    """Convert preprocessed NIfTI files to nnU-Net Dataset format."""
    nnunet_raw = Path(os.environ["nnUNet_raw"])
    dataset_dir = nnunet_raw / f"Dataset{dataset_id:03d}_{dataset_name}"
    imagesTr = dataset_dir / "imagesTr"
    labelsTr = dataset_dir / "labelsTr"
    imagesTr.mkdir(parents=True, exist_ok=True)
    labelsTr.mkdir(parents=True, exist_ok=True)

    import json
    dataset_json = {
        "channel_names": {"0": "T1", "1": "T1CE", "2": "T2", "3": "FLAIR"},
        "labels": {v: k for k, v in LABEL_MAP.items()},
        "numTraining": 0,
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "NibabelIOWithReorient",
    }

    cases = list(input_dir.glob("*/"))
    dataset_json["numTraining"] = len(cases)

    for case_dir in cases:
        case_id = case_dir.name
        modalities = ["t1", "t1ce", "t2", "flair"]
        for i, mod in enumerate(modalities):
            src = case_dir / f"{case_id}_{mod}_reg.nii.gz"
            if not src.exists():
                src = next(case_dir.glob(f"*{mod}*.nii.gz"), None)
            if src:
                dst = imagesTr / f"{case_id}_{i:04d}.nii.gz"
                if not dst.exists():
                    dst.symlink_to(src.resolve())

        seg_src = case_dir / f"{case_id}_seg.nii.gz"
        if seg_src.exists():
            seg_dst = labelsTr / f"{case_id}.nii.gz"
            if not seg_dst.exists():
                seg_dst.symlink_to(seg_src.resolve())

    with open(dataset_dir / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)

    log.info(f"nnU-Net dataset prepared at: {dataset_dir}")
    return dataset_id


def run_nnunet_training(dataset_id: int, fold: int = 0, config: str = "3d_fullres"):
    verify_nnunet_env()

    log.info(f"Planning and preprocessing Dataset{dataset_id:03d}...")
    subprocess.check_call([
        "nnUNetv2_plan_and_preprocess",
        "-d", str(dataset_id),
        "--verify_dataset_integrity",
    ])

    log.info(f"Training fold {fold} with config {config}...")
    env = os.environ.copy()
    subprocess.check_call([
        "nnUNetv2_train",
        str(dataset_id),
        config,
        str(fold),
        "--npz",
    ], env=env)


def run_ensemble_training(dataset_id: int):
    """Train all 5 folds + 2D config for ensembling."""
    verify_nnunet_env()
    for fold in range(5):
        log.info(f"Training 3d_fullres fold {fold}...")
        run_nnunet_training(dataset_id, fold=fold, config="3d_fullres")

    log.info("Training 2d config (fold 0 for ensemble)...")
    run_nnunet_training(dataset_id, fold=0, config="2d")


def main():
    parser = argparse.ArgumentParser(description="Train nnU-Net segmentation model")
    parser.add_argument("--config", default="configs/segmentation_nnunet.yaml")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--ensemble", action="store_true", help="Train all folds for ensembling")
    parser.add_argument("--dataset-id", type=int, default=1)
    parser.add_argument("--input", type=str, help="Preprocessed data directory")
    args = parser.parse_args()

    cfg = load_config(args.config)
    verify_nnunet_env()

    dataset_id = args.dataset_id
    if args.input:
        dataset_id = convert_to_nnunet_format(
            Path(args.input), dataset_id, cfg.get("dataset_name", "BraTSPeds")
        )

    if args.ensemble:
        run_ensemble_training(dataset_id)
    else:
        run_nnunet_training(dataset_id, fold=args.fold)


if __name__ == "__main__":
    main()
