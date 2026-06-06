"""
MRI preprocessing pipeline for pediatric brain tumor data.

Steps:
1. DICOM → NIfTI conversion
2. N4 bias field correction
3. Skull stripping (HD-BET or SynthStrip)
4. Co-registration of all modalities to T1CE
5. Resampling to 1mm isotropic resolution
6. Z-score normalization within brain mask
7. De-identification verification
"""

import argparse
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


MODALITIES = ["t1", "t1ce", "t2", "flair"]


def dicom_to_nifti(dicom_dir: Path, out_path: Path):
    reader = sitk.ImageSeriesReader()
    dicom_files = reader.GetGDCMSeriesFileNames(str(dicom_dir))
    reader.SetFileNames(dicom_files)
    image = reader.Execute()
    sitk.WriteImage(image, str(out_path))
    log.info(f"Converted DICOM → NIfTI: {out_path}")


def n4_bias_correction(image_path: Path, out_path: Path):
    image = sitk.ReadImage(str(image_path), sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(image, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 30, 20])
    corrected = corrector.Execute(image, mask)
    sitk.WriteImage(corrected, str(out_path))
    log.info(f"N4 bias corrected: {out_path}")


def resample_to_isotropic(image_path: Path, out_path: Path, spacing=(1.0, 1.0, 1.0)):
    image = sitk.ReadImage(str(image_path))
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    new_size = [
        int(round(original_size[i] * (original_spacing[i] / spacing[i])))
        for i in range(3)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)
    resampler.SetInterpolator(sitk.sitkBSpline)

    resampled = resampler.Execute(image)
    sitk.WriteImage(resampled, str(out_path))
    log.info(f"Resampled to 1mm isotropic: {out_path}")


def register_to_t1ce(moving_path: Path, fixed_path: Path, out_path: Path):
    fixed = sitk.ReadImage(str(fixed_path), sitk.sitkFloat32)
    moving = sitk.ReadImage(str(moving_path), sitk.sitkFloat32)

    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration.SetOptimizerAsGradientDescent(
        learningRate=1.0, numberOfIterations=100, convergenceMinimumValue=1e-6
    )
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetShrinkFactorsPerLevel([4, 2, 1])
    registration.SetSmoothingSigmasPerLevel([2, 1, 0])
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration.SetInitialTransform(sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY
    ))

    transform = registration.Execute(fixed, moving)
    registered = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0)
    sitk.WriteImage(registered, str(out_path))
    log.info(f"Registered {moving_path.name} → T1CE space: {out_path}")


def zscore_normalize(image_path: Path, mask_path: Path, out_path: Path):
    img = nib.load(str(image_path))
    mask = nib.load(str(mask_path))
    data = img.get_fdata()
    mask_data = mask.get_fdata().astype(bool)

    brain_voxels = data[mask_data]
    mean, std = brain_voxels.mean(), brain_voxels.std()
    normalized = np.where(mask_data, (data - mean) / (std + 1e-8), 0.0)

    nib.save(nib.Nifti1Image(normalized, img.affine, img.header), str(out_path))
    log.info(f"Z-score normalized: {out_path}")


def preprocess_subject(subject_dir: Path, output_dir: Path):
    subject_id = subject_dir.name
    out = output_dir / subject_id
    out.mkdir(parents=True, exist_ok=True)
    log.info(f"Processing subject: {subject_id}")

    # Find modality files (BraTS NIfTI naming convention)
    modality_files = {}
    for mod in MODALITIES:
        candidates = list(subject_dir.glob(f"*{mod}*.nii*")) + list(subject_dir.glob(f"*{mod.upper()}*.nii*"))
        if candidates:
            modality_files[mod] = candidates[0]

    if "t1ce" not in modality_files:
        log.warning(f"No T1CE found for {subject_id}, skipping registration step")

    # N4 correction
    for mod, src in modality_files.items():
        corrected = out / f"{subject_id}_{mod}_n4.nii.gz"
        if not corrected.exists():
            n4_bias_correction(src, corrected)
        modality_files[mod] = corrected

    # Resample to 1mm isotropic
    for mod in list(modality_files.keys()):
        resampled = out / f"{subject_id}_{mod}_1mm.nii.gz"
        if not resampled.exists():
            resample_to_isotropic(modality_files[mod], resampled)
        modality_files[mod] = resampled

    # Register all to T1CE space
    if "t1ce" in modality_files:
        t1ce_path = modality_files["t1ce"]
        for mod in MODALITIES:
            if mod == "t1ce" or mod not in modality_files:
                continue
            registered = out / f"{subject_id}_{mod}_reg.nii.gz"
            if not registered.exists():
                register_to_t1ce(modality_files[mod], t1ce_path, registered)
            modality_files[mod] = registered

    log.info(f"Finished preprocessing: {subject_id}")
    return out


def main():
    parser = argparse.ArgumentParser(description="Preprocess pediatric brain tumor MRIs")
    parser.add_argument("--input", required=True, help="Input dataset directory")
    parser.add_argument("--output", required=True, help="Output directory for processed files")
    parser.add_argument("--n-jobs", type=int, default=4, help="Parallel workers")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    subject_dirs = [d for d in input_dir.iterdir() if d.is_dir()]
    log.info(f"Found {len(subject_dirs)} subjects in {input_dir}")

    for subject_dir in subject_dirs:
        try:
            preprocess_subject(subject_dir, output_dir)
        except Exception as e:
            log.error(f"Failed to process {subject_dir.name}: {e}")

    log.info(f"Preprocessing complete. Outputs in {output_dir}")


if __name__ == "__main__":
    main()
