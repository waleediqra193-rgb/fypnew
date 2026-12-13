"""
3D Thoracic CT Preprocessing & Peritumoral Ring Extraction Pipeline.

Implements the complete volumetric standardization workflow for NSCLC survival modeling:
  1. DICOM series to NIfTI conversion preserving the scanner affine matrix
  2. Isotropic 1.0 x 1.0 x 1.0 mm^3 resampling (BSpline for CT, NearestNeighbor for mask)
  3. Hounsfield Unit (HU) lung-window clipping ([-1000, 400] -> [0.0, 1.0])
  4. 5 mm 3D morphological peritumoral ring: M_ring = Dilation(M_T, k=5) - M_T
  5. Lesion-centroid 128 x 128 x 128 3D cube extraction saved as .npy arrays
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import SimpleITK as sitk
from scipy import ndimage


def dicom_series_to_nifti(dicom_dir: str | Path, out_nifti: str | Path) -> Path:
    """Convert a CT DICOM folder into a single 3D NIfTI file preserving affine orientation."""
    dicom_dir = Path(dicom_dir)
    out_nifti = Path(out_nifti)
    out_nifti.parent.mkdir(parents=True, exist_ok=True)

    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
    if not series_ids:
        raise FileNotFoundError(f"No DICOM series found in {dicom_dir}")
    dicom_names = reader.GetGDCMSeriesFileNames(str(dicom_dir), series_ids[0])
    reader.SetFileNames(dicom_names)
    image = reader.Execute()
    sitk.WriteImage(image, str(out_nifti))
    return out_nifti


def resample_isotropic(
    image: sitk.Image,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    is_mask: bool = False,
) -> sitk.Image:
    """Resample a SimpleITK image to isotropic physical voxel spacing."""
    orig_spacing = np.array(image.GetSpacing(), dtype=float)
    orig_size = np.array(image.GetSize(), dtype=int)
    target_spacing = np.array(spacing, dtype=float)
    new_size = np.maximum(np.round(orig_size * (orig_spacing / target_spacing)).astype(int), 1)

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(tuple(float(s) for s in target_spacing))
    resampler.SetSize([int(s) for s in new_size])
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    if is_mask:
        resampler.SetDefaultPixelValue(0)
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resampler.SetDefaultPixelValue(-1000)
        resampler.SetInterpolator(sitk.sitkBSpline)
    return resampler.Execute(image)


def window_lung_hu(
    ct_array: np.ndarray, hu_min: float = -1000.0, hu_max: float = 400.0
) -> np.ndarray:
    """Clip CT intensities to lung window [hu_min, hu_max] and scale to [0, 1]."""
    clipped = np.clip(ct_array.astype(np.float32), hu_min, hu_max)
    return (clipped - hu_min) / (hu_max - hu_min)


def extract_peritumoral_ring(mask_zyx: np.ndarray, radius_voxels: int = 5) -> np.ndarray:
    """Compute M_ring = Dilation(M_T, k) - M_T using 6-connected 3D structuring element."""
    core = mask_zyx > 0
    if not np.any(core):
        return np.zeros_like(mask_zyx, dtype=np.uint8)
    struct = ndimage.generate_binary_structure(rank=3, connectivity=1)
    dilated = ndimage.binary_dilation(core, structure=struct, iterations=radius_voxels)
    return np.logical_and(dilated, np.logical_not(core)).astype(np.uint8)


def crop_lesion_cube(
    volume_zyx: np.ndarray,
    center_zyx: Sequence[float],
    cube_size: Sequence[int] = (128, 128, 128),
    pad_value: float = 0.0,
) -> np.ndarray:
    """Extract a fixed 3D cube centered on center_zyx with safe boundary padding."""
    cz, cy, cx = [int(round(v)) for v in center_zyx]
    dz, dy, dx = [int(s) for s in cube_size]
    out = np.full((dz, dy, dx), pad_value, dtype=volume_zyx.dtype)

    z0, y0, x0 = cz - dz // 2, cy - dy // 2, cx - dx // 2
    z1, y1, x1 = z0 + dz, y0 + dy, x0 + dx

    sz, sy, sx = volume_zyx.shape
    src_z0, src_z1 = max(0, z0), min(sz, z1)
    src_y0, src_y1 = max(0, y0), min(sy, y1)
    src_x0, src_x1 = max(0, x0), min(sx, x1)

    dst_z0, dst_y0, dst_x0 = src_z0 - z0, src_y0 - y0, src_x0 - x0
    out[
        dst_z0 : dst_z0 + (src_z1 - src_z0),
        dst_y0 : dst_y0 + (src_y1 - src_y0),
        dst_x0 : dst_x0 + (src_x1 - src_x0),
    ] = volume_zyx[src_z0:src_z1, src_y0:src_y1, src_x0:src_x1]
    return out


def process_patient_volume(
    ct_path: str | Path,
    mask_path: str | Path,
    out_dir: str | Path,
    case_id: str,
    cube_size: int = 128,
    ring_mm: int = 5,
) -> dict[str, Path]:
    """Process one CT + Tumor Mask pair into 128^3 .npy cubes under out_dir/{images,masks,rings}."""
    out_dir = Path(out_dir)
    for sub in ("images", "masks", "rings"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    ct_img = resample_isotropic(sitk.ReadImage(str(ct_path)), (1.0, 1.0, 1.0), is_mask=False)
    mk_img = resample_isotropic(sitk.ReadImage(str(mask_path)), (1.0, 1.0, 1.0), is_mask=True)

    ct_arr = window_lung_hu(sitk.GetArrayFromImage(ct_img))
    mk_arr = (sitk.GetArrayFromImage(mk_img) > 0).astype(np.uint8)
    if not np.any(mk_arr):
        raise ValueError(f"Empty tumor mask for case {case_id}: {mask_path}")

    ring_arr = extract_peritumoral_ring(mk_arr, radius_voxels=ring_mm)
    centroid = np.mean(np.argwhere(mk_arr > 0), axis=0)
    shape = (cube_size, cube_size, cube_size)

    ct_cube = crop_lesion_cube(ct_arr, centroid, shape, pad_value=0.0).astype(np.float32)
    mk_cube = crop_lesion_cube(mk_arr, centroid, shape, pad_value=0).astype(np.uint8)
    rg_cube = crop_lesion_cube(ring_arr, centroid, shape, pad_value=0).astype(np.uint8)

    paths = {
        "ct": out_dir / "images" / f"{case_id}_CT.npy",
        "mask": out_dir / "masks" / f"{case_id}_Mask.npy",
        "ring": out_dir / "rings" / f"{case_id}_Ring.npy",
    }
    np.save(paths["ct"], ct_cube)
    np.save(paths["mask"], mk_cube)
    np.save(paths["ring"], rg_cube)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess 3D CT + Mask into Tumor & 5mm Ring cubes.")
    parser.add_argument("--ct", required=True, help="Path to CT NIfTI (.nii / .nii.gz)")
    parser.add_argument("--mask", required=True, help="Path to Tumor Mask NIfTI (.nii / .nii.gz)")
    parser.add_argument("--out-dir", required=True, help="Output root directory")
    parser.add_argument("--case-id", required=True, help="Patient identifier (e.g., R01-001)")
    parser.add_argument("--cube-size", type=int, default=128, help="Isotropic cube size (default: 128)")
    parser.add_argument("--ring-mm", type=int, default=5, help="Peritumoral ring thickness in mm (default: 5)")
    args = parser.parse_args()

    out = process_patient_volume(
        ct_path=args.ct,
        mask_path=args.mask,
        out_dir=args.out_dir,
        case_id=args.case_id,
        cube_size=args.cube_size,
        ring_mm=args.ring_mm,
    )
    print(f"Saved cubes for {args.case_id}:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
