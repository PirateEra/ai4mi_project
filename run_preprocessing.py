from pathlib import Path
from functools import partial
from multiprocessing import Pool
import types
import random
import warnings
import pickle
from typing import Callable
import numpy as np
import nibabel as nib
# from skimage.transform import resize
from tqdm import tqdm

from nibabel.processing import resample_to_output, resample_from_to

from sabotage import main as sabotage_main

# resize_: Callable = partial(resize, mode="constant", preserve_range=True, anti_aliasing=False)

def make_namespace(d: dict) -> types.SimpleNamespace:
    """Convert a dictionary into a namespace object to simulate argparse.Namespace."""
    return types.SimpleNamespace(**d)


# def normalize(img: np.ndarray) -> np.ndarray:
#     """Normalize array to [0, 255] uint8."""
#     img = img.astype(np.float32)
#     img -= img.min()
#     if img.max() > 0:
#         img /= img.max()
#     img *= 255.0
#     return img.astype(np.uint8)


# def resize_volume(volume, target_shape, order=None): 
#     x, y, z = volume.shape 
#     result = [] 
#     for idz in range(z): 
#         volume_slice = resize_(volume[:, :, idz], target_shape, order=order).astype(np.uint8) 
#         result.append(volume_slice) 
#     return np.stack(result, axis=-1)

def normalize_hu_to_uint8(
    img: np.ndarray,
    a_min: float = -175,
    a_max: float = 250,
    b_min: int = 0,
    b_max: int = 255,
) -> np.ndarray:
    """Clip and scale HU values to [b_min, b_max] as uint8."""
    img = np.clip(img, a_min, a_max)
    img = (img - a_min) / (a_max - a_min)
    img = img * (b_max - b_min) + b_min
    return img.astype(np.uint8)


def crop_foreground(img: np.ndarray, margin: int = 5) -> np.ndarray:
    """Crop the nonzero region with a small margin."""
    mask = img > 0
    coords = np.array(np.nonzero(mask))
    if coords.size == 0:
        return img  # empty image, nothing to crop
    minz, maxz = coords[0].min(), coords[0].max()
    miny, maxy = coords[1].min(), coords[1].max()
    minx, maxx = coords[2].min(), coords[2].max()
    return img[
        max(minz - margin, 0):min(maxz + margin, img.shape[0]),
        max(miny - margin, 0):min(maxy + margin, img.shape[1]),
        max(minx - margin, 0):min(maxx + margin, img.shape[2])
    ]


def get_splits(src_dir: Path, retains: int, fold: int, seed: int = 0):
    """Split patient folders into train/validation sets."""
    train_dir = src_dir / "train"
    if not train_dir.exists():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")

    ids = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
    random.seed(seed)
    random.shuffle(ids)

    val_slice = slice(fold * retains, (fold + 1) * retains)
    val_ids = ids[val_slice]
    train_ids = [i for i in ids if i not in val_ids]

    print(f"Total patients: {len(ids)} | Train: {len(train_ids)} | Val: {len(val_ids)}")

    return train_ids, val_ids

# def process_patient(
#     id_: str,
#     source_dir: Path,
#     dest_dir: Path,
#     target_shape: tuple[int, int],
#     discard_orig_aff: bool = False
# ) -> tuple[str, tuple[float, float, float]]:
#     """Process one patient volume (resize, normalize, save as NIfTI)."""
#     patient_dir = source_dir / id_
#     ct_path = patient_dir / f"{id_}.nii.gz"
#     gt_path = patient_dir / "GT.nii.gz"

#     if not ct_path.exists() or not gt_path.exists():
#         warnings.warn(f"Missing CT or GT file for {id_}, skipping.")
#         return id_, (0, 0, 0)

#     ct_img = nib.load(str(ct_path))
#     gt_img = nib.load(str(gt_path))

#     ct = np.asarray(ct_img.dataobj)
#     gt = np.asarray(gt_img.dataobj)
#     dx, dy, dz = ct_img.header.get_zooms()

#     # Normalize and map GT to uint8
#     normalized_ct = normalize(ct)
#     normalized_gt = gt.astype(np.uint8)

#     # Resize both
#     resized_ct = resize_volume(normalized_ct, target_shape)
#     resized_gt = resize_volume(normalized_gt, target_shape, order=0)

#     resized_gt = (resized_gt * 63).astype(np.uint8)

#     # Save to destination
#     out_dir = dest_dir / id_
#     out_dir.mkdir(parents=True, exist_ok=True)

#     affine = np.eye(4) if discard_orig_aff else ct_img.affine
#     ct_nib = nib.Nifti1Image(resized_ct.astype(np.uint8), affine)
#     gt_nib = nib.Nifti1Image(resized_gt.astype(np.uint8), affine)

#     nib.save(ct_nib, out_dir / f"{id_}.nii.gz")
#     nib.save(gt_nib, out_dir / "GT.nii.gz")

#     return id_, (dx, dy, dz)

def process_patient(
    id_: str,
    source_dir: Path,
    dest_dir: Path,
    target_spacing: tuple[float, float, float] = (1.5, 1.5, 1.5),
    a_min: float = -175,
    a_max: float = 250,
    discard_orig_aff: bool = False,
) -> tuple[str, tuple[float, float, float]]:
    """
    Process one patient volume to match MONAI-style preprocessing:
    - Reorient to RAS
    - Resample to given spacing
    - Clip & scale HU to [0, 255]
    - Crop foreground
    - Save as uint8
    """
    patient_dir = source_dir / id_
    ct_path = patient_dir / f"{id_}.nii.gz"
    gt_path = patient_dir / "GT.nii.gz"

    if not ct_path.exists() or not gt_path.exists():
        warnings.warn(f"Missing CT or GT file for {id_}, skipping.")
        return id_, (0, 0, 0)

    # --- Load ---
    ct_img = nib.load(str(ct_path))
    gt_img = nib.load(str(gt_path))

    # --- Reorient to RAS ---
    ct_img = nib.as_closest_canonical(ct_img)
    gt_img = nib.as_closest_canonical(gt_img)

    # --- Record original spacing ---
    dx, dy, dz = ct_img.header.get_zooms()

    # --- Resample to uniform spacing ---
    ct_resampled = resample_to_output(ct_img, voxel_sizes=target_spacing, order=1)
    gt_resampled = resample_from_to(gt_img, ct_resampled, order=0)

    ct_data = ct_resampled.get_fdata().astype(np.float32)
    gt_data = gt_resampled.get_fdata().astype(np.uint8)

    # --- Intensity normalization (HU to [0,255]) ---
    ct_scaled = normalize_hu_to_uint8(ct_data, a_min, a_max)

    # --- Crop foreground ---
    ct_cropped = crop_foreground(ct_scaled)
    gt_cropped = crop_foreground(gt_data)

    # --- Save results ---
    out_dir = dest_dir / id_
    out_dir.mkdir(parents=True, exist_ok=True)

    affine = np.eye(4) if discard_orig_aff else ct_resampled.affine

    nib.save(nib.Nifti1Image(ct_cropped, affine), out_dir / f"{id_}.nii.gz")
    nib.save(nib.Nifti1Image(gt_cropped, affine), out_dir / "GT.nii.gz")

    return id_, (dx, dy, dz)


def process_split(
        split_name: str,
        ids: list[str],
        source_dir: Path,
        dest_root: Path,
        # target_shape: tuple[int, int],
        discard_orig_aff: bool,
        num_workers: int
    ) -> dict[str, tuple[float, float, float]]:
    """Process all patients in a given split (train/val)."""
    print(f"\nProcessing split: {split_name} ({len(ids)} patients)")
    dest_dir = dest_root / split_name
    dest_dir.mkdir(parents=True, exist_ok=True)

    func = partial(
        process_patient,
        source_dir=source_dir / "train",
        dest_dir=dest_dir,
        # target_shape=target_shape,
        discard_orig_aff=discard_orig_aff
    )

    results = []
    with Pool(processes=num_workers if num_workers > 0 else None) as pool:
        for result in tqdm(pool.imap_unordered(func, ids), total=len(ids), desc=f"{split_name}"):
            results.append(result)

    return dict(results)

def main():
    """
    Full pipeline:
    1. Run sabotage_main to prepare fixed dataset.
    2. Process CT/GT pairs into resized, normalized 3D NIfTI volumes.
    3. Split into train/val folders.
    4. Save voxel spacing info.
    """
    config = {
        "sabotage": {
            "mode": "inv",
            "source_dir": Path("data/segthor_train"),
            "dest_dir": Path("data/segthor_fixed_temp"),
            "regex_gt": "GT.nii.gz",
            "K": 2,
            "process": 4,
            "discard_orig_aff": False,
        },
        "processing": {
            "source_path": Path("data/segthor_fixed_temp"),
            # "dest_dir": Path("data/SEGTHOR_3D"),
            "dest_dir": Path("data/segthor_preprocessing"),
            # "target_shape": (256, 256),
            "discard_orig_aff": False,
            "retains": 5,
            "fold": 0,
            "seed": 0,
            "num_workers": 4
        }
    }

    # sabotage_main(make_namespace(config["sabotage"]))

    processing_cfg = config["processing"]
    src_dir = processing_cfg["source_path"]
    dest_dir = processing_cfg["dest_dir"]

    train_ids, val_ids = get_splits(src_dir, processing_cfg["retains"], processing_cfg["fold"], processing_cfg["seed"])

    all_resolutions = {}
    all_resolutions.update(process_split(
        "train", train_ids, src_dir, dest_dir,
        # processing_cfg["target_shape"], 
        processing_cfg["discard_orig_aff"], processing_cfg["num_workers"]
    ))
    all_resolutions.update(process_split(
        "val", val_ids, src_dir, dest_dir,
        # processing_cfg["target_shape"], 
        processing_cfg["discard_orig_aff"], processing_cfg["num_workers"]
    ))

    spacing_file = dest_dir / "spacing.pkl"
    with open(spacing_file, "wb") as f:
        pickle.dump(all_resolutions, f, pickle.HIGHEST_PROTOCOL)

    print("\nProcessing completed")


if __name__ == "__main__":
    main()
