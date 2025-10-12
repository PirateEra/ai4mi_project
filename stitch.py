#!/usr/bin/env python3.10

# MIT License

# Copyright (c) 2024 Hoel Kervadec

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import re
import argparse
from pathlib import Path
from collections import defaultdict
import os
from multiprocessing import Pool
from functools import partial

import numpy as np
import nibabel as nib
from skimage.io import imread
from skimage.transform import resize
from skimage.measure import label
from scipy.ndimage import binary_opening, binary_closing
from utils import tqdm_

def post_process_cca(nii_path: Path, *, dest_dir: Path, min_size_fraction=0.05):
    """Removes small, disconnected components from a 3D NIfTI segmentation."""
    nii = nib.load(nii_path)
    volume = np.asarray(nii.dataobj)
    cleaned_volume = np.zeros_like(volume)
    
    for class_label in np.unique(volume):
        if class_label == 0: continue
        
        class_mask = (volume == class_label)
        labeled_mask, num_components = label(class_mask, return_num=True, connectivity=3)
        if num_components > 0:
            component_sizes = np.bincount(labeled_mask.ravel())[1:]
            min_size = component_sizes.max() * min_size_fraction
            for i, size in enumerate(component_sizes):
                if size > min_size:
                    cleaned_volume[labeled_mask == (i + 1)] = class_label
    
    cleaned_nii = nib.Nifti1Image(cleaned_volume.astype(np.uint8), nii.affine, nii.header)
    nib.save(cleaned_nii, dest_dir / nii_path.name)

def post_process_morph(nii_path: Path, *, dest_dir: Path):
    """Applies morphological opening and closing to a 3D NIfTI segmentation."""
    nii = nib.load(nii_path)
    volume = np.asarray(nii.dataobj)
    cleaned_volume = np.zeros_like(volume)

    for class_label in np.unique(volume):
        if class_label == 0: continue
        class_mask = (volume == class_label)
        opened_mask = binary_opening(class_mask, structure=np.ones((3,3,3)))
        closed_mask = binary_closing(opened_mask, structure=np.ones((3,3,3)))
        cleaned_volume[closed_mask] = class_label
            
    cleaned_nii = nib.Nifti1Image(cleaned_volume.astype(np.uint8), nii.affine, nii.header)
    nib.save(cleaned_nii, dest_dir / nii_path.name)

def dice_score_3d(pred_vol, gt_vol, num_classes):
    """Calculates the 3D Dice score for each foreground class."""
    scores = {}
    for k in range(1, num_classes):
        pred_k = (pred_vol == k)
        gt_k = (gt_vol == k)
        intersection = np.sum(pred_k * gt_k)
        volumes = np.sum(pred_k) + np.sum(gt_k)
        
        if volumes == 0:
            dice = 1.0
        else:
            dice = (2. * intersection) / volumes
        scores[f'Class_{k}'] = dice
    return scores


def stitch_and_resize(patient_id: str, slice_files: list[Path], source_scan_path: Path, num_classes: int) -> nib.Nifti1Image | None:
    """Helper function to create a stitched NIfTI volume from slices."""
    if not source_scan_path.exists():
        print(f"Warning: Source scan for {patient_id} not found at '{source_scan_path}'. Skipping.")
        return None

    slice_files.sort(key=lambda p: int(p.stem.split('_')[-1]))
    
    orig_nib = nib.load(source_scan_path)
    orig_shape = orig_nib.shape
    
    stitched_volume = np.zeros(orig_shape, dtype=np.uint8)
    multiplier = 63 if num_classes == 5 else (255 / (num_classes - 1))

    for slice_file in slice_files:
        slice_idx = int(slice_file.stem.split('_')[-1])
        slice_img = imread(slice_file)
        
        resized_slice = resize(slice_img, orig_shape[:2], order=0, preserve_range=True, anti_aliasing=False)
        class_labels = np.round(resized_slice / multiplier).astype(np.uint8)
        
        if slice_idx < stitched_volume.shape[2]:
            stitched_volume[:, :, slice_idx] = class_labels
        
    return nib.Nifti1Image(stitched_volume, orig_nib.affine, orig_nib.header)


def main(args) -> None:
    print("\n" + "="*20 + " STEP 1: Stitching 2D slices " + "="*20)
    pred_slice_dir = Path(args.data_folder)
    stitched_dir = Path(args.dest_folder) / "1_stitched"
    stitched_dir.mkdir(parents=True, exist_ok=True)
    
    patient_slices = defaultdict(list)
    grouping_regex = re.compile(args.grp_regex)
    for slice_file in pred_slice_dir.glob("*.png"):
        match = grouping_regex.match(slice_file.name)
        if match:
            patient_slices[match.group(1)].append(slice_file)

    for patient_id, files in tqdm_(patient_slices.items(), desc="Stitching Patients"):
        source_scan_path = Path(args.source_scan_pattern.format(id_=patient_id))
        stitched_nii = stitch_and_resize(patient_id, files, source_scan_path, args.num_classes)
        if stitched_nii:
            nib.save(stitched_nii, stitched_dir / f"{patient_id}.nii.gz")
    print(f"Stitching complete. Volumes saved to '{stitched_dir}'")
    
    final_pred_dir = stitched_dir
    if args.cca:
        print("\n" + "="*20 + " STEP 2: Applying CCA Post-Processing " + "="*20)
        cca_dir = Path(args.dest_folder) / "2_cleaned_cca"
        cca_dir.mkdir(exist_ok=True)
        p_cca = partial(post_process_cca, dest_dir=cca_dir)
        with Pool(os.cpu_count()) as pool:
            pool.map(p_cca, list(stitched_dir.glob("*.nii.gz")))
        final_pred_dir = cca_dir
        print(f"CCA cleaning complete. Volumes saved to '{cca_dir}'")

    if args.morph:
        print("\n" + "="*20 + " STEP 2: Applying Morphological Post-Processing " + "="*20)
        morph_dir = Path(args.dest_folder) / "2_cleaned_morph"
        morph_dir.mkdir(exist_ok=True)
        p_morph = partial(post_process_morph, dest_dir=morph_dir)
        with Pool(os.cpu_count()) as pool:
            pool.map(p_morph, list(stitched_dir.glob("*.nii.gz")))
        final_pred_dir = morph_dir
        print(f"Morphological cleaning complete. Volumes saved to '{morph_dir}'")

    if not args.gt_dir:
        print("\n--gt_dir not provided. Skipping metric calculation.")
        return
        
    print("\n" + "="*20 + " STEP 3: Calculating 3D Metrics " + "="*20)
    gt_dir = Path(args.gt_dir)
    all_scores = defaultdict(list)
    for pred_path in final_pred_dir.glob("*.nii.gz"):
        gt_path = gt_dir / pred_path.name
        if not gt_path.exists():
            continue
        
        pred_vol = np.asarray(nib.load(pred_path).dataobj)
        gt_vol = np.asarray(nib.load(gt_path).dataobj)
        
        scores = dice_score_3d(pred_vol, gt_vol, args.num_classes)
        for k, v in scores.items():
            all_scores[k].append(v)

    print("\n--- Mean 3D Dice Scores ---")
    mean_scores = {k: np.mean(v) for k, v in all_scores.items()}
    for k, v in sorted(mean_scores.items()):
        print(f"{k}: {np.mean(v):.4f}")
    
    fg_scores = [v for k, v in mean_scores.items() if k != 'Class_0']
    if fg_scores:
        print("-" * 27)
        print(f"Mean Foreground Dice: {np.mean(fg_scores):.4f}")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='3D Evaluation: Stitch, Clean, and Compute Metrics.')
    parser.add_argument('--data_folder', type=str, required=True, help="Folder with 2D predicted slices (.png).")
    parser.add_argument('--dest_folder', type=str, required=True, help="Folder to save all outputs (stitched, cleaned).")
    parser.add_argument('--source_scan_pattern', type=str, required=True, help="Pattern for original scans, e.g., 'data/segthor_raw/train/{id_}/{id_}.nii.gz'.")
    parser.add_argument('--grp_regex', type=str, required=True, help="Regex to extract patient ID, e.g., '^(Patient_CT_\\d+)_\\d{4}$'.")
    parser.add_argument('--num_classes', type=int, default=5)
    
    parser.add_argument('--gt_dir', type=str, help="[Optional] Directory with 3D ground truth NIfTI files for metric calculation.")
    parser.add_argument('--cca', action='store_true', help="Enable Connected Components Analysis post-processing.")
    parser.add_argument('--morph', action='store_true', help="Enable morphological post-processing.")

    args = parser.parse_args()
    print(args)
    return args


if __name__ == "__main__":
    main(get_args())