#!/usr/bin/env python3.7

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

import pickle
import random
import argparse
import warnings
from pathlib import Path
from functools import partial
from multiprocessing import Pool
from typing import Callable

import numpy as np
import nibabel as nib
from skimage.io import imsave
from skimage.transform import resize

from utils import map_, tqdm_
from skimage.exposure import equalize_adapthist

def apply_clahe(img: np.ndarray) -> np.ndarray:
    return (equalize_adapthist(img, clip_limit=0.01) * 255).astype(np.uint8)

def ct_windowing(img: np.ndarray, window_center: int, window_width: int) -> np.ndarray:
    img_min = window_center - window_width // 2
    img_max = window_center + window_width // 2
    windowed_img = np.clip(img, img_min, img_max)
    return norm_arr(windowed_img)

def norm_arr(img: np.ndarray) -> np.ndarray:
    casted = img.astype(np.float32)
    shifted = casted - casted.min()
    if shifted.max() > 0:
        norm = shifted / shifted.max()
    else:
        norm = shifted
    res = 255 * norm
    return res.astype(np.uint8)


def sanity_ct(ct, x, y, z, dx, dy, dz) -> bool:
    assert ct.dtype in [np.int16, np.int32], ct.dtype
    assert -1024 <= ct.min(), ct.min()
    assert 0.8 <= dx <= 1.5, dx
    assert 0.8 <= dy <= 1.5, dy
    assert 2.0 <= dz <= 4.0, dz
    assert (x, y) == (512, 512)
    return True


def sanity_gt(gt, ct) -> bool:
    assert gt.shape == ct.shape
    assert gt.dtype in [np.uint8], gt.dtype
    assert set(np.unique(gt)) <= set(range(5))
    return True


resize_: Callable = partial(resize, mode="constant", preserve_range=True, anti_aliasing=False)


def slice_patient(id_: str, dest_path: Path, source_path: Path, shape: tuple[int, int],
                  preprocessing: str, slicing_mode: str, num_slices: int,
                  test_mode: bool = False) -> None:
    id_path: Path = source_path / ("train" if not test_mode else "test") / id_
    ct_path: Path = (id_path / f"{id_}.nii.gz") if not test_mode else (source_path / "test" / f"{id_}.nii.gz")
    nib_obj = nib.load(str(ct_path))
    ct: np.ndarray = np.asarray(nib_obj.dataobj)
    dx, dy, dz = nib_obj.header.get_zooms()
    sanity_ct(ct, *ct.shape, dx, dy, dz)

    gt: np.ndarray
    if not test_mode:
        gt_nib = nib.load(str(id_path / "GT.nii.gz"))
        gt = np.asarray(gt_nib.dataobj)
        sanity_gt(gt, ct)
    else:
        gt = np.zeros_like(ct, dtype=np.uint8)

    save_as_npy = '2.5d' in slicing_mode or 'multi_window' in preprocessing
    file_extension = ".npy" if save_as_npy else ".png"
    processed_ct = None

    if preprocessing == 'multi_window_clahe_2.5d':
        windows = {'soft_tissue': (50, 400), 'lung': (-600, 1500), 'bone': (400, 1800)}
        clahe_volumes = []
        for wc, ww in windows.values():
            windowed_volume = ct_windowing(ct, wc, ww)
            clahe_applied = np.zeros_like(windowed_volume)
            for idz_ in range(windowed_volume.shape[2]):
                clahe_applied[:, :, idz_] = apply_clahe(windowed_volume[:, :, idz_])
            clahe_volumes.append(clahe_applied)
        processed_ct = np.stack(clahe_volumes, axis=-1) 
    elif preprocessing == 'multi_window':
        windows = {'soft_tissue': (50, 400), 'lung': (-600, 1500), 'bone': (400, 1800)}
        windowed_volumes = [ct_windowing(ct, wc, ww) for wc, ww in windows.values()]
        processed_ct = np.stack(windowed_volumes, axis=-1)
    elif preprocessing == 'clahe':
        ct_norm = norm_arr(ct)
        processed_ct = np.zeros_like(ct_norm)
        for idz_ in range(ct_norm.shape[2]):
            processed_ct[:, :, idz_] = apply_clahe(ct_norm[:, :, idz_])
    else:
        processed_ct = norm_arr(ct)

    img_dest, gt_dest = dest_path / 'img', dest_path / 'gt'
    img_dest.mkdir(parents=True, exist_ok=True)
    gt_dest.mkdir(parents=True, exist_ok=True)
    
    z_dim = processed_ct.shape[2]
    for idz in range(z_dim):
        gt_slice = resize_(gt[:, :, idz], shape, order=0).astype(np.uint8) * 63
        imsave(gt_dest / f"{id_}_{idz:04d}.png", gt_slice, check_contrast=False)
        
        img_filename = img_dest / f"{id_}_{idz:04d}{file_extension}"
        
        if slicing_mode == '2.5d':
            offset = num_slices // 2
            pad_width = ((0, 0), (0, 0), (offset, offset))
            if processed_ct.ndim == 4:
                pad_width += ((0, 0),)

            padded_ct = np.pad(processed_ct, pad_width, mode='constant', constant_values=0)
            
            slices_to_stack = []
            for i in range(num_slices):
                s = padded_ct[:, :, idz + i]
                resized_s = resize(s, shape, anti_aliasing=True, preserve_range=True)
                slices_to_stack.append(resized_s)

            final_img_slice = np.stack(slices_to_stack, axis=-1)
        else: 
            img_slice_orig = processed_ct[:, :, idz]
            final_img_slice = resize(img_slice_orig, shape, anti_aliasing=True, preserve_range=True)

        if save_as_npy:
            np.save(img_filename, final_img_slice.astype(np.float32))
        else:
            imsave(img_filename, final_img_slice.astype(np.uint8), check_contrast=False)

    parser.add_argument('--slicing_mode', type=str, default='2d', choices=['2d', '2.5d'])

def get_splits(src_path: Path, retains: int, fold: int) -> tuple[list[str], list[str], list[str]]:
    ids: list[str] = sorted(map_(lambda p: p.name, (src_path / 'train').glob('*')))
    random.shuffle(ids)
    val_start = fold * retains
    val_end = (fold + 1) * retains
    validation_ids: list[str] = ids[val_start:val_end]
    training_ids: list[str] = [e for e in ids if e not in validation_ids]
    test_ids: list[str] = sorted(map_(lambda p: Path(p.stem).stem, (src_path / 'test').glob('*')))
    return training_ids, validation_ids, test_ids


def main(args: argparse.Namespace):
    src_path, dest_path = Path(args.source_dir), Path(args.dest_dir)
    assert src_path.exists(), f"Source directory not found: {src_path}"
    if dest_path.exists():
        print(f"Destination directory {dest_path} already exists. Please remove it first.")
        return

    training_ids, validation_ids, test_ids = get_splits(src_path, args.retains, args.fold)

    for mode, split_ids in zip(["train", "val", "test"], [training_ids, validation_ids, test_ids]):
        dest_mode: Path = dest_path / mode
        pfun: Callable = partial(slice_patient,
                                 dest_path=dest_mode,
                                 source_path=src_path,
                                 shape=tuple(args.shape),
                                 test_mode=(mode == 'test'),
                                 preprocessing=args.preprocessing,
                                 slicing_mode=args.slicing_mode,
                                 num_slices=args.num_slices)
        
        with Pool(args.process) as p:
            list(tqdm_(p.imap(pfun, split_ids), total=len(split_ids), desc=f"Slicing {mode} set"))

    print(f"\nData preparation complete. Output at '{dest_path}'.")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Slicing parameters')
    parser.add_argument('--source_dir', type=str, required=True)
    parser.add_argument('--dest_dir', type=str, required=True)

    parser.add_argument('--shape', type=int, nargs="+", default=[256, 256])
    parser.add_argument('--retains', type=int, default=10, help="Number of patients for validation")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--process', '-p', type=int, default=4, help="Number of cores for processing")
    parser.add_argument('--preprocessing', type=str, default='norm', 
                        choices=['norm', 'multi_window', 'clahe', 'multi_window_clahe_2.5d'])
    parser.add_argument('--slicing_mode', type=str, default='2d', choices=['2d', '2.5d'])
    parser.add_argument('--num_slices', type=int, default=3, help="Number of slices for 2.5D mode.")

    args = parser.parse_args()
    random.seed(args.seed)
    print(args)
    return args


if __name__ == "__main__":
    main(get_args())