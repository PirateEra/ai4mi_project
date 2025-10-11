#!/usr/bin/env python3

# MIT License

# Copyright (c) 2025 Hoel Kervadec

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

from pathlib import Path
from typing import Callable, Union

import torch
import numpy as np
import nibabel as nib
from torch import Tensor
from PIL import Image
from torch.utils.data import Dataset
from scipy.ndimage import zoom  # <-- needed for resizing


def make_dataset(root, subset) -> list[tuple[Path, Path | None]]:
    assert subset in ['train', 'val', 'test']

    root = Path(root)
    print(f"> {root=}")

    img_path = root / subset / 'img'
    full_path = root / subset / 'gt'

    images: list[Path] = sorted(img_path.glob("*.png"))
    full_labels: list[Path | None]
    if subset != 'test':
        full_labels = sorted(full_path.glob("*.png"))
    else:
        full_labels = [None] * len(images)

    return list(zip(images, full_labels))


class SliceDataset(Dataset):
    def __init__(self, subset, root_dir, img_transform=None,
                 gt_transform=None, augment=False, equalize=False, debug=False):
        self.root_dir: str = root_dir
        self.img_transform: Callable = img_transform
        self.gt_transform: Callable = gt_transform
        self.augmentation: bool = augment
        self.equalize: bool = equalize

        self.test_mode: bool = subset == 'test'

        self.files = make_dataset(root_dir, subset)
        if debug:
            self.files = self.files[:10]

        print(f">> Created {subset} dataset with {len(self)} images...")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index) -> dict[str, Union[Tensor, int, str]]:
        img_path, gt_path = self.files[index]

        img: Tensor = self.img_transform(Image.open(img_path))

        data_dict = {"images": img,
                     "stems": img_path.stem}

        if not self.test_mode:
            gt: Tensor = self.gt_transform(Image.open(gt_path))

            _, W, H = img.shape
            K, _, _ = gt.shape
            assert gt.shape == (K, W, H)

            data_dict["gts"] = gt

        return data_dict
    

# Helper function to resize volumes
def resize_volume(volume, target_shape=(64, 64, 64)):
    if volume.ndim == 4:  # [C, D, H, W]
        c, d, h, w = volume.shape
        factors = (1, target_shape[0]/d, target_shape[1]/h, target_shape[2]/w)
    elif volume.ndim == 3:  # [D, H, W]
        d, h, w = volume.shape
        factors = (target_shape[0]/d, target_shape[1]/h, target_shape[2]/w)
    else:
        raise ValueError(f"Unsupported volume shape: {volume.shape}")
    return zoom(volume, factors, order=1)


class VolumeDataset(Dataset):
    def __init__(self, subset, root_dir, img_transform = None,
                 gt_transform = None, debug = False):
        
        assert subset in ["train", "val", "test"], "Subset must be train/val/test"
        self.root_dir = Path(root_dir)
        self.subset = subset
        self.img_transform = img_transform
        self.gt_transform = gt_transform
        self.test_mode = subset == "test"

        # Gather patient folders
        subset_dir = self.root_dir / subset
        if not subset_dir.exists():
            raise FileNotFoundError(f"Subset folder not found: {subset_dir}")

        self.patient_dirs = sorted([p for p in subset_dir.iterdir() if p.is_dir()])

        if debug:
            self.patient_dirs = self.patient_dirs[:5]

        print(f">> Created {subset} dataset with {len(self)} volumes...")

    def __len__(self):
        return len(self.patient_dirs)

    def __getitem__(self, index: int) -> dict[str, Union[torch.Tensor, str]]:
        patient_dir = self.patient_dirs[index]
        patient_id = patient_dir.name

        ct_path = patient_dir / f"{patient_id}.nii.gz"
        gt_path = patient_dir / "GT.nii.gz"

        if not ct_path.exists():
            raise FileNotFoundError(f"CT file missing: {ct_path}")
        if not self.test_mode and not gt_path.exists():
            raise FileNotFoundError(f"GT file missing: {gt_path}")

        # Load CT and GT
        ct_img = nib.load(str(ct_path))
        ct_data = np.asarray(ct_img.dataobj, dtype=np.float32)

        # Load GT if available
        gt_data = None
        if not self.test_mode:
            gt_img = nib.load(str(gt_path))
            gt_data = np.asarray(gt_img.dataobj, dtype=np.float32)

        # WEGHALEN
        ct_data = resize_volume(ct_data, target_shape=(64, 64, 64))
        if gt_data is not None:
            gt_data = resize_volume(gt_data, target_shape=(64, 64, 64))

        # Apply transforms (if any)
        if self.img_transform:
            ct_data = self.img_transform(ct_data)

        if gt_data is not None and self.gt_transform:
            gt_data = self.gt_transform(gt_data)

        # Convert to torch tensors if not handled by transform
        if not isinstance(ct_data, torch.Tensor):
            ct_data = torch.from_numpy(ct_data).unsqueeze(0)  # [1, D, H, W]
        if gt_data is not None and not isinstance(gt_data, torch.Tensor):
            gt_data = torch.from_numpy(gt_data).unsqueeze(0)  # [1, D, H, W]
        
        sample = {"images": ct_data, "stems": patient_id}
        if gt_data is not None:
            sample["gts"] = gt_data

        return sample
    
