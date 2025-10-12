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

from torch import Tensor
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
import torch


def make_dataset(root, subset, data_format='png') -> list[tuple[Path, Path | None]]:
    assert subset in ['train', 'val', 'test']
    root = Path(root)
    img_path = root / subset / 'img'
    gt_path = root / subset / 'gt'

    images: list[Path] = sorted(img_path.glob(f"*.{data_format}"))
    gts: list[Path | None] = [gt_path / f"{p.stem}.png" for p in images] if subset != 'test' else [None] * len(images)
    
    return list(zip(images, gts))


class SliceDataset(Dataset):
    def __init__(self, subset, root_dir, img_transform=None,
                 gt_transform=None, augment=False, equalize=False, debug=False, data_format='png'):
        self.root_dir: str = root_dir
        self.img_transform: Callable = img_transform
        self.gt_transform: Callable = gt_transform
        self.test_mode: bool = subset == 'test'
        self.files = make_dataset(root_dir, subset, data_format=data_format)
        if debug:
            self.files = self.files[:10]
        print(f">> Created {subset} dataset with {len(self)} images...")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index) -> dict[str, Union[Tensor, int, str]]:
        img_path, gt_path = self.files[index]
        img: Tensor
        
        if img_path.suffix == '.png':
            img = self.img_transform(Image.open(img_path))
        elif img_path.suffix == '.npy':
            img_arr = np.load(img_path)
            if img_arr.ndim == 4: 
                img_arr = img_arr.transpose((2, 3, 0, 1))
            elif img_arr.ndim == 3: 
                img_arr = img_arr.transpose((2, 0, 1))
            
            img_arr = img_arr / 255.0
            img = torch.from_numpy(img_arr.astype(np.float32))
        else:
            raise ValueError(f"Unsupported image format: {img_path.suffix}")
        
        data_dict = {"images": img, "stems": img_path.stem}

        if not self.test_mode and gt_path and gt_path.exists():
            gt: Tensor = self.gt_transform(Image.open(gt_path))
            data_dict["gts"] = gt

        return data_dict