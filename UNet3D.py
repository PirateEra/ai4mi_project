import argparse
import warnings
from typing import Any
from pathlib import Path
from pprint import pprint
from operator import itemgetter
from shutil import copytree, rmtree

import torch
import numpy as np
import torch.nn.functional as F
from torch import nn, Tensor
from torchvision import transforms
from torch.utils.data import DataLoader

from functools import partial 

from dataset import SliceDataset
from ShallowNet import shallowCNN
from ENet import ENet

from utils import (Dcm,
                   class2one_hot,
                   probs2one_hot,
                   probs2class,
                   tqdm_,
                   dice_coef,
                   save_images)

from losses import (CrossEntropy)

from collections import OrderedDict

class ContBatchNorm3d(nn.modules.batchnorm._BatchNorm):
    def _check_input_dim(self, input):

        if input.dim() != 5:
            raise ValueError('expected 5D input (got {}D input)'.format(input.dim()))
        #super(ContBatchNorm3d, self)._check_input_dim(input)

    def forward(self, input):
        self._check_input_dim(input)
        return F.batch_norm(
            input, self.running_mean, self.running_var, self.weight, self.bias,
            True, self.momentum, self.eps)


class LUConv(nn.Module):
    def __init__(self, in_chan, out_chan, act):
        super(LUConv, self).__init__()
        self.conv1 = nn.Conv3d(in_chan, out_chan, kernel_size=3, padding=1)
        self.bn1 = ContBatchNorm3d(out_chan)

        if act == 'relu':
            self.activation = nn.ReLU(out_chan)
        elif act == 'prelu':
            self.activation = nn.PReLU(out_chan)
        elif act == 'elu':
            self.activation = nn.ELU(inplace=True)
        else:
            raise

    def forward(self, x):
        out = self.activation(self.bn1(self.conv1(x)))
        return out


def _make_nConv(in_channel, depth, act, double_chnnel=False):
    if double_chnnel:
        layer1 = LUConv(in_channel, 32 * (2 ** (depth+1)),act)
        layer2 = LUConv(32 * (2 ** (depth+1)), 32 * (2 ** (depth+1)),act)
    else:
        layer1 = LUConv(in_channel, 32*(2**depth),act)
        layer2 = LUConv(32*(2**depth), 32*(2**depth)*2,act)

    return nn.Sequential(layer1,layer2)

class DownTransition(nn.Module):
    def __init__(self, in_channel,depth, act):
        super(DownTransition, self).__init__()
        self.ops = _make_nConv(in_channel, depth,act)
        self.maxpool = nn.MaxPool3d(2)
        self.current_depth = depth

    def forward(self, x):
        if self.current_depth == 3:
            out = self.ops(x)
            out_before_pool = out
        else:
            out_before_pool = self.ops(x)
            out = self.maxpool(out_before_pool)
        return out, out_before_pool

class UpTransition(nn.Module):
    def __init__(self, inChans, outChans, depth,act):
        super(UpTransition, self).__init__()
        self.depth = depth
        self.up_conv = nn.ConvTranspose3d(inChans, outChans, kernel_size=2, stride=2)
        self.ops = _make_nConv(inChans+ outChans//2,depth, act, double_chnnel=True)

    def forward(self, x, skip_x):
        out_up_conv = self.up_conv(x)
        concat = torch.cat((out_up_conv,skip_x),1)
        out = self.ops(concat)
        return out


class OutputTransition(nn.Module):
    def __init__(self, inChans, n_labels):

        super(OutputTransition, self).__init__()
        self.final_conv = nn.Conv3d(inChans, n_labels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.sigmoid(self.final_conv(x))
        return out

class UNet3D(nn.Module):
    def __init__(self, in_dim, n_class, act='relu', **kwargs):
        super().__init__()
        # encoder
        self.down_tr64 = DownTransition(1, 0, act)
        self.down_tr128 = DownTransition(64, 1, act)
        self.down_tr256 = DownTransition(128, 2, act)
        self.down_tr512 = DownTransition(256, 3, act)

        # decoder
        self.up_tr256 = UpTransition(512, 512, 2, act)
        self.up_tr128 = UpTransition(256, 256, 1, act)
        self.up_tr64 = UpTransition(128, 128, 0, act)

        # output
        self.out_tr = OutputTransition(64, n_class)

    def forward(self, x):
        # permute to (B, C, D, H, W) for Conv3D
        x = x.permute(0, 1, 4, 2, 3)
        original_shape = x.shape  # (B, C, D, H, W)
        _, _, D, H, W = original_shape

        # compute padding to make each spatial dim divisible by 16
        def compute_pad(size, div=16):
            remainder = size % div
            return 0 if remainder == 0 else div - remainder

        pad_D = compute_pad(D)
        pad_H = compute_pad(H)
        pad_W = compute_pad(W)

        print(pad_H, pad_W, pad_D)
        # apply symmetric padding (pad in height, width, depth)
        x = F.pad(x, (0, pad_W, 0, pad_H, 0, pad_D))

        print(x.shape)

        # forward through U-Net
        out64, skip64 = self.down_tr64(x)
        out128, skip128 = self.down_tr128(out64)
        out256, skip256 = self.down_tr256(out128)
        out512, skip512 = self.down_tr512(out256)

        out_up_256 = self.up_tr256(out512, skip256)
        out_up_128 = self.up_tr128(out_up_256, skip128)
        out_up_64 = self.up_tr64(out_up_128, skip64)
        out = self.out_tr(out_up_64)

        # remove extra padding to match original input
        if pad_D or pad_H or pad_W:
            out = out[..., :D, :H, :W]

        # permute back to (B, C, H, W, D)
        out = out.permute(0, 1, 3, 4, 2)

        return out
    
    def init_weights(self, weights_path='models/clip_driven_universal_unet.pth', freeze_mode='head'):
        print(f"Loading pretrained weights from: {weights_path}")
        checkpoint = torch.load(weights_path, map_location="cpu")
        state_dict = checkpoint.get("net", checkpoint)

        # Clean weight names
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k.replace("module.", "")
            if name.startswith("backbone."):
                name = name[len("backbone."):]
            new_state_dict[name] = v

        missing, unexpected = self.load_state_dict(new_state_dict, strict=False)
        print(f"Missing keys (likely final conv): {missing}")
        print(f"Unexpected keys: {unexpected}")

        # optional: freezing layers
        if freeze_mode and freeze_mode.lower() in ['head', 'backbone']:
            self.freeze_backbone()

    def freeze_backbone(self):
        print("Freezing backbone (training only output head)")
        for name, param in self.named_parameters():
            if "out_tr" in name:
                param.requires_grad = True
                print(f"  Trainable: {name}")
            else:
                param.requires_grad = False