#!/usr/bin/env python3.10

# MIT License

# Copyright (c) 2025 Hoel Kervadec, Jose Dolz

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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def random_weights_init(m):
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.xavier_normal_(m.weight.data)
        elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.normal_(1.0, 0.02)
                m.bias.data.fill_(0)


def conv_block(in_dim, out_dim, **kwconv):
        return nn.Sequential(nn.Conv2d(in_dim, out_dim, **kwconv),
                             nn.BatchNorm2d(out_dim),
                             nn.PReLU())


def conv_block_asym(in_dim, out_dim, *, kernel_size: int):
        return nn.Sequential(nn.Conv2d(in_dim, out_dim,
                                       kernel_size=(kernel_size, 1),
                                       padding=(2, 0)),
                             nn.Conv2d(out_dim, out_dim,
                                       kernel_size=(1, kernel_size),
                                       padding=(0, 2)),
                             nn.BatchNorm2d(out_dim),
                             nn.PReLU())


class BottleNeck(nn.Module):
        def __init__(self, in_dim, out_dim, projectionFactor,
                     *, dropoutRate=0.01, dilation=1,
                     asym: bool = False, dilate_last: bool = False):
                super().__init__()
                mid_dim: int = in_dim // projectionFactor
                self.block0 = conv_block(in_dim, mid_dim, kernel_size=1)
                self.block1 = conv_block_asym(mid_dim, mid_dim, kernel_size=5) if asym else conv_block(mid_dim, mid_dim, kernel_size=3, padding=dilation, dilation=dilation)
                self.block2 = conv_block(mid_dim, out_dim, kernel_size=1)
                self.do = nn.Dropout(p=dropoutRate)
                self.PReLU_out = nn.PReLU()

                if in_dim > out_dim:
                        self.conv_out = conv_block(in_dim, out_dim, kernel_size=1)
                elif dilate_last:
                        self.conv_out = conv_block(in_dim, out_dim, kernel_size=3, padding=1)
                else:
                        self.conv_out = nn.Identity()

        def forward(self, in_) -> Tensor:
                other_branch = self.do(self.block2(self.block1(self.block0(in_))))
                output = self.PReLU_out(self.conv_out(in_) + other_branch)
                return output


class BottleNeckDownSampling(nn.Module):
        def __init__(self, in_dim, out_dim, projectionFactor):
                super().__init__()
                mid_dim: int = in_dim // projectionFactor
                self.maxpool0 = nn.MaxPool2d(2, return_indices=True)
                self.block0 = conv_block(in_dim, mid_dim, kernel_size=2, padding=0, stride=2)
                self.block1 = conv_block(mid_dim, mid_dim, kernel_size=3, padding=1)
                self.block2 = conv_block(mid_dim, out_dim, kernel_size=1)
                self.do = nn.Dropout(p=0.01)
                self.PReLU = nn.PReLU()

        def forward(self, in_) -> tuple[Tensor, Tensor]:
                maxpool_output, indices = self.maxpool0(in_)
                other_branch = self.do(self.block2(self.block1(self.block0(in_))))
                
                b, c_main, h, w = maxpool_output.shape
                c_other = other_branch.shape[1]

                if c_other > c_main:
                    padding = torch.zeros(b, c_other - c_main, h, w, device=in_.device)
                    maxpool_output = torch.cat([maxpool_output, padding], dim=1)

                return self.PReLU(maxpool_output + other_branch), indices


class BottleNeckUpSampling(nn.Module):
        def __init__(self, in_dim, out_dim, projectionFactor):
                super().__init__()
                self.unpool = nn.MaxUnpool2d(2)
                self.bottleneck = BottleNeck(in_dim, out_dim, projectionFactor, dropoutRate=0.1)

        def forward(self, args) -> Tensor:
                in_, indices, skip = args
                unpooled = self.unpool(in_, indices, output_size=skip.size())
                concatenated = torch.cat((unpooled, skip), dim=1)
                return self.bottleneck(concatenated)


class ENet(nn.Module):
        def __init__(self, in_dim: int, out_dim: int, **kwargs):
                super().__init__()
                F: int = kwargs.get("factor", 4)
                K: int = kwargs.get("kernels", 16)

                init_conv_out = K - in_dim
                self.conv0 = nn.Conv2d(in_dim, init_conv_out, kernel_size=3, stride=2, padding=1) if init_conv_out > 0 else nn.Identity()
                self.maxpool0 = nn.MaxPool2d(2, return_indices=False)

                self.bottleneck1_0 = BottleNeckDownSampling(K, K * 4, F)
                self.bottleneck1_1 = nn.Sequential(*[BottleNeck(K * 4, K * 4, F) for _ in range(4)])
                self.bottleneck2_0 = BottleNeckDownSampling(K * 4, K * 8, F)
                self.bottleneck2_1 = nn.Sequential(
                    BottleNeck(K * 8, K * 8, F, dropoutRate=0.1),
                    BottleNeck(K * 8, K * 8, F, dilation=2),
                    BottleNeck(K * 8, K * 8, F, asym=True),
                    BottleNeck(K * 8, K * 8, F, dilation=4),
                    BottleNeck(K * 8, K * 8, F),
                    BottleNeck(K * 8, K * 8, F, dilation=8),
                    BottleNeck(K * 8, K * 8, F, asym=True),
                    BottleNeck(K * 8, K * 8, F, dilation=16)
                )
                self.bottleneck3 = self.bottleneck2_1
                
                self.bottleneck4_0 = BottleNeckUpSampling(K*8 + K*4, K*4, F)
                self.bottleneck4_1 = BottleNeck(K*4, K, F)
                
                self.bottleneck5_0 = BottleNeckUpSampling(K + K, K, F)
                self.bottleneck5_1 = BottleNeck(K, K, F)
                
                self.final = nn.ConvTranspose2d(K, out_dim, kernel_size=2, stride=2)
                print(f"> Initialized {self.__class__.__name__} ({in_dim=}->{out_dim=}) with {kwargs}")

        def forward(self, input):
                pooled_input = self.maxpool0(input)
                conv_input = self.conv0(input)
                
                initial_block_input = torch.cat([conv_input, pooled_input], dim=1) if isinstance(self.conv0, nn.Conv2d) else pooled_input

                bn1_0, indices_1 = self.bottleneck1_0(initial_block_input)
                bn1_out = self.bottleneck1_1(bn1_0)
                
                bn2_0, indices_2 = self.bottleneck2_0(bn1_out)
                bn2_out = self.bottleneck2_1(bn2_0)
                
                bn3_out = self.bottleneck3(bn2_out)
                
                bn4_0_out = self.bottleneck4_0((bn3_out, indices_2, bn1_out))
                bn4_out = self.bottleneck4_1(bn4_0_out)

                bn5_0_out = self.bottleneck5_0((bn4_out, indices_1, initial_block_input))
                bn5_out = self.bottleneck5_1(bn5_0_out)

                return self.final(bn5_out)

        def init_weights(self, *args, **kwargs):
                self.apply(random_weights_init)

class ENet2_5D(ENet):
    def __init__(self, out_dim: int, in_channels: int, slice_depth: int, **kwargs):
        K: int = kwargs.get("kernels", 16)
        
        super().__init__(in_dim=K, out_dim=out_dim, **kwargs)
        
        self.fusion_conv = nn.Sequential(
            nn.Conv3d(in_channels, K, kernel_size=(slice_depth, 3, 3), stride=1, padding=(0, 1, 1)),
            nn.BatchNorm3d(K),
            nn.PReLU()
        )
        
        self.final = nn.Conv2d(K, out_dim, kernel_size=1)
        
        print(f"> Initialized ENet2.5D ({in_channels=}, {slice_depth=}, {out_dim=})")
    
    def forward(self, input):
        if input.dim() == 4:
            input = input.unsqueeze(1)

        fused_features_3d = self.fusion_conv(input)
        
        fused_features_2d = fused_features_3d.squeeze(2)
        
        bn1_0, indices_1 = self.bottleneck1_0(fused_features_2d)
        bn1_out = self.bottleneck1_1(bn1_0)
        
        bn2_0, indices_2 = self.bottleneck2_0(bn1_out)
        bn2_out = self.bottleneck2_1(bn2_0)

        bn3_out = self.bottleneck3(bn2_out)

        bn4_0_out = self.bottleneck4_0((bn3_out, indices_2, bn1_out))
        bn4_out = self.bottleneck4_1(bn4_0_out)

        bn5_0_out = self.bottleneck5_0((bn4_out, indices_1, fused_features_2d))
        bn5_out = self.bottleneck5_1(bn5_0_out)
        
        return self.final(bn5_out)
