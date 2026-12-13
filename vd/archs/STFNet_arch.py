import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.archs.arch_util import to_2tuple, trunc_normal_, DCNv2Pack, ResidualBlockNoBN, make_layer
from basicsr.archs.edvr_arch import PCDAlignment


from math import cos, pi, sqrt
import numpy as np



class ConvBlock(nn.Module):
    def __init__(self, inc, outc, kernel_size=3, padding=1, stride=1,
                 use_bias=True, activation=nn.PReLU, batch_norm=False):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(int(inc), int(outc), kernel_size,
                              padding=padding, stride=stride, bias=use_bias)
        self.activation = activation() if activation else None
        self.bn = nn.BatchNorm2d(outc) if batch_norm else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn:
            x = self.bn(x)
        if self.activation:
            x = self.activation(x)
        return x


class Slice(nn.Module):
    def __init__(self):
        super(Slice, self).__init__()

    def forward(self, bilateral_grid, guidemap):
        device = bilateral_grid.get_device()

        N, _, H, W = guidemap.shape
        hg, wg = torch.meshgrid([torch.arange(0, H), torch.arange(0, W)])  # [0,511] HxW
        if device >= 0:
            hg = hg.to(device)
            wg = wg.to(device)
        hg = hg.float().repeat(N, 1, 1).unsqueeze(3) / (H - 1)  # norm to [0,1] NxHxWx1
        wg = wg.float().repeat(N, 1, 1).unsqueeze(3) / (W - 1)  # norm to [0,1] NxHxWx1
        hg, wg = hg * 2 - 1, wg * 2 - 1
        guidemap = guidemap.permute(0, 2, 3, 1).contiguous()
        guidemap_guide = torch.cat([wg, hg, guidemap], dim=3).unsqueeze(1)  # Nx1xHxWx3
        coeff = F.grid_sample(bilateral_grid, guidemap_guide, align_corners=True)
        return coeff.squeeze(2)


class ApplyCoeffs(nn.Module):
    def __init__(self):
        super(ApplyCoeffs, self).__init__()
        self.degree = 3

    def forward(self, coeff, full_res_input):
        R = full_res_input * coeff[:, 0:3, :, :] + coeff[:, 3:6, :, :]
        G = full_res_input * coeff[:, 6:9, :, :] + coeff[:, 9:12, :, :]
        B = full_res_input * coeff[:, 12:15, :, :] + coeff[:, 15:18, :, :]
        result = torch.cat([R, G, B], dim=1)

        return result


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        self.is_bilinear = bilinear
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        _, _, h, w = x1.shape
        if self.is_bilinear:
            x1 = F.interpolate(x1, size=(h * 2, w * 2), mode='bilinear', align_corners=True)
        else:
            x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class GuideNN(nn.Module):
    def __init__(self, bn=True):
        super(GuideNN, self).__init__()

        self.conv1 = ConvBlock(72, 16, kernel_size=3, padding=1, batch_norm=bn)
        self.conv2 = ConvBlock(16, 16, kernel_size=3, padding=1, batch_norm=bn)
        self.conv3 = ConvBlock(16, 1, kernel_size=1, padding=0, activation=nn.Tanh)

    def forward(self, inputs):
        output = self.conv1(inputs)
        output = self.conv2(output)
        output = self.conv3(output)

        return output


class UNet(nn.Module):
    def __init__(self, n_channels, bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 16)
        self.down1 = Down(16, 32)
        self.down2 = Down(32, 64)
        self.down3 = Down(64, 128)
        factor = 2 if bilinear else 1
        self.down4 = Down(128, 256 // factor)
        self.up1 = Up(256, 128 // factor, bilinear)
        self.up2 = Up(128, 64 // factor, bilinear)
        self.up3 = Up(64, 32 // factor, bilinear)
        self.up4 = Up(32, 16, bilinear)
        self.pre = nn.Conv2d(16, 3, 3, 1, 1)
        self.re = nn.Sigmoid()

    def forward(self, xs):
        x1 = self.inc(xs)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        x = self.re(self.pre(x))

        return x


class dct_weight(nn.Module):
    def __init__(self, in_c=64, out_c = 64*4):
        super(dct_weight, self).__init__()
        self.out_channels = int(in_c / 2)
        self.conv1 = nn.Conv2d(72, self.out_channels, kernel_size=3, padding=1, stride=1)
        self.relu1 = nn.ReLU()
        self.conv3 = nn.Conv2d(self.out_channels, out_c, kernel_size=1, padding=0, stride=1)
        self.sigmod = nn.Sigmoid()

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.conv3(out)
        out = self.sigmod(out)
        return out


class directional_dct_layer(nn.Module):
    def __init__(self, in_c=72, out_c=72 * 72):
        super(directional_dct_layer, self).__init__()
        self.ddct_conv = nn.Conv2d(in_c, in_c, 3, 1, 1)
        self.act = nn.GELU()
        self.conv_dct = nn.Conv2d(in_c, out_c, kernel_size=3, stride=8, padding=2, dilation=2, groups=in_c)
        # self.conv_dct = nn.Conv2d(in_c, out_c, 3, 1, 1)

    def forward(self, x):
        out = self.act(self.ddct_conv(x)) + x
        out = self.conv_dct(out)
        return out


def check_image_size(h, w, bs):
    new_h = h
    new_w = w
    if h % bs != 0:
        new_h = h + (bs - h % bs)
    if w % bs != 0:
        new_w = w + (bs - w % bs)
    return new_h, new_w




#############################################################
class FSL(nn.Module):
    def __init__(self, s=0.1):
        super().__init__()
        self.kernel = nn.Parameter( torch.tensor( s ) )

    def forward(self, input):
        y = input * self.kernel
        return y

    def compute_output_shape(self, input_shape):
        return input_shape


class FDIT(nn.Module):
    def __init__(self,size=8):
        super(FDIT, self).__init__()
        total = size**2
        conv_shape = (total, total, 1, 1)
        self.it_weights = nn.Parameter(torch.ones(1, total, 1, 1))

        kernel = np.zeros(conv_shape, dtype='float32')
        r1 = sqrt(1.0 / size)
        r2 = sqrt(2.0 / size)
        for i in range(size):
            _u = 2 * i + 1
            for j in range(size):
                _v = 2 * j + 1
                index = i * size + j
                for u in range(size):
                    for v in range(size):
                        index2 = u * size + v
                        t = cos(_u * u * pi / size/2) * cos(_v * v * pi / size/2)
                        t = t * r1 if u == 0 else t * r2
                        t = t * r1 if v == 0 else t * r2
                        kernel[index, index2, 0, 0] = t       #kernel:(out_c,in_c,h,w)

        self.kernel = torch.from_numpy(kernel)
        self.kernel = self.kernel.cuda()

    def forward(self,inputs):
        it_weights = torch.clamp(self.it_weights, min=0)
        kernel = self.kernel*it_weights
        y = F.conv2d(inputs, kernel)      #kernel:(out_c,in_c,h,w)
        return y

    def compute_output_shape(self, input_shape):
        return input_shape

class FDIT_2(nn.Module):
    def __init__(self,size=8):
        super(FDIT_2, self).__init__()
        total = size ** 2
        conv_shape = (total, total, 1, 1)
        self.it_weights = nn.Parameter(torch.ones(1, total, 1, 1))


        kernel = np.zeros(conv_shape, dtype='float32')
        r1 = sqrt(1.0 / size)
        r2 = sqrt(2.0 / size)
        for i in range(size):
            _u = 2 * i + 1
            for j in range(size):
                _v = 2 * j + 1
                index = i * size + j
                for u in range(size):
                    for v in range(size):
                        index2 = u * size + v
                        t = cos(_u * u * pi / size / 2) * cos(_v * v * pi / size / 2)
                        t = t * r1 if u == 0 else t * r2
                        t = t * r1 if v == 0 else t * r2
                        kernel[index, index2, 0, 0] = t  # kernel:(out_c,in_c,h,w)

        self.kernel = torch.from_numpy(kernel)
        self.kernel = self.kernel.cuda()

    def forward(self, inputs):
        # it_weights = torch.clamp(self.it_weights, min=0)
        kernel = self.kernel #* it_weights
        y = F.conv2d(inputs, kernel)  # kernel:(out_c,in_c,h,w)
        return y

    def compute_output_shape(self, input_shape):
        return input_shape


##---------- Selective Kernel Feature Fusion (SKFF) ----------
class SKFF(nn.Module):
    def __init__(self, in_channels, height=3, reduction=8, bias=False):
        super(SKFF, self).__init__()

        self.height = height
        d = max(int(in_channels / reduction), 4)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(nn.Conv2d(in_channels, d, 1, padding=0, bias=bias), nn.PReLU())

        self.fcs = nn.ModuleList([])
        for i in range(self.height):
            self.fcs.append(nn.Conv2d(d, in_channels, kernel_size=1, stride=1, bias=bias))

        self.softmax = nn.Softmax(dim=1)

    def forward(self, inp_feats):
        batch_size = inp_feats[0].shape[0]
        n_feats = inp_feats[0].shape[1]

        inp_feats = torch.cat(inp_feats, dim=1)
        inp_feats = inp_feats.view(batch_size, self.height, n_feats, inp_feats.shape[2], inp_feats.shape[3])

        feats_U = torch.sum(inp_feats, dim=1)
        feats_S = self.avg_pool(feats_U)
        feats_Z = self.conv_du(feats_S)

        attention_vectors = [fc(feats_Z) for fc in self.fcs]
        attention_vectors = torch.cat(attention_vectors, dim=1)
        attention_vectors = attention_vectors.view(batch_size, self.height, n_feats, 1, 1)
        # stx()
        attention_vectors = self.softmax(attention_vectors)

        feats_V = torch.sum(inp_feats * attention_vectors, dim=1)

        return feats_V

class TIMESKFF(nn.Module):
    def __init__(self, in_chnls, ratio=4):
        super(TIMESKFF, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d((1, 1))
        self.compress1 = nn.Sequential(nn.Conv2d(in_chnls, in_chnls // ratio, 1, 1, 0), nn.PReLU())
        self.v1 = nn.Conv2d(in_chnls // ratio, in_chnls, 1, 1, 0)
        self.v2 = nn.Conv2d(in_chnls // ratio, in_chnls, 1, 1, 0)
        self.v3 = nn.Conv2d(in_chnls // ratio, in_chnls, 1, 1, 0)

        self.softmax = nn.Softmax(dim=1)

    def forward(self, x0, x2, x4):
        batch_size = x0.shape[0]
        n_feats = x0.shape[1]
        feats = x0+x2+x4
        feats = self.squeeze(feats)
        feats = self.compress1(feats)
        v1 = self.v1(feats)
        v2 = self.v2(feats)
        v3 = self.v3(feats)

        attention_vectors = torch.cat([v1,v2,v3], dim=1)
        attention_vectors = attention_vectors.view(batch_size, 3, n_feats, 1, 1)
        # stx()
        attention_vectors = self.softmax(attention_vectors)
        w0, w2, w4 = attention_vectors[:, 0, :, :, :],attention_vectors[:, 1, :, :, :],attention_vectors[:, 2, :, :, :]

        x = x0 * w0 + x2 * w2 + x4 * w4

        return x

class lbf_fusion(nn.Module):
    def __init__(self):
        super(lbf_fusion, self).__init__()

        self.softmax = nn.Softmax(dim=1)

    def forward(self, feat, lbf):
        batch_size = feat.shape[0]
        n_feats = feat.shape[1]

        attention_vectors = torch.cat([feat,lbf], dim=1)
        attention_vectors = attention_vectors.view(batch_size, 2, n_feats, 1, 1)
        # stx()
        attention_vectors = self.softmax(attention_vectors)
        w0, w2 = attention_vectors[:, 0, :, :, :],attention_vectors[:, 1, :, :, :]

        x = feat * w0 + lbf * w2
        # x = feat * 0 + lbf * w2

        return x

class CSAF(nn.Module):
    def __init__(self, in_chnls, ratio=4):
        super(CSAF, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d((1, 1))
        self.compress1 = nn.Conv2d(in_chnls, in_chnls // ratio, 1, 1, 0)
        self.compress2 = nn.Conv2d(in_chnls // ratio, in_chnls // ratio, 1, 1, 0)
        self.excitation = nn.Conv2d(in_chnls // ratio, in_chnls, 1, 1, 0)

    def forward(self, x0, x2, x4):
        out0 = self.squeeze(x0)
        out2 = self.squeeze(x2)
        out4 = self.squeeze(x4)
        out = torch.cat([out0, out2, out4], dim=1)
        out = self.compress1(out)
        out = F.relu(out)
        out = self.compress2(out)
        out = F.relu(out)
        out = self.excitation(out)
        out = F.sigmoid(out)
        w0, w2, w4 = torch.chunk(out, 3, dim=1)
        x = x0 * w0 + x2 * w2 + x4 * w4

        return x

class fusion_2f(nn.Module):
    def __init__(self, in_chnls, ratio=4):
        super(fusion_2f, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d((1, 1))
        self.compress1 = nn.Conv2d(in_chnls, in_chnls // ratio, 1, 1, 0)
        self.compress2 = nn.Conv2d(in_chnls // ratio, in_chnls // ratio, 1, 1, 0)
        self.excitation = nn.Conv2d(in_chnls // ratio, in_chnls, 1, 1, 0)

    def forward(self, x0, x2):
        out0 = self.squeeze(x0)
        out2 = self.squeeze(x2)
        out = torch.cat([out0, out2], dim=1)
        out = self.compress1(out)
        out = F.relu(out)
        out = self.compress2(out)
        out = F.relu(out)
        out = self.excitation(out)
        out = F.sigmoid(out)
        w0, w2 = torch.chunk(out, 2, dim=1)
        x = x0 * w0 + x2 * w2

        return x

#############################################################################


class MTRB5(nn.Module):
    def __init__(self, num_feat=64, block_size=8):
        super(MTRB5, self).__init__()
        self.conv = nn.Conv2d(72, 64, 3, 1, 1)
        self.conv_dct_0 = directional_dct_layer(in_c=num_feat, out_c=num_feat)
        self.conv_dct_1 = directional_dct_layer(in_c=num_feat, out_c=num_feat)
        self.conv_dct_3 = directional_dct_layer(in_c=num_feat, out_c=num_feat)
        self.conv_dct_4 = directional_dct_layer(in_c=num_feat, out_c=num_feat)
        self.conv_dct_5 = directional_dct_layer(in_c=num_feat, out_c=num_feat)
        self.conv_dct_6 = directional_dct_layer(in_c=num_feat, out_c=num_feat)
        self.conv_dct_7 = directional_dct_layer(in_c=num_feat, out_c=num_feat)
        self.conv_dct_8 = directional_dct_layer(in_c=num_feat, out_c=num_feat)

        self.lbf0 = nn.Parameter(torch.ones(1, 64, 1, 1))
        self.weight0_conv = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.fusion_0 = lbf_fusion()

        self.lbf1 = nn.Parameter(torch.ones(1, 64, 1, 1))
        self.weight1_conv = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.fusion_1 = lbf_fusion()

        self.lbf3 = nn.Parameter(torch.ones(1, 64, 1, 1))
        self.weight3_conv = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.fusion_3 = lbf_fusion()

        self.lbf4 = nn.Parameter(torch.ones(1, 64, 1, 1))
        self.weight4_conv = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.fusion_4 = lbf_fusion()

        self.lbf5 = nn.Parameter(torch.ones(1, 64, 1, 1))
        self.weight5_conv = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.fusion_5 = lbf_fusion()

        self.lbf6 = nn.Parameter(torch.ones(1, 64, 1, 1))
        self.weight6_conv = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.fusion_6 = lbf_fusion()

        self.lbf7 = nn.Parameter(torch.ones(1, 64, 1, 1))
        self.weight7_conv = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.fusion_7 = lbf_fusion()

        self.lbf8 = nn.Parameter(torch.ones(1, 64, 1, 1))
        self.weight8_conv = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.fusion_8 = lbf_fusion()


        self.dct_weight = dct_weight(in_c=num_feat, out_c=num_feat*8)
        self.in_c = num_feat
        self.bs = block_size

        self.after_rdct = nn.Conv2d(num_feat * 8, 72, 3, 1, 1)
        self.act = nn.GELU()

        self.FDIT = FDIT_2(8)
        self.FSL = FSL(0.1)

    def forward(self, x,confeat,confeat2,confeat3):
        _, _, h, w = x.size()
        dct_feat = self.act(self.conv(x))  # torch.Size([4, 3, 3, 720, 1280])
        # mode 0
        dct_feat_0 = self.conv_dct_0(dct_feat)
        weight0 = self.weight0_conv(confeat)
        weight0 = weight0.mean(dim=[0, 2, 3], keepdim=True)
        weight0 = self.fusion_0(weight0, self.lbf0)
        weight0 = torch.clamp(weight0, min=0)
        dct_feat_0 = weight0*dct_feat_0

        out_0 = self.FDIT(dct_feat_0)
        out_0 = self.FSL(out_0)
        out_0 = F.interpolate(out_0, size=(h, w), mode='bilinear', align_corners=False)
        # mode 1
        dct_feat_1 = self.conv_dct_1(dct_feat)
        weight1 = self.weight1_conv(confeat2)
        weight1 = weight1.mean(dim=[0, 2, 3], keepdim=True)
        weight1 = self.fusion_1(weight1, self.lbf1)
        weight1 = torch.clamp(weight1, min=0)
        dct_feat_1 = weight1*dct_feat_1

        out_1 = self.FDIT(dct_feat_1)
        out_1 = self.FSL(out_1)
        out_1 = F.interpolate(out_1, size=(h, w), mode='bilinear', align_corners=False)
        # mode 3
        dct_feat_3 = self.conv_dct_3(dct_feat)
        weight3 = self.weight3_conv(confeat3)
        weight3 = weight3.mean(dim=[0, 2, 3], keepdim=True)
        weight3 = self.fusion_3(weight3, self.lbf3)
        weight3 = torch.clamp(weight3, min=0)
        dct_feat_3 = weight3*dct_feat_3

        out_3 = self.FDIT(dct_feat_3)
        out_3 = self.FSL(out_3)
        out_3 = F.interpolate(out_3, size=(h, w), mode='bilinear', align_corners=False)
        # mode 4
        dct_feat_4 = self.conv_dct_4(dct_feat)
        weight4 = self.weight4_conv(confeat)
        weight4 = weight4.mean(dim=[0, 2, 3], keepdim=True)
        weight4 = self.fusion_4(weight4, self.lbf4)
        weight4 = torch.clamp(weight4, min=0)
        dct_feat_4 = weight4*dct_feat_4

        out_4 = self.FDIT(dct_feat_4)
        out_4 = self.FSL(out_4)
        out_4 = F.interpolate(out_4, size=(h, w), mode='bilinear', align_corners=False)
        # mode 5
        dct_feat_5 = self.conv_dct_5(dct_feat)
        weight5 = self.weight5_conv(confeat)
        weight5 = weight5.mean(dim=[0, 2, 3], keepdim=True)
        weight5 = self.fusion_5(weight5, self.lbf5)
        weight5 = torch.clamp(weight5, min=0)
        dct_feat_5 = weight5*dct_feat_5

        out_5 = self.FDIT(dct_feat_5)
        out_5 = self.FSL(out_5)
        out_5 = F.interpolate(out_5, size=(h, w), mode='bilinear', align_corners=False)
        # mode 6
        dct_feat_6 = self.conv_dct_6(dct_feat)
        weight6 = self.weight6_conv(confeat)
        weight6 = weight6.mean(dim=[0, 2, 3], keepdim=True)
        weight6 = self.fusion_6(weight6, self.lbf6)
        weight6 = torch.clamp(weight6, min=0)
        dct_feat_6 = weight6*dct_feat_6

        out_6 = self.FDIT(dct_feat_6)
        out_6 = self.FSL(out_6)
        out_6 = F.interpolate(out_6, size=(h, w), mode='bilinear', align_corners=False)
        # mode 7
        dct_feat_7 = self.conv_dct_7(dct_feat)
        weight7 = self.weight7_conv(confeat)
        weight7 = weight7.mean(dim=[0, 2, 3], keepdim=True)
        weight7 = self.fusion_7(weight7, self.lbf7)
        weight7 = torch.clamp(weight7, min=0)
        dct_feat_7 = weight7*dct_feat_7

        out_7 = self.FDIT(dct_feat_7)
        out_7 = self.FSL(out_7)
        out_7 = F.interpolate(out_7, size=(h, w), mode='bilinear', align_corners=False)
        # mode 8
        dct_feat_8 = self.conv_dct_8(dct_feat)
        weight8 = self.weight8_conv(confeat)
        weight8 = weight8.mean(dim=[0, 2, 3], keepdim=True)
        weight8 = self.fusion_8(weight8, self.lbf8)
        weight8 = torch.clamp(weight8, min=0)
        dct_feat_8 = weight8*dct_feat_8

        out_8 = self.FDIT(dct_feat_8)
        out_8 = self.FSL(out_8)
        out_8 = F.interpolate(out_8, size=(h, w), mode='bilinear', align_corners=False)


        dct_weight = self.dct_weight(x)
        out_0 = torch.mul(out_0, dct_weight[:, 0: self.in_c, :, :])
        out_1 = torch.mul(out_1, dct_weight[:, self.in_c:2 * self.in_c, :, :])
        out_3 = torch.mul(out_3, dct_weight[:, 2 * self.in_c:3 * self.in_c, :, :])
        out_4 = torch.mul(out_4, dct_weight[:, 3 * self.in_c:4 * self.in_c, :, :])
        out_5 = torch.mul(out_5, dct_weight[:, 4 * self.in_c:5 * self.in_c, :, :])
        out_6 = torch.mul(out_6, dct_weight[:, 5 * self.in_c:6 * self.in_c, :, :])
        out_7 = torch.mul(out_7, dct_weight[:, 6 * self.in_c:7 * self.in_c, :, :])
        out_8 = torch.mul(out_8, dct_weight[:, 7 * self.in_c:, :, :])

        out = torch.cat([out_0, out_1, out_3, out_4, out_5, out_6, out_7, out_8], dim=1)

        out = self.after_rdct(out)
        return out



##################################################  time guide LBF
@ARCH_REGISTRY.register()
class STFNet_g(nn.Module):
    def __init__(self, nf=72):
        super(STFNet_g, self).__init__()

        self.concate_conv = nn.Conv2d(9, 64, 4, 4)
        self.conv_first = nn.Conv2d(3, nf, 4, 4)
        self.feature_extraction = make_layer(ResidualBlockNoBN, 5, num_feat=nf)
        self.feature_extraction2 = make_layer(ResidualBlockNoBN, 5, num_feat=64)
        self.feature_extraction3 = make_layer(ResidualBlockNoBN, 5, num_feat=64)
        self.feature_extraction4 = make_layer(ResidualBlockNoBN, 5, num_feat=64)
        self.conv_l2_1 = nn.Conv2d(nf, nf, 3, 2, 1)
        self.conv_l2_2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_l3_1 = nn.Conv2d(nf, nf, 3, 2, 1)
        self.conv_l3_2 = nn.Conv2d(nf, nf, 3, 1, 1)

        self.mtrb = MTRB5(num_feat=64, block_size=8)
        self.pcd_align = PCDAlignment(num_feat=nf, deformable_groups=8)

        self.before_fusion = nn.Conv2d(nf * 3, nf, 3, 1, 1)

        self.conv_before_upsample1 = nn.Sequential(nn.Conv2d(nf, nf, 3, 1, 1), nn.LeakyReLU(inplace=True))
        self.upsample1 = nn.Sequential(nn.Conv2d(nf, nf * 4 ** 2, 3, 1, 1), nn.PixelShuffle(4))
        self.conv_last1 = nn.Conv2d(nf, 3, 3, 1, 1)
        # self.conv_before_upsample1 = nn.Sequential(nn.Conv2d(nf, nf, 3, 1, 1), nn.LeakyReLU(inplace=True))
        # self.conv_last1 = nn.Conv2d(nf, 3, 3, 1, 1)

        self.apply(self._init_weights)

        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward(self, x):
        b, t, c, h, w = x.size()  # torch.Size([4, 3, 3, 720, 1280])

        feat_l1 = self.lrelu(self.conv_first(x.view(-1, c, h, w)))
        concate_feat = self.lrelu(self.concate_conv(x.view(b, -1, h, w)))
        concate_feat1 = self.feature_extraction2(concate_feat)
        concate_feat2 = self.feature_extraction3(concate_feat)
        concate_feat3 = self.feature_extraction4(concate_feat)

        feat_l1 = self.feature_extraction(feat_l1)  #change1
        feat_l1 = self.mtrb(feat_l1,concate_feat1,concate_feat2,concate_feat3) + feat_l1
        # feat_l1 = self.feature_extraction(feat_l1)  #origin
        # L2
        feat_l2 = self.lrelu(self.conv_l2_1(feat_l1))
        feat_l2 = self.lrelu(self.conv_l2_2(feat_l2))
        # L3
        feat_l3 = self.lrelu(self.conv_l3_1(feat_l2))
        feat_l3 = self.lrelu(self.conv_l3_2(feat_l3))

        feat_l1 = feat_l1.view(b, t, -1, h // 4, w // 4)
        feat_l2 = feat_l2.view(b, t, -1, h // 8, w // 8)
        feat_l3 = feat_l3.view(b, t, -1, h // 16, w // 16)



        # PCD alignment
        ref_feat_l = [feat_l1[:, 1, :, :, :].clone(), feat_l2[:, 1, :, :, :].clone(), feat_l3[:, 1, :, :, :].clone()]
        aligned_feat = []
        for i in range(t):
            nbr_feat_l = [  # neighboring feature list
                feat_l1[:, i, :, :, :].clone(), feat_l2[:, i, :, :, :].clone(),
                feat_l3[:, i, :, :, :].clone()
            ]
            aligned_feat.append(self.pcd_align(nbr_feat_l, ref_feat_l))
        aligned_feat = torch.stack(aligned_feat, dim=1)  # (b, t, c, h, w)

        aligned_feat = aligned_feat.view(b, -1, h // 4, w // 4)
        x = self.lrelu(self.before_fusion(aligned_feat))
        out_i1 = self.conv_last1(self.upsample1(self.conv_before_upsample1(x)))
        return out_i1, aligned_feat


@ARCH_REGISTRY.register()  #lbfshare
class STFNet_f(nn.Module):
    def __init__(self, nf=72):
        super(STFNet_f, self).__init__()

        self.upsample_i0 = nn.Sequential(nn.Conv2d(nf, nf, 3, 1, 1),
                                         nn.LeakyReLU(inplace=True))
        self.upsample_i1 = nn.Sequential(nn.Conv2d(nf, nf, 3, 1, 1),
                                         nn.LeakyReLU(inplace=True))
        self.upsample_i2 = nn.Sequential(nn.Conv2d(nf, nf, 3, 1, 1),
                                         nn.LeakyReLU(inplace=True))
        self.guide_i0 = GuideNN()
        self.guide_i1 = GuideNN()
        self.guide_i2 = GuideNN()

        self.slice = Slice()
        self.apply_coeffs = ApplyCoeffs()

        self.u_net = UNet(n_channels=3)
        self.smooth = nn.PReLU()

        # self.time_fusion = TIMESKFF(nf)
        self.lbf_0 = nn.Parameter(torch.ones(1, 16, 1, 1))
        self.lbf_1 = nn.Parameter(torch.ones(1, 64, 1, 1))
        self.lbf_2 = nn.Parameter(torch.ones(1, 64, 1, 1))
        self.lbf_3 = nn.Parameter(torch.ones(1, 64, 1, 1))


        self.replace_indices = torch.tensor([   #v8
            36, 37, 38, 39,
            44, 45, 46, 47,
            52, 53, 54, 55,
            60, 61, 62, 63
        ], dtype=torch.long)  # 16->48


        self.t1_DB = nn.Sequential(
            nn.Conv2d(in_channels=72*3, out_channels=64, kernel_size=3, stride=1, padding=1),
        )
        self.t1_FDIT = FDIT_2(8)
        self.t1_FSL = FSL(0.1)
        self.t1_CM2 = nn.Conv2d(in_channels=64, out_channels=72, kernel_size=1, stride=1, padding=0)


        self.t2_DB = nn.Sequential(
            nn.Conv2d(in_channels=72*3, out_channels=64, kernel_size=3, stride=1, padding=1),
        )
        self.t2_FDIT = FDIT_2(8)
        self.t2_FSL = FSL(0.1)
        self.t2_CM2 = nn.Conv2d(in_channels=64, out_channels=72, kernel_size=1, stride=1, padding=0)

        self.t3_DB = nn.Sequential(
            nn.Conv2d(in_channels=72*3, out_channels=64, kernel_size=3, stride=1, padding=1),
        )
        self.t3_FDIT = FDIT_2(8)
        self.t3_FSL = FSL(0.1)
        self.t3_CM2 = nn.Conv2d(in_channels=64, out_channels=72, kernel_size=1, stride=1, padding=0)


        self.time_fusion2 = TIMESKFF(nf)
        self.fusion_last = nn.Sequential(
            nn.Conv2d(in_channels=72, out_channels=72*16, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.PixelShuffle(4),
            nn.Conv2d(72, 3, 3, 1, 1)
        )

        self.x_r_fusion = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.Conv2d(in_channels=8, out_channels=3, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
        )
        self.downsample = nn.AdaptiveAvgPool2d((96, 256))
        self.p = nn.PReLU()

        self.r_point = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1, stride=1, padding=0)
        self.g_point = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1, stride=1, padding=0)
        self.b_point = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1, stride=1, padding=0)

    def forward(self, out_i1, aligned_feat):
        # x_r = F.interpolate(out_i1, size=(256, 256), mode='bicubic', align_corners=True)
        # # b * 3 * 64 * 256 -> b * 12 * 16 * 16 * 16
        # coeff = self.downsample(self.u_net(x_r)).reshape(-1, 18, 16, 16, 16)

        aligned_feat_i0, aligned_feat_i1, aligned_feat_i2 = torch.chunk(aligned_feat, 3, dim=1)

        F0 = self.upsample_i0(aligned_feat_i0)
        F1 = self.upsample_i1(aligned_feat_i1)
        F2 = self.upsample_i2(aligned_feat_i2)

        # F_fusion = self.time_fusion(F0,F1,F2)
        F_fusion = torch.cat([F0,F1,F2],dim=1)

        F_fusion1 = self.t1_DB(F_fusion)
        new_lbf1 = self.lbf_1.clone()
        new_lbf1[0, self.replace_indices, 0, 0] = self.lbf_0.flatten()
        lbf_1 = new_lbf1
        F_fusion1 = lbf_1*F_fusion1
        F_fusion1 = self.t1_FDIT(F_fusion1)
        F_fusion1 = self.t1_FSL(F_fusion1)
        F_fusion1 = self.t1_CM2(F_fusion1)

        F_fusion2 = self.t2_DB(F_fusion)
        new_lbf2 = self.lbf_2.clone()
        new_lbf2[0, self.replace_indices, 0, 0] = self.lbf_0.flatten()
        lbf_2 = new_lbf2
        F_fusion2 = lbf_2*F_fusion2
        F_fusion2 = self.t2_FDIT(F_fusion2)
        F_fusion2 = self.t2_FSL(F_fusion2)
        F_fusion2 = self.t2_CM2(F_fusion2)

        F_fusion3 = self.t3_DB(F_fusion)
        new_lbf3 = self.lbf_3.clone()
        new_lbf3[0, self.replace_indices, 0, 0] = self.lbf_0.flatten()
        lbf_3 = new_lbf3
        F_fusion3 = lbf_3*F_fusion3
        F_fusion3 = self.t3_FDIT(F_fusion3)
        F_fusion3 = self.t3_FSL(F_fusion3)
        F_fusion3 = self.t3_CM2(F_fusion3)

        output = self.time_fusion2(F_fusion1,F_fusion2,F_fusion3)

        output = self.fusion_last(output)
        output = self.p(self.x_r_fusion(output) * out_i1 - output + 1)
        return output


class full_STFNet(nn.Module):
    def __init__(self):
        super(full_STFNet, self).__init__()

        self.model_g = STFNet_g()
        self.model_f = STFNet_f()

    def forward(self, x):
        out1, x_feat = self.model_g(x)
        out = self.model_f(out1, x_feat)
        return out

if __name__ == '__main__':
    x = torch.rand(1, 3, 1088, 1920)
    model_g = STFNet_g()
    model_f = STFNet_f()
    out1, x_feat = model_g(x)
    out = model_f(out1, x_feat)
    print(out1.shape)
    print(x_feat.shape)
    print(out.shape)
