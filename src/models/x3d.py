"""[Owner: TV4] (modified by TV3 when checking the heads with every backbone — see note below)"""
import torch.nn as nn

from .i3d import load_pytorchvideo


def build_x3d(num_classes, pretrained=True):
    """X3D-S from PyTorchVideo (lightweight model for real-time/CPU).
    TODO(TV4): try MoViNet-A0 as an alternative; standard X3D-S uses 13 frames, 160px.

    The original head uses an AvgPool3d with a fixed (13, 5, 5) kernel for 13x160 clips -> fails on 16x112 clips (feature
    map 16x4x4). Replaced with AdaptiveAvgPool3d(1) inside ProjectedPool."""
    m = load_pytorchvideo("x3d_s", pretrained)
    head = m.blocks[-1]
    feat_dim = head.proj.in_features
    head.pool.pool = nn.AdaptiveAvgPool3d(1)
    head.proj = nn.Identity()
    head.activation = nn.Identity()
    return m, feat_dim
