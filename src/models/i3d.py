"""[Owner: TV2] M2: Kinetics-400 pretrained I3D-R50 (PyTorchVideo `i3d_r50`).

Same interface as TV1's R2Plus1DBackbone: (B, 3, T, H, W) -> features (B, 2048);
the head (ClsHead/MILHead) is attached separately in heads.py; set_freeze("none" | "backbone" | "partial").

Difference from the original: the PyTorchVideo head uses a FIXED-size AvgPool3d (for 224 inputs), which does not fit
the shared 16x112x112 clip protocol -> the head is dropped and replaced with AdaptiveAvgPool3d(1).
"""
import torch.nn as nn


def load_pytorchvideo(name, pretrained=True, **kwargs):
    """Load a PyTorchVideo model by name (e.g. "i3d_r50", "x3d_s"). Shared with x3d.py (TV4).
    Prefers pytorchvideo.models.hub, falls back to torch.hub (needs Internet)."""
    import torch
    if not hasattr(torch.jit, "script"):
        # torch >= 2.16 removed torch.jit.script, which fvcore (a pytorchvideo dependency) calls at import time.
        # The decorated helpers are never used by our models, so an identity decorator is enough.
        torch.jit.script = lambda obj=None, *args, **kwargs: obj
    try:
        from pytorchvideo.models import hub
    except ImportError:
        hub = None
    if hub is not None and hasattr(hub, name):
        return getattr(hub, name)(pretrained=pretrained, **kwargs)
    return torch.hub.load("facebookresearch/pytorchvideo", name, pretrained=pretrained, **kwargs)


class I3DBackbone(nn.Module):
    """stem + 4 stages (res2..res5) of I3D-R50 (PyTorchVideo), original head removed.

    (B, 3, T, H, W) -> features (B, 2048); the head (ClsHead/MILHead) is attached separately in heads.py.
    pytorchvideo's i3d_r50 has 7 blocks [stem, res2, pool, res3, res4, res5, head]: a parameter-free MaxPool3d sits
    between res2 and res3, so the "stages" here are the blocks WITH parameters, in order:
    self.stages[0] = stem, [1..4] = res2..res5.
    set_freeze("none" | "backbone" | "partial"): "partial" freezes stem + res2 + res3 and fine-tunes only res4, res5.
    BatchNorm in the frozen part keeps its statistics during training.
    """

    feat_dim = 2048

    def __init__(self, pretrained=True):
        super().__init__()
        blocks = list(load_pytorchvideo("i3d_r50", pretrained).blocks)
        body = blocks[:-1]  # drop the head
        self.body = nn.ModuleList(body)
        self.stages = [b for b in body if any(True for _ in b.parameters())]  # not re-registered (already in body)
        if len(self.stages) != 5:
            raise RuntimeError(f"i3d_r50: expected 5 blocks with parameters (stem + 4 stages), found {len(self.stages)}; "
                               f"blocks: {[type(b).__name__ for b in blocks]}")
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.frozen = []

    def set_freeze(self, mode="none"):
        n = {"none": 0, "partial": 3, "backbone": 5}[mode]
        for i, stage in enumerate(self.stages):
            stage.requires_grad_(i >= n)
        self.frozen = self.stages[:n]
        return self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        for stage in self.frozen:
            stage.eval()
        return self

    def forward(self, x):
        for block in self.body:
            x = block(x)
        return self.pool(x).flatten(1)


def build_i3d(num_classes, pretrained=True):
    m = I3DBackbone(pretrained)
    return m, m.feat_dim
