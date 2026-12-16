"""[Owner: TV3] Build models, save/load checkpoints — the shared contract between train (TV3), evaluate/benchmark (TV2) and the app (TV4).

The inference model takes Kinetics-normalised clips (B, 3, T, H, W) (src/data/transforms.py):
- mode "cls": VideoModel(backbone, ClsHead) -> logits (B, 14); anomaly score = 1 - softmax[:, Normal].
- mode "mil": VideoModel(backbone, MILHead) -> LOGIT (B,) of the anomaly probability; sigmoid(out) = MIL score.
    (MILHead ends with a Sigmoid; we return the logit to match the `evaluate.py --mil_output logit` default.)

Checkpoint format (torch.save dict):
    cls (weights/<model>_cls.pt): {"format": 1, "model": name, "mode": "cls", "classes": [...], "feat_dim": D,
                                   "state_dict": <VideoModel>, "epoch", "metrics", "cfg"}
    mil (weights/<model>_mil.pt): {"format": 1, "model": name, "mode": "mil", "feat_dim": D,
                                   "head_state_dict": <MILHead>, "backbone_ckpt": <path to cls ckpt | None>,
                                   "metrics", "cfg"}
    backbone_ckpt=None means the features come from the Kinetics-pretrained backbone (not fine-tuned).
"""
from pathlib import Path

import torch
import torch.nn as nn

from src.data.constants import CLASSES
from src.models import build_model
from src.models.heads import ClsHead, MILHead, build_mil_head
from src.utils.config import load_config

ROOT = Path(__file__).resolve().parents[2]
CKPT_FORMAT = 1


def portable_ckpt_path(path):
    """Store a relative POSIX path when inside the repo so it survives moving machines (Kaggle -> Windows)."""
    if path is None:
        return None
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def resolve_backbone_ckpt(backbone_ckpt, mil_ckpt=None):
    """Locate the backbone_ckpt file of a MIL checkpoint even when the stored path is from another machine (e.g. Kaggle)."""
    if backbone_ckpt is None:
        return None
    raw = str(backbone_ckpt)
    candidates = [Path(raw), ROOT / raw]
    basename = Path(raw.replace("\\", "/")).name
    if basename:
        if mil_ckpt is not None:
            candidates.append(Path(mil_ckpt).resolve().parent / basename)
        candidates.append(ROOT / "weights" / basename)
    seen = []
    for c in candidates:
        s = str(c)
        if s in seen:
            continue
        seen.append(s)
        if c.is_file():
            return str(c)
    raise FileNotFoundError(
        f"backbone_ckpt={backbone_ckpt!r} not found (tried: {', '.join(seen)})"
    )


def load_cfg(path, overrides=None):
    return load_config(path, overrides)


def get_class_names(cfg=None):
    """Class order = ClsHead output index (Normal at position 0)."""
    return list(CLASSES)


def normal_index(class_names, normal="NormalVideos"):
    return class_names.index(normal)


def apply_freeze(backbone, mode="none"):
    """Freeze according to cfg train.freeze if the backbone supports it; "backbone" always works."""
    if hasattr(backbone, "set_freeze"):
        backbone.set_freeze(mode)
    elif mode == "backbone":
        backbone.requires_grad_(False)
    elif mode != "none":
        print(f"[warning] {type(backbone).__name__} does not support freeze='{mode}', training everything")
    return backbone


class VideoModel(nn.Module):
    """backbone + head. For MIL: each clip is one snippet -> the head receives (B, 1, D)."""

    def __init__(self, backbone, head, mode="cls"):
        super().__init__()
        self.backbone, self.head, self.mode = backbone, head, mode

    def forward(self, x):
        f = self.backbone(x)
        if self.mode == "cls":
            return self.head(f)
        p = self.head(f[:, None, :])[:, 0]
        return torch.logit(p.float(), eps=1e-6)


def build_video_model(cfg, mode="cls", pretrained=None):
    m = cfg["model"]
    pretrained = m.get("pretrained", True) if pretrained is None else pretrained
    backbone, feat_dim = build_model(m["name"], cfg["data"]["num_classes"], pretrained=pretrained)
    if mode == "cls":
        head = ClsHead(feat_dim, cfg["data"]["num_classes"], p=m.get("dropout", 0.5))
    else:
        mil = cfg.get("mil", {})
        head = build_mil_head(
            feat_dim,
            head_type=mil.get("head", "mlp"),
            p=mil.get("dropout", 0.6),
            hidden_dim=mil.get("hidden_dim", 512),
        )
    return VideoModel(backbone, head, mode), feat_dim


def _torch_load(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=False)


def save_checkpoint(path, model, cfg, mode="cls", **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = getattr(model, "_orig_mod", model)  # unwrap torch.compile if present
    ckpt = {"format": CKPT_FORMAT, "model": cfg["model"]["name"], "mode": mode, "classes": get_class_names(cfg),
            "cfg": cfg, **extra}
    if mode == "cls":
        ckpt["state_dict"] = model.state_dict()
        ckpt["feat_dim"] = model.head.fc[-1].in_features
    torch.save(ckpt, path)
    return path


def save_mil_checkpoint(path, head, cfg, feat_dim, backbone_ckpt=None, head_type="mlp",
                        head_kwargs=None, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": CKPT_FORMAT,
        "model": cfg["model"]["name"],
        "mode": "mil",
        "feat_dim": feat_dim,
        "head_type": head_type,
        "head_kwargs": dict(head_kwargs or {}),
        "head_state_dict": head.state_dict(),
        "backbone_ckpt": portable_ckpt_path(backbone_ckpt),
        "cfg": cfg,
        **extra,
    }, path)
    return path


def load_backbone(cfg, ckpt=None, device="cpu"):
    """Backbone (no head) for feature extraction: from a cls checkpoint, or Kinetics-pretrained if ckpt=None."""
    if ckpt is None:
        backbone, feat_dim = build_model(cfg["model"]["name"], cfg["data"]["num_classes"], pretrained=True)
    else:
        state = _torch_load(ckpt)
        if state.get("mode") != "cls":
            raise ValueError(f"{ckpt}: a cls-mode checkpoint is needed to get the backbone")
        model, feat_dim = build_video_model(cfg, "cls", pretrained=False)
        model.load_state_dict(state["state_dict"])
        backbone = model.backbone
    return backbone.to(device).eval(), feat_dim


def load_model(cfg, mode, ckpt, device="cpu", backbone_ckpt=None):
    """End-to-end model in eval mode for evaluate.py / benchmark.py / the app."""
    if ckpt is None:
        raise ValueError("--ckpt is required")
    state = _torch_load(ckpt)
    if state.get("mode") != mode:
        raise ValueError(f"{ckpt} is a {state.get('mode')}-mode checkpoint, not {mode}")
    if state.get("model") != cfg["model"]["name"]:
        raise ValueError(f"{ckpt} belongs to model {state.get('model')}, the config is {cfg['model']['name']}")
    if mode == "cls":
        model, _ = build_video_model(cfg, "cls", pretrained=False)
        model.load_state_dict(state["state_dict"])
    else:
        bb_path = (
            backbone_ckpt
            if backbone_ckpt is not None
            else resolve_backbone_ckpt(state.get("backbone_ckpt"), mil_ckpt=ckpt)
        )
        backbone, _ = load_backbone(cfg, bb_path, "cpu")
        head_type = state.get("head_type", "mlp")
        head_kwargs = dict(state.get("head_kwargs") or {})
        head = build_mil_head(state["feat_dim"], head_type=head_type, **head_kwargs)
        head.load_state_dict(state["head_state_dict"])
        model = VideoModel(backbone, head, "mil")
    return model.to(device).eval()
