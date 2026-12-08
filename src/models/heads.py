"""[Owner: TV3] Head dùng chung cho mọi backbone."""
import torch
import torch.nn as nn


class ClsHead(nn.Module):
    """Chế độ (a): phân loại 14 lớp. score bất thường = 1 - softmax[normal]."""

    def __init__(self, feat_dim, num_classes=14, p=0.5):
        super().__init__()
        self.fc = nn.Sequential(nn.Dropout(p), nn.Linear(feat_dim, num_classes))

    def forward(self, f):
        return self.fc(f)


class MILHead(nn.Module):
    """Chế độ (b): chấm điểm bất thường cho từng segment (Sultani et al. 2018)."""

    def __init__(self, feat_dim, p=0.6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 512), nn.ReLU(), nn.Dropout(p),
            nn.Linear(512, 32), nn.Dropout(p),
            nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x):            # (B, S, D) -> (B, S)
        return self.net(x).squeeze(-1)


class RTFMMILHead(nn.Module):
    """Chế độ (b) nâng cao (kiểu RTFM, Tian et al. ICCV 2021):
    Multi-scale dilated 1D Temporal Conv (dilation 1, 2, 4) + residual + scoring head.
    Tương thích cả chuỗi (B, S, D) lẫn suy luận online 1 snippet (B, 1, D).
    """

    def __init__(self, feat_dim, hidden_dim=512, p=0.6):
        super().__init__()
        c = max(feat_dim // 4, 32)
        self.conv_d1 = nn.Conv1d(feat_dim, c, kernel_size=3, padding=1, dilation=1)
        self.conv_d2 = nn.Conv1d(feat_dim, c, kernel_size=3, padding=2, dilation=2)
        self.conv_d4 = nn.Conv1d(feat_dim, c, kernel_size=3, padding=4, dilation=4)
        self.conv_id = nn.Conv1d(feat_dim, c, kernel_size=1)
        self.proj = nn.Conv1d(4 * c, feat_dim, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(p)
        self.norm = nn.LayerNorm(feat_dim)
        self.scorer = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Dropout(p),
            nn.Linear(32, 1), nn.Sigmoid(),
        )

    def encode_temporal(self, x):    # (B, S, D) -> (B, S, D)
        t = x.transpose(1, 2)        # (B, D, S)
        h = torch.cat([
            self.act(self.conv_d1(t)),
            self.act(self.conv_d2(t)),
            self.act(self.conv_d4(t)),
            self.act(self.conv_id(t)),
        ], dim=1)
        h = self.proj(h).transpose(1, 2)
        return self.norm(x + self.drop(h))

    def forward_with_features(self, x):  # (B, S, D) -> ((B, S), (B, S, D))
        h = self.encode_temporal(x)
        return self.scorer(h).squeeze(-1), h

    def forward(self, x):            # (B, S, D) -> (B, S)
        scores, _ = self.forward_with_features(x)
        return scores


def build_mil_head(feat_dim, head_type="mlp", p=0.6, hidden_dim=512):
    """Tạo MIL head theo tên ('mlp' = Sultani mặc định, 'rtfm' = Temporal Conv)."""
    kind = (head_type or "mlp").lower()
    if kind in ("mlp", "sultani"):
        return MILHead(feat_dim, p=p)
    if kind == "rtfm":
        return RTFMMILHead(feat_dim, hidden_dim=hidden_dim, p=p)
    raise ValueError(f"head_type không hợp lệ: {head_type!r} (chọn 'mlp' hoặc 'rtfm')")
