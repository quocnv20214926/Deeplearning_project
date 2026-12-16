"""[Owner: TV3] MIL ranking loss (Sultani et al., CVPR 2018) and RTFM top-k loss (Tian et al., ICCV 2021)."""
import torch
import torch.nn.functional as F


def mil_ranking_loss(s_anom, s_norm, lambda_smooth=8e-5, lambda_sparse=8e-5):
    """s_anom, s_norm: (B, S) segment scores of anomalous / normal videos."""
    rank = torch.relu(1.0 - s_anom.max(1).values + s_norm.max(1).values).mean()
    smooth = ((s_anom[:, 1:] - s_anom[:, :-1]) ** 2).sum(1).mean()
    sparse = s_anom.sum(1).mean()
    return rank + lambda_smooth * smooth + lambda_sparse * sparse


def rtfm_mil_loss(s_anom, s_norm, f_anom=None, f_norm=None, topk=3, margin=10.0,
                  lambda_fm=1e-3, lambda_smooth=8e-5, lambda_sparse=8e-5):
    """Top-k MIL ranking + BCE + feature magnitude separability (RTFM-style).

    s_anom, s_norm: (B, S) segment scores in [0, 1].
    f_anom, f_norm: (B, S, D) features after the temporal conv (optional; if given, top-k is chosen by ||f||_2).
    """
    k = max(1, min(int(topk), s_anom.shape[1], s_norm.shape[1]))
    if f_anom is not None and f_norm is not None:
        mag_a = torch.linalg.vector_norm(f_anom, dim=-1)
        mag_n = torch.linalg.vector_norm(f_norm, dim=-1)
        top_mag_a, idx_a = torch.topk(mag_a, k, dim=1)
        top_mag_n, idx_n = torch.topk(mag_n, k, dim=1)
        top_sa = s_anom.gather(1, idx_a).mean(1)
        top_sn = s_norm.gather(1, idx_n).mean(1)
        fm_loss = torch.relu(margin - top_mag_a.mean(1) + top_mag_n.mean(1)).mean()
    else:
        top_sa = torch.topk(s_anom, k, dim=1).values.mean(1)
        top_sn = torch.topk(s_norm, k, dim=1).values.mean(1)
        fm_loss = s_anom.new_tensor(0.0)

    rank = torch.relu(1.0 - top_sa + top_sn).mean()
    pa = top_sa.clamp(1e-6, 1.0 - 1e-6)
    pn = top_sn.clamp(1e-6, 1.0 - 1e-6)
    bce = 0.5 * (
        F.binary_cross_entropy(pa, torch.ones_like(pa))
        + F.binary_cross_entropy(pn, torch.zeros_like(pn))
    )
    smooth = ((s_anom[:, 1:] - s_anom[:, :-1]) ** 2).sum(1).mean()
    sparse = s_anom.sum(1).mean()
    return rank + 0.5 * bce + lambda_fm * fm_loss + lambda_smooth * smooth + lambda_sparse * sparse
