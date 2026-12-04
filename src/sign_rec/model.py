"""Sign recognizer: landmarks of one clip -> one of 250 signs.

Version: v1. A small 1D-CNN + Transformer over time, the model family that did best in the Kaggle
"Isolated Sign Language Recognition" competition (depthwise temporal convolutions + self-attention).
All normalisation happens INSIDE the model, so the exported ONNX file takes raw MediaPipe x, y
(with NaN for missing points) and the webcam demo cannot prepare data differently from training.
Only plain ops are used (no fused attention), so ONNX export is simple.
"""
import math

import torch
import torch.nn as nn

from sign_rec.features import N_POINTS, LH, RH

__version__ = "v1"


def _nan0(x):
    return torch.where(torch.isnan(x), torch.zeros_like(x), x)


class Normalise(nn.Module):
    """(B, T, 95, 2) raw coordinates + lengths -> per-frame feature vectors (B, T, F) and frame mask (B, T)."""
    n_features = N_POINTS * 2 * 2 + 21 * 2 * 2 + 2

    def forward(self, x, length):
        B, T = x.shape[0], x.shape[1]
        fmask = torch.arange(T, device=x.device)[None, :] < length[:, None]               # B, T
        valid = (~torch.isnan(x[..., 0])) & fmask[:, :, None]                               # B, T, L
        v = valid.unsqueeze(-1).to(x.dtype)                                                 # B, T, L, 1
        x0 = _nan0(x)
        cnt = v.sum(dim=(1, 2)).clamp(min=1.0)                                              # B, 1
        centre = (x0 * v).sum(dim=(1, 2)) / cnt                                             # B, 2
        d = (x0 - centre[:, None, None, :]) * v
        std = torch.sqrt((d * d).sum(dim=(1, 2, 3)) / (2.0 * cnt[:, 0])).clamp(min=1e-3)    # B
        xn = d / std[:, None, None, None]                                                   # whole-body shape

        def hand_local(sl):                                                                 # hand shape, own scale
            h, hv = x0[:, :, sl], v[:, :, sl]
            n = hv.sum(dim=2, keepdim=True)
            hc = (h * hv).sum(dim=2, keepdim=True) / n.clamp(min=1.0)
            hd = (h - hc) * hv
            hs = torch.sqrt((hd * hd).sum(dim=(2, 3), keepdim=True) / (2.0 * n.clamp(min=1.0))).clamp(min=1e-3)
            return hd / hs, (n[..., 0, 0] > 0).to(x.dtype)                                 # (B,T,21,2), (B,T)

        lhl, lpres = hand_local(LH)
        rhl, rpres = hand_local(RH)
        both = v[:, 1:] * v[:, :-1]
        vel = torch.cat([torch.zeros_like(xn[:, :1]), (xn[:, 1:] - xn[:, :-1]) * both], dim=1)  # motion
        f = torch.cat([xn.flatten(2), lhl.flatten(2), rhl.flatten(2), vel.flatten(2),
                       lpres.unsqueeze(-1), rpres.unsqueeze(-1)], dim=-1)
        return f * fmask.unsqueeze(-1).to(f.dtype), fmask


class ConvBlock(nn.Module):
    def __init__(self, d, k, p):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.inp = nn.Linear(d, 2 * d)
        self.glu = nn.GLU(dim=-1)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.ln2 = nn.LayerNorm(d)
        self.act = nn.SiLU()
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(p)

    def forward(self, x, m):
        y = self.glu(self.inp(self.ln1(x))) * m
        y = self.dw(y.transpose(1, 2)).transpose(1, 2)
        y = self.out(self.act(self.ln2(y)))
        return (x + self.drop(y)) * m


class AttnBlock(nn.Module):
    def __init__(self, d, heads, p):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(p), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(p)

    def forward(self, x, m, keymask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4).unbind(0)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        s = s.masked_fill(~keymask, -1e4)
        a = torch.softmax(s, dim=-1) @ v
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x * m


class SignNet(nn.Module):
    def __init__(self, n_classes=250, dim=192, n_groups=2, conv_per_group=3, kernel=17, heads=4,
                 dropout=0.2, head_dropout=0.4):
        super().__init__()
        self.norm = Normalise()
        self.stem = nn.Sequential(nn.Linear(Normalise.n_features, dim), nn.LayerNorm(dim))
        self.blocks = nn.ModuleList()
        for _ in range(n_groups):
            for _ in range(conv_per_group):
                self.blocks.append(ConvBlock(dim, kernel, dropout))
            self.blocks.append(AttnBlock(dim, heads, dropout))
        self.final = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(dim, n_classes))

    def forward(self, x, length):
        f, fmask = self.norm(x, length)
        m = fmask.unsqueeze(-1).to(f.dtype)
        keymask = fmask[:, None, None, :]
        h = self.stem(f) * m
        for b in self.blocks:
            h = b(h, m, keymask) if isinstance(b, AttnBlock) else b(h, m)
        h = self.final(h) * m
        pooled = h.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


def build_model(n_classes, mcfg):
    return SignNet(n_classes=n_classes, **mcfg)
