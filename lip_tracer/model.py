from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class PositionalEncoding(nn.Module):
    """[x, sin(2^k x), cos(2^k x)] for k < multires."""

    def __init__(self, multires: int) -> None:
        super().__init__()
        self.out_dim = 3 * (2 * multires + 1)
        self.register_buffer("freq_bands", 2.0 ** torch.arange(multires, dtype=torch.float32),
                             persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        xb = x.unsqueeze(-2) * self.freq_bands.unsqueeze(-1)
        return torch.cat((x, torch.stack((xb.sin(), xb.cos()), dim=-2).flatten(-3)), dim=-1)


class ConvexPotentialLayer(nn.Module):
    """x -> x - 2/||W||^2 W^T relu(Wx + b), with ||W|| from one power iteration per training call."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        nn.init.orthogonal_(self.weight)
        self.register_buffer("_u", F.normalize(torch.randn(dim), dim=0, eps=1e-12))
        self.register_buffer("_sigma_sq_buf", torch.ones(1))

    def _sigma_sq(self) -> Tensor:
        if not torch.is_grad_enabled():
            return self._sigma_sq_buf
        w = self.weight
        with torch.no_grad():
            v = F.normalize(w.t() @ self._u, dim=0, eps=1e-12)
            self._u.copy_(F.normalize(w @ v, dim=0, eps=1e-12))
        u = self._u.detach().clone()
        v = F.normalize(w.t() @ u, dim=0, eps=1e-12).detach()
        sigma = torch.dot(u, w @ v)
        sigma_sq = sigma * sigma
        self._sigma_sq_buf.copy_(sigma_sq.detach())
        return sigma_sq

    def forward(self, x: Tensor) -> Tensor:
        # x may be narrower than the layer (zero-padded input): skip the padded columns
        sigma_sq = self._sigma_sq().clamp(min=1e-12)
        y = F.relu(F.linear(x, self.weight[:, :x.shape[-1]], self.bias))
        x = F.pad(x, (0, self.weight.shape[0] - x.shape[-1]))
        return x - (2.0 / sigma_sq) * F.linear(y, self.weight.t())


class MaxMin(nn.Module):
    """GroupSort with groups of two."""

    def forward(self, x: Tensor) -> Tensor:
        a, b = x.view(*x.shape[:-1], -1, 2).unbind(-1)
        return torch.stack([torch.where(a >= b, a, b), torch.where(a <= b, a, b)], dim=-1).view(x.shape)


class SDF(nn.Module):
    """f(x) = <h(x), w/||w||> + b with h a stack of CPL layers and MaxMin activations."""

    def __init__(self, hidden: int = 256, depth: int = 8, multires: int = 6) -> None:
        super().__init__()
        self.encoder = PositionalEncoding(multires)
        assert self.encoder.out_dim <= hidden
        layers: list[nn.Module] = []
        for i in range(depth):
            layers.append(ConvexPotentialLayer(hidden))
            if i < depth - 1:
                layers.append(MaxMin())
        self.net = nn.Sequential(*layers)
        self.head_weight = nn.Parameter(torch.empty(hidden))
        self.head_bias = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.head_weight, mean=0.0, std=0.02)
        self.register_buffer("_head_w_buf", self.head_weight.detach() / self.head_weight.detach().norm())

    def forward(self, x: Tensor) -> Tensor:
        h = self.net(self.encoder(x))
        if torch.is_grad_enabled():
            w = self.head_weight / torch.linalg.vector_norm(self.head_weight).clamp(min=1e-6)
            self._head_w_buf.copy_(w.detach())
        else:
            w = self._head_w_buf
        return (h * w).sum(-1) + self.head_bias.squeeze(-1)

    def load_state_dict(self, state_dict, strict: bool = True):
        # checkpoints from the research code carry an always-1 output_scale buffer
        state_dict = {k: v for k, v in state_dict.items() if k != "output_scale"}
        return super().load_state_dict(state_dict, strict=strict)
