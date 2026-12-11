"""조건 A: 조건부 VAE (CVAE).

인코더 q(z|x,y)가 낙서와 범주를 보고 잠재 분포의 평균·로그분산을 내고,
디코더 p(x|z,y)가 잠재 벡터와 범주로 낙서를 다시 그립니다.

손실 (계획서):
    L = -E_q[log p(x|z,y)] + KL(q(z|x,y) || N(0, I))
픽셀마다 베르누이 분포로 보고 재구성 항을 BCE로 계산합니다.
생성할 때는 인코더 없이 z ~ N(0, I)와 범주만 디코더에 넣습니다.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .decoder import DoodleDecoder


class CVAEEncoder(nn.Module):
    def __init__(self, latent_dim: int, num_classes: int = 345, label_embed_dim: int = 32):
        super().__init__()
        self.label_embed = nn.Embedding(num_classes, label_embed_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),   # 28 → 14
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 14 → 7
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7 + label_embed_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x).flatten(1)
        h = self.fc(torch.cat([h, self.label_embed(y)], dim=1))
        return self.fc_mu(h), self.fc_logvar(h)


class CVAE(nn.Module):
    def __init__(self, latent_dim: int = 32, num_classes: int = 345, label_embed_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = CVAEEncoder(latent_dim, num_classes, label_embed_dim)
        self.decoder = DoodleDecoder(latent_dim, num_classes, label_embed_dim)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """재매개변수화: z = mu + sigma * eps. 샘플링을 미분 가능하게 만듭니다."""
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        mu, logvar = self.encoder(x, y)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z, y), mu, logvar

    @torch.no_grad()
    def sample(self, y: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """범주 y로 낙서를 생성합니다. 반환값은 [0, 1] 이미지 (B, 1, 28, 28)."""
        if z is None:
            z = torch.randn(len(y), self.latent_dim, device=y.device)
        return torch.sigmoid(self.decoder(z, y))


def cvae_loss(logits: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,
              kl_weight: float = 1.0):
    """샘플당 평균 손실을 (전체, 재구성, KL)로 돌려줍니다. 전체 = 재구성 + kl_weight * KL.

    재구성: 784픽셀 BCE의 합 = -log p(x|z,y)
    KL: 가우시안 두 개 사이의 닫힌 형태 -0.5 * Σ(1 + logvar - mu² - exp(logvar))
    """
    b = x.size(0)
    recon = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / b
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / b
    return recon + kl_weight * kl, recon, kl
