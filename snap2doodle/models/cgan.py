"""조건 B: 조건부 GAN (CGAN).

생성자 G(z, y)는 CVAE 디코더와 똑같은 DoodleDecoder를 쓰고 (잡음 100차원),
판별자 D(x, y)는 낙서와 범주를 함께 보고 "진짜 낙서이면서 그 범주인가"를 판단합니다.

손실 (계획서):
    min_G max_D  E[log D(x, y)] + E[log(1 - D(G(z, y), y))]
실제 구현은 생성자 쪽에 흔히 쓰는 non-saturating 형태(-log D(G(z, y), y))를 씁니다.
학습 초반 생성자 기울기가 사라지지 않게 하려는 표준적인 방법입니다 (Goodfellow et al., 2014).
"""

from __future__ import annotations

import torch
from torch import nn

from .decoder import DoodleDecoder


class Generator(nn.Module):
    def __init__(self, noise_dim: int = 100, num_classes: int = 345, label_embed_dim: int = 32):
        super().__init__()
        self.noise_dim = noise_dim
        self.net = DoodleDecoder(noise_dim, num_classes, label_embed_dim)

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """[0, 1] 이미지 (B, 1, 28, 28)."""
        return torch.sigmoid(self.net(z, y))

    @torch.no_grad()
    def sample(self, y: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        if z is None:
            z = torch.randn(len(y), self.noise_dim, device=y.device)
        return self(z, y)


class Discriminator(nn.Module):
    """범주 라벨을 28×28 한 장짜리 채널로 임베딩해 낙서 옆에 붙여 판별합니다."""

    def __init__(self, num_classes: int = 345):
        super().__init__()
        self.label_map = nn.Embedding(num_classes, 28 * 28)
        self.net = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=4, stride=2, padding=1),    # 28 → 14
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 14 → 7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), # 7 → 4
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """로짓 (B,). 클수록 '진짜 낙서이고 범주가 맞다'."""
        m = self.label_map(y).view(-1, 1, 28, 28)
        return self.net(torch.cat([x, m], dim=1)).squeeze(1)
