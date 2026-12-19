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
    """범주 라벨을 28×28 한 장짜리 채널로 임베딩해 낙서 옆에 붙여 판별합니다.

    spectral_norm=True이면 모든 합성곱·전결합 층에 스펙트럴 정규화를 걸고 배치 정규화는 뺍니다
    (Miyato et al., 2018, SN-GAN). 판별자가 너무 빨리 이겨 버리는 것을 막는 대안입니다.
    기본(False)은 배치 정규화 판별자입니다.
    """

    def __init__(self, num_classes: int = 345, spectral_norm: bool = False):
        super().__init__()
        self.label_map = nn.Embedding(num_classes, 28 * 28)
        sn = nn.utils.parametrizations.spectral_norm if spectral_norm else (lambda m: m)
        norm = (lambda c: nn.Identity()) if spectral_norm else nn.BatchNorm2d
        self.net = nn.Sequential(
            sn(nn.Conv2d(2, 64, kernel_size=4, stride=2, padding=1)),    # 28 → 14
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)),  # 14 → 7
            norm(128),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)), # 7 → 4
            norm(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            sn(nn.Linear(256 * 4 * 4, 1)),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """로짓 (B,). 클수록 '진짜 낙서이고 범주가 맞다'."""
        m = self.label_map(y).view(-1, 1, 28, 28)
        return self.net(torch.cat([x, m], dim=1)).squeeze(1)
