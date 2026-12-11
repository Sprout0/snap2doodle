"""CVAE 디코더와 CGAN 생성자가 함께 쓰는 낙서 디코더.

두 조건의 결과 차이를 "학습 목적(재구성+KL vs 적대 손실)의 차이"로 설명하려면
그림을 그리는 네트워크는 똑같아야 합니다. 그래서 구조를 이 파일 하나로 두고
CVAE(잠재 32차원)와 CGAN(잡음 100차원)이 입력 차원만 바꿔 씁니다.

구조: [z ; 라벨 임베딩] → 전결합 → 128×7×7
      → 전치 합성곱 128→64 (7→14) → 전치 합성곱 64→32 (14→28) → 전치 합성곱 32→1 (28→28)
      각 전치 합성곱 층의 입력에 라벨 임베딩(32채널)을 함께 붙입니다.
출력은 시그모이드 전의 로짓입니다. CVAE는 BCEWithLogits에 바로 쓰고,
CGAN과 이미지로 볼 때는 시그모이드를 씌웁니다.
"""

from __future__ import annotations

import torch
from torch import nn


class DoodleDecoder(nn.Module):
    def __init__(self, z_dim: int, num_classes: int = 345, label_embed_dim: int = 32):
        super().__init__()
        self.z_dim = z_dim
        e = label_embed_dim
        self.label_embed = nn.Embedding(num_classes, e)
        self.fc = nn.Sequential(
            nn.Linear(z_dim + e, 128 * 7 * 7),
            nn.BatchNorm1d(128 * 7 * 7),
            nn.ReLU(inplace=True),
        )
        # 조건부 모델은 라벨을 무시하고 z만 보고 그리기 쉬워서, 라벨 정보가 마지막 층까지
        # 직접 닿도록 전치 합성곱 각 층의 입력에도 라벨 임베딩을 채널로 붙입니다.
        # 1층: 7×7 → 14×14
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(128 + e, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # 2층: 14×14 → 28×28
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(64 + e, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # 3층: 28×28 유지, 채널 1개로 모음
        self.out = nn.ConvTranspose2d(32 + e, 1, kernel_size=3, stride=1, padding=1)

    @staticmethod
    def _with_label(h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """특징맵 h 뒤에 라벨 임베딩을 같은 크기의 채널로 펼쳐 붙입니다."""
        return torch.cat([h, emb[:, :, None, None].expand(-1, -1, h.size(2), h.size(3))], dim=1)

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """z: (B, z_dim), y: (B,) 범주 번호 → (B, 1, 28, 28) 로짓."""
        emb = self.label_embed(y)
        h = self.fc(torch.cat([z, emb], dim=1)).view(-1, 128, 7, 7)
        h = self.up1(self._with_label(h, emb))
        h = self.up2(self._with_label(h, emb))
        return self.out(self._with_label(h, emb))
