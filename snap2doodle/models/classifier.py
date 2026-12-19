"""평가용 Quick, Draw! CNN 분류기.

진짜 데이터로만 학습해 두고, 생성한 낙서를 넣어 의도한 범주로 맞히는지(조건 충족률)를 봅니다.
마지막 은닉층(256차원) 특징은 분류기 기반 FID와 범주 내 다양성 계산에 씁니다.
28×28 흑백이라 Inception 대신 이 분류기를 씁니다 (계획서 "평가 방법").
"""

from __future__ import annotations

import torch
from torch import nn


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class DoodleClassifier(nn.Module):
    feature_dim = 256

    def __init__(self, num_classes: int = 345):
        super().__init__()
        self.conv = nn.Sequential(
            _block(1, 32),    # 28 → 14
            _block(32, 64),   # 14 → 7
            _block(64, 128),  # 7 → 3
        )
        self.features_head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 3 * 3, self.feature_dim),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.feature_dim, num_classes))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """마지막 은닉층 특징 (B, 256). FID와 다양성 계산에 씁니다."""
        return self.features_head(self.conv(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(x))
