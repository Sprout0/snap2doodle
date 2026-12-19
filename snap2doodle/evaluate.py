"""5단계 평가: 두 조건(CVAE, CGAN)의 생성 낙서를 같은 기준으로 비교합니다.

지표 (계획서 "평가 방법"):
    조건 충족률      평가용 분류기가 의도한 범주를 맞히는 비율 (top-1, top-5). 진짜 평가 데이터 정확도가 기준선
    분류기 특징 FID  분류기 마지막 은닉층(256차원) 특징의 평균·공분산으로 계산한 프레셰 거리. 낮을수록 진짜에 가까움
    범주 내 다양성    같은 범주 샘플 쌍의 특징 거리 평균. 진짜 데이터 값에 가까울수록 좋음 (작으면 모드 붕괴)
    학습 비용        파라미터 수, 에폭당 시간, 최대 GPU 메모리 (학습 기록에서 읽음)
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from .models import DoodleClassifier


@torch.no_grad()
def generate(sample_fn: Callable, z_dim: int, num_classes: int, per_class: int,
             device: str, seed: int = 42, batch_size: int = 2048):
    """범주마다 per_class장씩 생성합니다. 반환: (x [N,1,28,28] 0~1, y [N])."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(num_classes, device=device).repeat_interleave(per_class)
    xs = []
    for yb in y.split(batch_size):
        z = torch.randn(len(yb), z_dim, generator=g).to(device)
        xs.append(sample_fn(yb, z))
    return torch.cat(xs), y


@torch.no_grad()
def classify(clf: DoodleClassifier, x: torch.Tensor, batch_size: int = 2048):
    """(로짓, 256차원 특징)을 돌려줍니다."""
    clf.eval()
    logits, feats = [], []
    for xb in x.split(batch_size):
        f = clf.features(xb.float())
        feats.append(f)
        logits.append(clf.fc(f))
    return torch.cat(logits), torch.cat(feats)


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> dict:
    top5 = logits.topk(5, dim=1).indices
    return {"top1": (top5[:, 0] == y).float().mean().item(),
            "top5": (top5 == y[:, None]).any(1).float().mean().item()}


def per_class_accuracy(logits: torch.Tensor, y: torch.Tensor, num_classes: int) -> np.ndarray:
    correct = torch.zeros(num_classes, device=y.device).scatter_add_(0, y, (logits.argmax(1) == y).float())
    return (correct / torch.bincount(y, minlength=num_classes).clamp_min(1)).cpu().numpy()


def fid_from_features(f1: torch.Tensor, f2: torch.Tensor) -> float:
    """프레셰 거리 = |μ1-μ2|² + Tr(Σ1 + Σ2 - 2(Σ1Σ2)^{1/2}).

    (Σ1Σ2)^{1/2}의 대각합은 Σ1^{1/2} Σ2 Σ1^{1/2}(대칭 양의 준정부호)의 고유값 제곱근 합과 같아서,
    scipy 없이 대칭 고유값 분해만으로 안정적으로 계산합니다.
    """
    a = f1.double().cpu().numpy()
    b = f2.double().cpu().numpy()
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    w, v = np.linalg.eigh(s1)
    s1_half = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = s1_half @ s2 @ s1_half
    tr_sqrt = np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_sqrt)


def within_class_diversity(feats: torch.Tensor, y: torch.Tensor, num_classes: int,
                           pairs_per_class: int = 50, seed: int = 0) -> float:
    """같은 범주 안에서 무작위 샘플 쌍의 특징 L2 거리 평균 (범주 전체 평균)."""
    g = torch.Generator().manual_seed(seed)
    dists = []
    for c in range(num_classes):
        idx = (y == c).nonzero().squeeze(1).cpu()
        if len(idx) < 2:
            continue
        i = idx[torch.randint(len(idx), (pairs_per_class,), generator=g)]
        j = idx[torch.randint(len(idx), (pairs_per_class,), generator=g)]
        keep = i != j
        d = (feats[i[keep]] - feats[j[keep]]).norm(dim=1)
        dists.append(d.mean())
    return float(torch.stack(dists).mean())


def evaluate_set(clf: DoodleClassifier, x: torch.Tensor, y: torch.Tensor, ref_feats: torch.Tensor,
                 num_classes: int) -> dict:
    """한 묶음(진짜 또는 생성)의 지표를 모두 계산합니다. ref_feats는 진짜 평가 데이터 특징."""
    logits, feats = classify(clf, x)
    out = accuracy(logits, y)
    out["fid"] = fid_from_features(feats, ref_feats)
    out["diversity"] = within_class_diversity(feats, y, num_classes)
    out["per_class"] = per_class_accuracy(logits, y, num_classes)
    return out
