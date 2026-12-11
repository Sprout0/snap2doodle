"""여러 단계에서 같이 쓰는 도구: 시드 고정, 장치 선택, 낙서 그리드 그리기."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np


def set_seed(seed: int = 42) -> None:
    """파이썬·NumPy·PyTorch 난수를 한 번에 고정합니다."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device() -> str:
    """GPU가 있으면 'cuda', 없으면 'cpu'."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def plot_grid(
    images: np.ndarray,
    row_labels: Sequence[str] | None = None,
    ncols: int = 8,
    title: str | None = None,
    save_path: str | Path | None = None,
    invert: bool = True,
):
    """(N, 28, 28) 또는 (N, 1, 28, 28) 이미지를 격자로 그립니다.

    invert=True면 흰 바탕에 검은 선으로 보여 줘서 실제 낙서처럼 보입니다.
    값은 uint8(0~255)이나 실수(0~1) 모두 받습니다.
    """
    import matplotlib.pyplot as plt

    if hasattr(images, "detach"):  # torch 텐서도 받습니다.
        images = images.detach().cpu().numpy()
    images = np.asarray(images)
    if images.ndim == 4:
        images = images[:, 0]
    if images.dtype != np.uint8:
        images = (np.clip(images, 0, 1) * 255).astype(np.uint8)
    if invert:
        images = 255 - images

    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.0, nrows * 1.05), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if i < n:
            ax.imshow(images[i], cmap="gray", vmin=0, vmax=255)
        if row_labels is not None and i % ncols == 0 and i // ncols < len(row_labels):
            ax.set_ylabel(row_labels[i // ncols], rotation=0, ha="right", va="center", fontsize=9)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
