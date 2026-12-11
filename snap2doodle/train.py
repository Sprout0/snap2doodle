"""학습 루프와 학습 중 기록(체크포인트, 손실, 샘플 그리드).

데이터 전체를 GPU에 올려 둔 상태에서 무작위 순서로 배치를 잘라 쓰므로
DataLoader가 필요 없고 데이터 로딩 때문에 느려지지 않습니다.

매 에폭 끝에 저장하는 것 (계획서 "Colab 학습 설정"):
    checkpoints/<이름>_last.pt          모델·옵티마이저·에폭·기록 → 세션이 끊기면 여기서 재개
    outputs/<이름>/epoch_XX.png         고정 범주 10개 × 8장 샘플 그리드 (같은 잠재 벡터)
    outputs/<이름>/history.json         에폭별 손실, 시간, 최대 GPU 메모리
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import torch

from .config import Config
from .models import CVAE, cvae_loss
from .utils import plot_grid, set_seed


# ---------------------------------------------------------------------------
# 공통 도구 (CGAN 단계에서도 그대로 씀)
# ---------------------------------------------------------------------------

def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def fixed_grid_inputs(cfg: Config, categories: list[str], z_dim: int, device: str):
    """에폭마다 같은 그림을 비교할 수 있도록 고정된 (라벨, 잠재 벡터)를 만듭니다."""
    labels = [categories.index(c) for c in cfg.eval.grid_classes for _ in range(cfg.eval.grid_per_class)]
    g = torch.Generator().manual_seed(cfg.seed)
    z = torch.randn(len(labels), z_dim, generator=g)
    return torch.tensor(labels, device=device), z.to(device)


@torch.no_grad()
def label_effect(sample_fn, z_dim: int, num_classes: int, device: str, n: int = 512, seed: int = 0) -> float:
    """생성 모델이 범주 라벨을 실제로 쓰는지 재는 진단 값.

    (z는 같고 라벨만 다를 때 그림 차이) / (라벨은 같고 z만 다를 때 그림 차이)
    0에 가까우면 라벨을 무시하고 z만 보고 그린다는 뜻이고, 이러면 원하는 범주의 낙서가 나오지 않습니다.
    sample_fn(y, z)는 [0, 1] 이미지를 돌려주는 함수입니다.
    """
    g = torch.Generator().manual_seed(seed)
    z1, z2 = torch.randn(2, n, z_dim, generator=g).to(device)
    y1, y2 = torch.randint(0, num_classes, (2, n), generator=g).to(device)
    a = sample_fn(y1, z1)
    by_label = (a - sample_fn(y2, z1)).abs().mean()
    by_noise = (a - sample_fn(y1, z2)).abs().mean()
    return float(by_label / by_noise.clamp_min(1e-8))


def save_checkpoint(path: Path, **state) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # 저장 도중 끊겨도 이전 체크포인트가 깨지지 않게 합니다.


def save_history(path: Path, history: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=1))


def plot_history(history: list[dict], keys: list[str], title: str, save_path: Path | None = None):
    """에폭별 손실 곡선. keys 예: ['train_loss', 'test_loss']."""
    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = [h["epoch"] for h in history]
    for k in keys:
        ax.plot(epochs, [h[k] for h in history], marker="o", label=k)
    ax.set_xlabel("epoch")
    ax.set_ylabel(", ".join(keys) if len(keys) == 1 else "loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 조건 A: CVAE
# ---------------------------------------------------------------------------

def build_cvae(cfg: Config, device: str) -> CVAE:
    return CVAE(cfg.cvae.latent_dim, cfg.num_classes, cfg.cvae.label_embed_dim).to(device)


@torch.no_grad()
def evaluate_cvae(model: CVAE, x: torch.Tensor, y: torch.Tensor, batch_size: int = 2048,
                  kl_weight: float = 1.0) -> dict:
    """평가 데이터의 평균 손실(전체·재구성·KL)."""
    model.eval()
    totals = torch.zeros(3, device=x.device)
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].float()
        logits, mu, logvar = model(xb, y[i:i + batch_size])
        loss, recon, kl = cvae_loss(logits, xb, mu, logvar, kl_weight)
        totals += torch.stack([loss, recon, kl]) * len(xb)
    model.train()
    t = (totals / len(x)).tolist()
    return {"test_loss": t[0], "test_recon": t[1], "test_kl": t[2]}


def train_cvae(
    cfg: Config,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    categories: list[str],
    epochs: int | None = None,
    max_steps_per_epoch: int | None = None,
    resume: bool = True,
    name: str = "cvae",
    log: Callable[[str], None] = print,
):
    """CVAE를 학습하고 (모델, 기록)을 돌려줍니다.

    epochs: 목표 에폭 수(기본 cfg.cvae.epochs). 체크포인트가 있으면 이어서 그 에폭까지 학습합니다.
    max_steps_per_epoch: 빠른 시험용으로 에폭당 배치 수를 제한합니다.
    """
    device = str(x_train.device)
    epochs = epochs or cfg.cvae.epochs
    set_seed(cfg.seed)

    model = build_cvae(cfg, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.cvae.lr)
    ckpt_path = cfg.paths.checkpoint_dir / f"{name}_last.pt"
    out_dir = cfg.paths.output_dir / name
    history: list[dict] = []
    start_epoch = 0

    if resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        start_epoch = state["epoch"]
        log(f"체크포인트에서 이어서 학습: {start_epoch}에폭까지 끝난 상태")

    grid_y, grid_z = fixed_grid_inputs(cfg, categories, cfg.cvae.latent_dim, device)
    n, bs = len(x_train), cfg.cvae.batch_size
    steps = n // bs  # 마지막 자투리 배치는 버립니다 (BatchNorm이 작은 배치에 약함).
    if max_steps_per_epoch:
        steps = min(steps, max_steps_per_epoch)
    log(f"파라미터 {count_params(model):,}개 | 에폭당 {steps}배치 | 장치 {device}")

    model.train()
    for epoch in range(start_epoch + 1, epochs + 1):
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.time()
        # 에폭마다 시드를 정해 두면 재개해도 같은 순서로 섞입니다.
        g = torch.Generator().manual_seed(cfg.seed + epoch)
        perm = torch.randperm(n, generator=g).to(device)
        sums = torch.zeros(3, device=device)
        for s in range(steps):
            idx = perm[s * bs:(s + 1) * bs]
            xb, yb = x_train[idx].float(), y_train[idx]
            logits, mu, logvar = model(xb, yb)
            loss, recon, kl = cvae_loss(logits, xb, mu, logvar, cfg.cvae.kl_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += torch.stack([loss.detach(), recon.detach(), kl.detach()])
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        train = (sums / steps).tolist()
        record = {
            "epoch": epoch,
            "train_loss": train[0], "train_recon": train[1], "train_kl": train[2],
            **evaluate_cvae(model, x_test, y_test, kl_weight=cfg.cvae.kl_weight),
            "epoch_seconds": time.time() - t0,
            "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else 0.0,
        }
        # 고정 범주 샘플 그리드 (같은 z라서 에폭 사이 변화를 그대로 비교할 수 있음)
        model.eval()
        imgs = model.sample(grid_y, grid_z)
        record["label_effect"] = label_effect(model.sample, cfg.cvae.latent_dim, cfg.num_classes, device)
        model.train()
        history.append(record)

        fig = plot_grid(imgs, row_labels=cfg.eval.grid_classes, ncols=cfg.eval.grid_per_class,
                        title=f"CVAE epoch {epoch}", save_path=out_dir / f"epoch_{epoch:02d}.png")
        plt.close(fig)

        save_checkpoint(ckpt_path, model=model.state_dict(), optimizer=opt.state_dict(),
                        epoch=epoch, history=history, config=cfg.to_dict())
        save_history(out_dir / "history.json", history)
        log(f"[{epoch:2d}/{epochs}] 학습 {record['train_loss']:.2f} "
            f"(재구성 {record['train_recon']:.2f}, KL {record['train_kl']:.2f}) | "
            f"평가 {record['test_loss']:.2f} | 라벨 효과 {record['label_effect']:.2f} | "
            f"{record['epoch_seconds']:.0f}초 | "
            f"GPU {record['peak_gpu_mb']:.0f}MB")

    model.eval()
    return model, history


def load_cvae(cfg: Config, device: str, name: str = "cvae", path: Path | None = None) -> CVAE:
    """저장된 CVAE(checkpoints/<name>_last.pt)를 불러와 평가 모드로 돌려줍니다."""
    path = path or cfg.paths.checkpoint_dir / f"{name}_last.pt"
    state = torch.load(path, map_location=device)
    model = build_cvae(cfg, device)
    model.load_state_dict(state["model"])
    model.eval()
    return model
