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
import torch.nn.functional as F

from .config import Config
from .models import CVAE, Discriminator, DoodleClassifier, Generator, cvae_loss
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
def effect_stats(sample_fn, z_dim: int, num_classes: int, device: str, n: int = 512, seed: int = 0):
    """(라벨만 바꿨을 때 그림 차이, z만 바꿨을 때 그림 차이)를 픽셀 평균 절댓값으로 돌려줍니다.

    두 번째 값은 같은 범주 안에서 그림이 얼마나 다양한지의 대략적인 지표이기도 합니다.
    CGAN에서 이 값이 에폭마다 크게 떨어지면 모드 붕괴(같은 그림만 나옴)를 의심합니다.
    """
    g = torch.Generator().manual_seed(seed)
    z1, z2 = torch.randn(2, n, z_dim, generator=g).to(device)
    y1, y2 = torch.randint(0, num_classes, (2, n), generator=g).to(device)
    a = sample_fn(y1, z1)
    by_label = (a - sample_fn(y2, z1)).abs().mean()
    by_noise = (a - sample_fn(y1, z2)).abs().mean()
    return float(by_label), float(by_noise)


@torch.no_grad()
def label_effect(sample_fn, z_dim: int, num_classes: int, device: str, n: int = 512, seed: int = 0) -> float:
    """생성 모델이 범주 라벨을 실제로 쓰는지 재는 진단 값.

    (z는 같고 라벨만 다를 때 그림 차이) / (라벨은 같고 z만 다를 때 그림 차이)
    0에 가까우면 라벨을 무시하고 z만 보고 그린다는 뜻이고, 이러면 원하는 범주의 낙서가 나오지 않습니다.
    sample_fn(y, z)는 [0, 1] 이미지를 돌려주는 함수입니다.
    """
    by_label, by_noise = effect_stats(sample_fn, z_dim, num_classes, device, n, seed)
    return by_label / max(by_noise, 1e-8)


def save_checkpoint(path: Path, **state) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # 저장 도중 끊겨도 이전 체크포인트가 깨지지 않게 합니다.


def check_resume_config(state: dict, cfg: Config, section: str, name: str) -> None:
    """이어서 학습할 때 하이퍼파라미터가 체크포인트와 같은지 확인합니다.

    설정을 바꾸고 같은 이름으로 실행하면 이전 학습에 이어 붙어서, 바뀐 설정이 일부만 적용되거나
    (예: 옵티마이저 lr은 체크포인트 값으로 돌아감) 두 설정의 기록이 섞입니다. 에폭 수는 늘려도 됩니다.
    """
    saved = (state.get("config") or {}).get(section)
    if saved is None:
        return
    now = cfg.to_dict()[section]
    diff = {k: (saved.get(k), v) for k, v in now.items() if k != "epochs" and saved.get(k) != v}
    if diff:
        detail = ", ".join(f"{k}: 저장된 값 {a} → 지금 {b}" for k, (a, b) in diff.items())
        raise ValueError(
            f"'{name}' 체크포인트와 설정이 다릅니다 ({detail}). "
            f"설정을 바꿨다면 RUN_NAME(name)을 새 이름으로 바꿔 처음부터 학습하세요."
        )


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
        check_resume_config(state, cfg, "cvae", name)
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


# ---------------------------------------------------------------------------
# 조건 B: CGAN
# ---------------------------------------------------------------------------

def build_cgan(cfg: Config, device: str) -> tuple[Generator, Discriminator]:
    g = Generator(cfg.cgan.noise_dim, cfg.num_classes, cfg.cgan.label_embed_dim).to(device)
    d = Discriminator(cfg.num_classes, spectral_norm=cfg.cgan.spectral_norm).to(device)
    return g, d


def train_cgan(
    cfg: Config,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    categories: list[str],
    epochs: int | None = None,
    max_steps_per_epoch: int | None = None,
    resume: bool = True,
    name: str = "cgan",
    log: Callable[[str], None] = print,
):
    """CGAN을 학습하고 (생성자, 판별자, 기록)을 돌려줍니다.

    한 배치마다 판별자 1번, 생성자 1번 갱신합니다. 가짜 낙서의 범주는 같은 배치의 진짜 낙서
    범주를 그대로 써서 범주 분포를 맞춥니다.
    에폭마다 기록하는 값:
      loss_d, loss_g     판별자·생성자 손실
      d_real, d_fake     판별자가 진짜·가짜에 준 평균 확률 (둘 다 0 또는 1에 붙으면 학습이 무너진 것)
      label_effect       생성자가 범주 라벨을 쓰는 정도 (CVAE와 같은 방법)
      noise_diversity    같은 범주에서 z만 바꿨을 때 그림 차이. 크게 떨어지면 모드 붕괴 의심
    """
    device = str(x_train.device)
    c = cfg.cgan
    epochs = epochs or c.epochs
    set_seed(cfg.seed)

    gen, disc = build_cgan(cfg, device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=c.lr_g, betas=(c.beta1, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=c.lr_d, betas=(c.beta1, 0.999))
    ckpt_path = cfg.paths.checkpoint_dir / f"{name}_last.pt"
    out_dir = cfg.paths.output_dir / name
    history: list[dict] = []
    start_epoch = 0

    if resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        check_resume_config(state, cfg, "cgan", name)
        gen.load_state_dict(state["generator"])
        disc.load_state_dict(state["discriminator"])
        opt_g.load_state_dict(state["opt_g"])
        opt_d.load_state_dict(state["opt_d"])
        history = state["history"]
        start_epoch = state["epoch"]
        log(f"체크포인트에서 이어서 학습: {start_epoch}에폭까지 끝난 상태")

    grid_y, grid_z = fixed_grid_inputs(cfg, categories, c.noise_dim, device)
    n, bs = len(x_train), c.batch_size
    steps = n // bs
    if max_steps_per_epoch:
        steps = min(steps, max_steps_per_epoch)
    log(f"파라미터 생성자 {count_params(gen):,}개 + 판별자 {count_params(disc):,}개 | "
        f"에폭당 {steps}배치 | 장치 {device}")

    real_t = torch.full((bs,), c.real_label, device=device)
    fake_t = torch.zeros(bs, device=device)
    ones_t = torch.ones(bs, device=device)
    gen.train()
    disc.train()
    for epoch in range(start_epoch + 1, epochs + 1):
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.time()
        g_rng = torch.Generator().manual_seed(cfg.seed + epoch)
        perm = torch.randperm(n, generator=g_rng).to(device)
        sums = torch.zeros(4, device=device)
        for s in range(steps):
            idx = perm[s * bs:(s + 1) * bs]
            xb, yb = x_train[idx].float(), y_train[idx]
            z = torch.randn(bs, c.noise_dim, device=device)
            fake = gen(z, yb)

            # 판별자: 진짜는 진짜로, 가짜는 가짜로
            d_real = disc(xb, yb)
            d_fake = disc(fake.detach(), yb)
            loss_d = (F.binary_cross_entropy_with_logits(d_real, real_t)
                      + F.binary_cross_entropy_with_logits(d_fake, fake_t))
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            # 생성자: 판별자가 가짜를 진짜로 보게 (non-saturating 손실)
            loss_g = F.binary_cross_entropy_with_logits(disc(fake, yb), ones_t)
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()

            sums += torch.stack([loss_d.detach(), loss_g.detach(),
                                 torch.sigmoid(d_real).mean().detach(),
                                 torch.sigmoid(d_fake).mean().detach()])
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        m = (sums / steps).tolist()
        record = {"epoch": epoch, "loss_d": m[0], "loss_g": m[1], "d_real": m[2], "d_fake": m[3],
                  "epoch_seconds": time.time() - t0,
                  "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else 0.0}

        gen.eval()
        imgs = gen.sample(grid_y, grid_z)
        by_label, by_noise = effect_stats(gen.sample, c.noise_dim, cfg.num_classes, device)
        record["label_effect"] = by_label / max(by_noise, 1e-8)
        record["noise_diversity"] = by_noise
        gen.train()
        history.append(record)

        fig = plot_grid(imgs, row_labels=cfg.eval.grid_classes, ncols=cfg.eval.grid_per_class,
                        title=f"CGAN epoch {epoch}", save_path=out_dir / f"epoch_{epoch:02d}.png")
        plt.close(fig)
        # 생성자만 에폭별로 따로 남깁니다(약 4MB). GAN은 뒤 에폭이 더 나쁠 수 있어서(모드 붕괴)
        # 나중에 가장 좋은 에폭을 골라 평가할 수 있게 합니다.
        save_checkpoint(cfg.paths.checkpoint_dir / f"{name}_G_epoch{epoch:02d}.pt",
                        generator=gen.state_dict(), epoch=epoch)
        save_checkpoint(ckpt_path, generator=gen.state_dict(), discriminator=disc.state_dict(),
                        opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(),
                        epoch=epoch, history=history, config=cfg.to_dict())
        save_history(out_dir / "history.json", history)
        log(f"[{epoch:2d}/{epochs}] D {record['loss_d']:.3f} G {record['loss_g']:.3f} | "
            f"D(진짜) {record['d_real']:.2f} D(가짜) {record['d_fake']:.2f} | "
            f"라벨 효과 {record['label_effect']:.2f} 다양성 {record['noise_diversity']:.3f} | "
            f"{record['epoch_seconds']:.0f}초 | GPU {record['peak_gpu_mb']:.0f}MB")
        # 첫 두 에폭은 아직 그림이 덜 잡혀 값이 낮을 수 있어서 3에폭부터 봅니다.
        if c.stop_diversity and epoch >= 3 and record["noise_diversity"] < c.stop_diversity:
            log(f"다양성 {record['noise_diversity']:.3f}이 기준 {c.stop_diversity}보다 낮아 모드 붕괴로 보고 "
                f"학습을 멈춥니다. 에폭별 생성자 파일에서 가장 좋은 에폭을 골라 쓰세요.")
            break

    gen.eval()
    return gen, disc, history


def suggest_best_epoch(history: list[dict], min_diversity: float = 0.17) -> int:
    """에폭별 기록에서 평가에 쓸 생성자 에폭을 고릅니다.

    다양성이 min_diversity 이상(진짜 낙서 약 0.21의 80%)인 에폭 중 가장 늦은 에폭을 고릅니다.
    늦을수록 그림이 더 다듬어져 있고, 다양성 조건으로 모드 붕괴한 에폭은 뺍니다.
    조건을 만족하는 에폭이 없으면 다양성이 가장 큰 에폭을 고릅니다.
    """
    ok = [h["epoch"] for h in history if h["noise_diversity"] >= min_diversity]
    if ok:
        return max(ok)
    return max(history, key=lambda h: h["noise_diversity"])["epoch"]


def load_generator(cfg: Config, device: str, name: str = "cgan", epoch: int | None = None,
                   path: Path | None = None) -> Generator:
    """저장된 CGAN 생성자를 평가 모드로 불러옵니다.

    epoch를 주면 그 에폭의 생성자(checkpoints/<name>_G_epochXX.pt), 아니면 마지막(<name>_last.pt).
    """
    if path is None:
        path = (cfg.paths.checkpoint_dir / f"{name}_G_epoch{epoch:02d}.pt" if epoch
                else cfg.paths.checkpoint_dir / f"{name}_last.pt")
    state = torch.load(path, map_location=device)
    gen, _ = build_cgan(cfg, device)
    gen.load_state_dict(state["generator"])
    gen.eval()
    return gen


# ---------------------------------------------------------------------------
# 평가용 분류기
# ---------------------------------------------------------------------------

@torch.no_grad()
def classifier_accuracy(model: DoodleClassifier, x: torch.Tensor, y: torch.Tensor,
                        batch_size: int = 2048) -> dict:
    """top-1, top-5 정확도. x는 [0, 1] 이미지."""
    was_training = model.training
    model.eval()
    top1 = top5 = 0
    for i in range(0, len(x), batch_size):
        logits = model(x[i:i + batch_size].float())
        t5 = logits.topk(5, dim=1).indices
        yb = y[i:i + batch_size]
        top1 += (t5[:, 0] == yb).sum().item()
        top5 += (t5 == yb[:, None]).any(dim=1).sum().item()
    model.train(was_training)
    return {"top1": top1 / len(x), "top5": top5 / len(x)}


def train_classifier(
    cfg: Config,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int | None = None,
    max_steps_per_epoch: int | None = None,
    resume: bool = True,
    name: str = "classifier",
    log: Callable[[str], None] = print,
):
    """진짜 Quick, Draw! 데이터로 평가용 분류기를 학습하고 (모델, 기록)을 돌려줍니다.

    학습률은 에폭마다 코사인으로 줄입니다. 평가 데이터 정확도가 생성 낙서 정확도의 기준선이 됩니다.
    """
    device = str(x_train.device)
    c = cfg.classifier
    epochs = epochs or c.epochs
    set_seed(cfg.seed)

    model = DoodleClassifier(cfg.num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=c.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ckpt_path = cfg.paths.checkpoint_dir / f"{name}_last.pt"
    out_dir = cfg.paths.output_dir / name
    history: list[dict] = []
    start_epoch = 0

    if resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        check_resume_config(state, cfg, "classifier", name)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        history = state["history"]
        start_epoch = state["epoch"]
        log(f"체크포인트에서 이어서 학습: {start_epoch}에폭까지 끝난 상태")

    n, bs = len(x_train), c.batch_size
    steps = n // bs
    if max_steps_per_epoch:
        steps = min(steps, max_steps_per_epoch)
    log(f"파라미터 {count_params(model):,}개 | 에폭당 {steps}배치 | 장치 {device}")

    model.train()
    for epoch in range(start_epoch + 1, epochs + 1):
        t0 = time.time()
        g_rng = torch.Generator().manual_seed(cfg.seed + epoch)
        perm = torch.randperm(n, generator=g_rng).to(device)
        sums = torch.zeros(2, device=device)
        for s in range(steps):
            idx = perm[s * bs:(s + 1) * bs]
            logits = model(x_train[idx].float())
            yb = y_train[idx]
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += torch.stack([loss.detach(), (logits.argmax(1) == yb).float().mean()])
        sched.step()
        m = (sums / steps).tolist()
        acc = classifier_accuracy(model, x_test, y_test)
        record = {"epoch": epoch, "train_loss": m[0], "train_acc": m[1],
                  "test_top1": acc["top1"], "test_top5": acc["top5"],
                  "epoch_seconds": time.time() - t0}
        history.append(record)
        save_checkpoint(ckpt_path, model=model.state_dict(), optimizer=opt.state_dict(),
                        scheduler=sched.state_dict(), epoch=epoch, history=history,
                        config=cfg.to_dict())
        save_history(out_dir / "history.json", history)
        log(f"[{epoch}/{epochs}] 학습 손실 {m[0]:.3f} 정확도 {m[1]:.3f} | "
            f"평가 top-1 {acc['top1']:.3f} top-5 {acc['top5']:.3f} | {record['epoch_seconds']:.0f}초")

    model.eval()
    return model, history


def load_classifier(cfg: Config, device: str, name: str = "classifier",
                    path: Path | None = None) -> DoodleClassifier:
    """저장된 평가용 분류기를 평가 모드로 불러옵니다."""
    path = path or cfg.paths.checkpoint_dir / f"{name}_last.pt"
    state = torch.load(path, map_location=device)
    model = DoodleClassifier(cfg.num_classes).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model
