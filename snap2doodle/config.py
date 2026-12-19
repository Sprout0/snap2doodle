"""프로젝트 전체에서 함께 쓰는 설정.

경로, 데이터 분량, 두 모델(CVAE·CGAN)의 하이퍼파라미터를 한곳에 모아 둡니다.
비교 실험이 공정하려면 두 조건이 같은 값을 써야 하므로, 노트북과 스크립트는
여기 있는 값을 불러다 쓰고 직접 숫자를 적지 않습니다.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


def is_colab() -> bool:
    """Google Colab에서 실행 중인지 확인합니다."""
    return "COLAB_RELEASE_TAG" in os.environ or os.path.isdir("/content")


def default_root() -> Path:
    """데이터·체크포인트·그림을 저장할 기본 폴더.

    환경 변수 SNAP2DOODLE_ROOT가 있으면 그 경로를 쓰고,
    Colab이면 Google Drive(/content/drive/MyDrive/snap2doodle),
    그 밖에는 저장소 바로 아래 작업 폴더를 씁니다.
    """
    env = os.environ.get("SNAP2DOODLE_ROOT")
    if env:
        return Path(env)
    if is_colab():
        return Path("/content/drive/MyDrive/snap2doodle")
    return Path(__file__).resolve().parent.parent


@dataclass
class Paths:
    """저장 경로 모음. root만 바꾸면 나머지가 따라 바뀝니다."""

    root: Path = field(default_factory=default_root)

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def dataset_file(self) -> Path:
        # 1단계 산출물: 학습·평가 데이터를 uint8로 묶은 파일
        return self.data_dir / "quickdraw_28.npz"

    @property
    def cache_dir(self) -> Path:
        # 범주별로 받아 둔 원본 조각(약 0.9GB). 끊겨도 이어 받을 수 있게 남겨 둡니다.
        # Colab에서는 Drive 용량을 아끼려고 세션 로컬 디스크에 둡니다.
        if is_colab():
            return Path("/content/snap2doodle_cache")
        return self.data_dir / "cache"

    @property
    def checkpoint_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def output_dir(self) -> Path:
        # 샘플 그리드, 학습 곡선, 평가 결과 그림
        return self.root / "outputs"

    def make_dirs(self) -> None:
        for d in (self.data_dir, self.cache_dir, self.checkpoint_dir, self.output_dir):
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class DataConfig:
    """Quick, Draw! 데이터 준비 설정."""

    # 범주당 학습·평가 장수 (계획서: 3,000 / 300)
    train_per_class: int = 3000
    test_per_class: int = 300
    image_size: int = 28
    # 범주 목록과 npy 파일 위치 (Google Cloud Storage, CC BY 4.0)
    categories_url: str = (
        "https://raw.githubusercontent.com/googlecreativelab/"
        "quickdraw-dataset/master/categories.txt"
    )
    npy_base_url: str = (
        "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"
    )
    # 동시에 받을 범주 수
    num_workers: int = 16

    @property
    def rows_per_class(self) -> int:
        return self.train_per_class + self.test_per_class


@dataclass
class CVAEConfig:
    """조건 A: 조건부 VAE."""

    latent_dim: int = 32
    label_embed_dim: int = 32
    batch_size: int = 256
    lr: float = 1e-3
    epochs: int = 20
    # KL 항의 가중치(β). 계획서대로 1.0이 기본입니다. 학습이 진행돼도 '라벨 효과'가 0 근처에
    # 머물면(디코더가 라벨을 무시) 2~4로 올려 z에 담기는 정보를 줄이고 라벨을 쓰게 만듭니다.
    kl_weight: float = 1.0


@dataclass
class CGANConfig:
    """조건 B: 조건부 GAN. 생성자는 CVAE 디코더와 같은 구조를 씁니다."""

    noise_dim: int = 100
    label_embed_dim: int = 32
    batch_size: int = 256
    lr_g: float = 2e-4
    # 판별자 lr 절반 (계획서의 대안). 처음 2e-4로 학습했을 때 판별자가 너무 빨리 이겨 모드 붕괴가 일어났습니다.
    lr_d: float = 1e-4
    beta1: float = 0.5
    epochs: int = 20
    # 레이블 스무딩: 진짜 낙서의 목표값. 계획서의 대안대로 0.9를 씁니다.
    real_label: float = 0.9
    # 판별자 스펙트럴 정규화 (배치 정규화 대신). 시험해 볼 수 있는 대안으로 남겨 둡니다.
    # CPU 시험에서는 판별자 균형은 좋아졌지만 생성자가 훨씬 느리게 배워서, 마감을 고려해 기본은 끕니다.
    spectral_norm: bool = False
    # 범주 내 다양성이 이 값 아래로 떨어지면 모드 붕괴로 보고 학습을 멈춥니다. 진짜 낙서는 약 0.21.
    stop_diversity: float = 0.15


@dataclass
class ClassifierConfig:
    """평가용 CNN 분류기 (진짜 데이터로만 학습)."""

    batch_size: int = 512
    lr: float = 1e-3
    epochs: int = 6


@dataclass
class EvalConfig:
    """평가 설정."""

    # 평가할 때 범주마다 생성할 장수 (345 x 100 = 34,500장)
    samples_per_class: int = 100
    # 학습 중 매 에폭 저장하는 샘플 그리드: 고정 범주 10개 x 8장
    grid_classes: tuple = (
        "cat", "dog", "apple", "umbrella", "sun",
        "cloud", "house", "car", "coffee cup", "flower",
    )
    grid_per_class: int = 8


@dataclass
class Config:
    seed: int = 42
    num_classes: int = 345
    paths: Paths = field(default_factory=Paths)
    data: DataConfig = field(default_factory=DataConfig)
    cvae: CVAEConfig = field(default_factory=CVAEConfig)
    cgan: CGANConfig = field(default_factory=CGANConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["paths"] = {"root": str(self.paths.root)}
        return d


def get_config(**overrides) -> Config:
    """기본 설정을 만들고 최상위 값만 덮어씁니다. 예: get_config(seed=0)."""
    cfg = Config()
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise KeyError(f"알 수 없는 설정 항목: {key}")
        setattr(cfg, key, value)
    return cfg
