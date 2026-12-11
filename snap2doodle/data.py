"""Quick, Draw! 28x28 비트맵 데이터 준비와 불러오기.

범주마다 .npy 파일이 수십~수백 MB라서 통째로 받으면 345개 범주가 약 37GB입니다.
.npy는 짧은 헤더 뒤에 (N, 784) uint8 배열이 그대로 이어 붙은 형식이므로,
HTTP Range 요청으로 헤더와 앞쪽 몇천 행만 받으면 됩니다.
범주당 3,300행이면 약 2.6MB, 345개 범주 전체가 약 0.9GB입니다.

저장 형식 (quickdraw_28.npz):
    x_train  uint8 (345*3000, 28, 28)   획 255, 배경 0
    y_train  int16 (345*3000,)          범주 번호 0~344
    x_test   uint8 (345*300, 28, 28)
    y_test   int16 (345*300,)
    categories  str (345,)              범주 이름, 번호 순서
학습할 때는 load_dataset()이 [0, 1] 실수로 바꿔 줍니다(획 1, 배경 0).
"""

from __future__ import annotations

import ast
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .config import Config, get_config

# 헤더 길이는 범주마다 같지만(80바이트) 형식상 바뀔 수 있으므로 넉넉히 받습니다.
_HEADER_FETCH_BYTES = 1024
_PIXELS = 28 * 28


# ---------------------------------------------------------------------------
# 범주 목록
# ---------------------------------------------------------------------------

def fetch_categories(cfg: Config | None = None) -> list[str]:
    """345개 범주 이름을 공식 목록 순서대로 받아 옵니다. 이 순서가 라벨 번호가 됩니다."""
    cfg = cfg or get_config()
    text = _http_get(cfg.data.categories_url).decode("utf-8")
    cats = [line.strip() for line in text.splitlines() if line.strip()]
    if len(cats) != cfg.num_classes:
        raise ValueError(f"범주 수가 {len(cats)}개입니다. {cfg.num_classes}개를 기대했습니다.")
    return cats


def category_url(name: str, cfg: Config | None = None) -> str:
    """범주 이름의 .npy 주소. 'The Eiffel Tower'처럼 공백이 있는 이름은 %20으로 바꿉니다."""
    cfg = cfg or get_config()
    return f"{cfg.data.npy_base_url}/{urllib.parse.quote(name)}.npy"


# ---------------------------------------------------------------------------
# .npy 범위 읽기
# ---------------------------------------------------------------------------

def parse_npy_header(buf: bytes) -> tuple[int, str, tuple[int, ...]]:
    """.npy 앞부분 바이트에서 (데이터 시작 위치, dtype, shape)를 읽습니다.

    형식: b'\\x93NUMPY' + 버전 2바이트 + 헤더 길이(v1: 2바이트, v2 이상: 4바이트)
    + 파이썬 dict 문자열.
    """
    if buf[:6] != b"\x93NUMPY":
        raise ValueError("npy 파일이 아닙니다 (매직 바이트 불일치).")
    major = buf[6]
    if major == 1:
        header_len = int.from_bytes(buf[8:10], "little")
        start = 10
    else:
        header_len = int.from_bytes(buf[8:12], "little")
        start = 12
    end = start + header_len
    if len(buf) < end:
        raise ValueError("헤더를 다 읽지 못했습니다. 더 많은 바이트가 필요합니다.")
    header = ast.literal_eval(buf[start:end].decode("latin1"))
    if header.get("fortran_order"):
        raise ValueError("fortran_order 배열은 지원하지 않습니다.")
    return end, header["descr"], tuple(header["shape"])


def fetch_npy_rows(url: str, n_rows: int, retries: int = 4) -> np.ndarray:
    """원격 .npy에서 앞쪽 n_rows 행만 받아 (n_rows, 784) uint8로 돌려줍니다."""
    head = _http_get(url, byte_range=(0, _HEADER_FETCH_BYTES - 1), retries=retries)
    offset, descr, shape = parse_npy_header(head)
    if descr not in ("|u1", "<u1", "u1"):
        raise ValueError(f"예상과 다른 dtype: {descr}")
    if len(shape) != 2 or shape[1] != _PIXELS:
        raise ValueError(f"예상과 다른 shape: {shape}")
    n = min(n_rows, shape[0])
    body = _http_get(url, byte_range=(offset, offset + n * _PIXELS - 1), retries=retries)
    if len(body) != n * _PIXELS:
        raise IOError(f"{url}: {n * _PIXELS}바이트를 기대했는데 {len(body)}바이트를 받았습니다.")
    return np.frombuffer(body, dtype=np.uint8).reshape(n, _PIXELS)


def _http_get(url: str, byte_range: tuple[int, int] | None = None, retries: int = 4) -> bytes:
    """간단한 GET. 네트워크 오류는 2, 4, 8초 간격으로 다시 시도합니다."""
    headers = {"User-Agent": "snap2doodle-data-prep"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
                # 서버가 Range를 무시하고 전체를 보낸 경우(200) 필요한 부분만 잘라 씁니다.
                if byte_range is not None and resp.status == 200:
                    data = data[byte_range[0]: byte_range[1] + 1]
                return data
        except Exception as err:  # noqa: BLE001 - 어떤 네트워크 오류든 재시도
            last_err = err
            if attempt < retries:
                time.sleep(2 ** (attempt + 1))
    raise IOError(f"다운로드 실패: {url}") from last_err


# ---------------------------------------------------------------------------
# 데이터셋 만들기
# ---------------------------------------------------------------------------

def _cache_path(cache_dir: Path, name: str, n_rows: int) -> Path:
    return cache_dir / f"{name.replace(' ', '_')}_{n_rows}.npy"


def download_category(name: str, cfg: Config) -> np.ndarray:
    """한 범주의 앞쪽 행을 받아 캐시에 저장합니다. 이미 있으면 캐시를 씁니다."""
    n_rows = cfg.data.rows_per_class
    path = _cache_path(cfg.paths.cache_dir, name, n_rows)
    if path.exists():
        return np.load(path)
    rows = fetch_npy_rows(category_url(name, cfg), n_rows)
    if rows.shape[0] < n_rows:
        raise ValueError(f"'{name}' 범주는 {rows.shape[0]}장뿐이라 {n_rows}장을 채울 수 없습니다.")
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, rows)
    tmp.replace(path)  # 다 쓴 뒤에 이름을 바꿔서, 끊겨도 깨진 캐시가 남지 않게 합니다.
    return rows


def split_rows(rows: np.ndarray, n_train: int, n_test: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """한 범주의 행을 섞은 뒤 학습·평가로 나눕니다. 시드가 같으면 결과도 같습니다."""
    idx = np.random.default_rng(seed).permutation(rows.shape[0])[: n_train + n_test]
    return rows[idx[:n_train]], rows[idx[n_train:]]


def build_dataset(
    cfg: Config | None = None,
    categories: Iterable[str] | None = None,
    out_path: Path | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> Path:
    """범주별로 받아 학습·평가로 나누고 하나의 npz로 저장합니다.

    categories를 주면 그 범주만 받습니다(빠른 시험용). 기본은 345개 전체.
    progress(완료 수, 전체 수, 범주 이름) 콜백으로 진행 상황을 알려 줍니다.
    """
    cfg = cfg or get_config()
    cfg.paths.make_dirs()
    cats = list(categories) if categories is not None else fetch_categories(cfg)
    out_path = Path(out_path) if out_path is not None else cfg.paths.dataset_file

    rows_by_cat: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=cfg.data.num_workers) as pool:
        futures = {pool.submit(download_category, c, cfg): c for c in cats}
        for done, fut in enumerate(as_completed(futures), start=1):
            name = futures[fut]
            rows_by_cat[name] = fut.result()
            if progress:
                progress(done, len(cats), name)

    n_tr, n_te = cfg.data.train_per_class, cfg.data.test_per_class
    size = cfg.data.image_size
    x_train = np.empty((len(cats) * n_tr, size, size), dtype=np.uint8)
    x_test = np.empty((len(cats) * n_te, size, size), dtype=np.uint8)
    y_train = np.repeat(np.arange(len(cats), dtype=np.int16), n_tr)
    y_test = np.repeat(np.arange(len(cats), dtype=np.int16), n_te)
    for label, name in enumerate(cats):
        # 범주마다 시드를 다르게 해서 섞되, 전체 결과는 cfg.seed로 재현되게 합니다.
        tr, te = split_rows(rows_by_cat[name], n_tr, n_te, seed=cfg.seed + label)
        x_train[label * n_tr:(label + 1) * n_tr] = tr.reshape(-1, size, size)
        x_test[label * n_te:(label + 1) * n_te] = te.reshape(-1, size, size)

    # 획과 배경 말고는 대부분 0이라 압축하면 Drive에 저장·로드가 훨씬 빠릅니다.
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        x_train=x_train, y_train=y_train,
        x_test=x_test, y_test=y_test,
        categories=np.array(cats),
    )
    tmp.replace(out_path)
    return out_path


# ---------------------------------------------------------------------------
# 불러오기
# ---------------------------------------------------------------------------

def load_arrays(path: Path | None = None) -> dict[str, np.ndarray]:
    """npz를 uint8 그대로 불러옵니다."""
    path = Path(path) if path is not None else get_config().paths.dataset_file
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_dataset(path: Path | None = None, device: str | None = None):
    """학습용 텐서로 불러옵니다.

    반환: (x_train, y_train, x_test, y_test, categories)
      x는 float32 (N, 1, 28, 28), 값 범위 [0, 1] (획 1, 배경 0)
      y는 int64 (N,)
    device='cuda'로 주면 데이터 전체를 GPU에 올려 둡니다.
    학습 데이터 103.5만 장이 float32로 약 3.2GB라 T4(16GB)에 들어갑니다.
    """
    import torch  # torch 없이도 데이터 준비는 할 수 있도록 여기서 불러옵니다.

    a = load_arrays(path)

    def to_x(x: np.ndarray) -> "torch.Tensor":
        t = torch.from_numpy(x).unsqueeze(1)
        if device is not None:
            t = t.to(device)
        return t.float().div_(255.0)

    def to_y(y: np.ndarray) -> "torch.Tensor":
        t = torch.from_numpy(y.astype(np.int64))
        return t.to(device) if device is not None else t

    cats = [str(c) for c in a["categories"]]
    return to_x(a["x_train"]), to_y(a["y_train"]), to_x(a["x_test"]), to_y(a["y_test"]), cats
