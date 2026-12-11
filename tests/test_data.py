"""데이터 준비 모듈 테스트. 네트워크가 필요한 테스트는 SNAP2DOODLE_NETWORK_TESTS=1일 때만 돕니다."""

import io
import os

import numpy as np
import pytest

from snap2doodle.config import Paths, get_config
from snap2doodle.data import (
    build_dataset,
    category_url,
    fetch_categories,
    fetch_npy_rows,
    load_arrays,
    parse_npy_header,
    split_rows,
)

network = pytest.mark.skipif(
    os.environ.get("SNAP2DOODLE_NETWORK_TESTS") != "1",
    reason="네트워크 테스트는 SNAP2DOODLE_NETWORK_TESTS=1로 켭니다.",
)


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def test_parse_npy_header_matches_numpy():
    arr = np.arange(5 * 784, dtype=np.uint8).reshape(5, 784)
    raw = _npy_bytes(arr)
    offset, descr, shape = parse_npy_header(raw[:1024])
    assert descr == "|u1"
    assert shape == (5, 784)
    # 헤더 뒤 바이트를 그대로 읽으면 원래 배열과 같아야 합니다.
    got = np.frombuffer(raw[offset:offset + 2 * 784], dtype=np.uint8).reshape(2, 784)
    np.testing.assert_array_equal(got, arr[:2])


def test_parse_npy_header_rejects_non_npy():
    with pytest.raises(ValueError):
        parse_npy_header(b"not a numpy file" * 10)


def test_split_rows_is_reproducible_and_disjoint():
    rows = np.arange(20)[:, None].repeat(3, axis=1)
    tr1, te1 = split_rows(rows, 15, 5, seed=1)
    tr2, te2 = split_rows(rows, 15, 5, seed=1)
    np.testing.assert_array_equal(tr1, tr2)
    np.testing.assert_array_equal(te1, te2)
    assert set(tr1[:, 0]).isdisjoint(te1[:, 0])
    assert len(tr1) == 15 and len(te1) == 5


def test_category_url_encodes_spaces():
    assert category_url("The Eiffel Tower").endswith("/The%20Eiffel%20Tower.npy")


def test_config_defaults_follow_plan():
    cfg = get_config()
    assert cfg.seed == 42
    assert cfg.data.rows_per_class == 3300
    assert cfg.cvae.latent_dim == 32 and cfg.cgan.noise_dim == 100
    assert cfg.cvae.batch_size == cfg.cgan.batch_size == 256


@network
def test_grid_classes_exist():
    cats = fetch_categories()
    assert len(cats) == 345
    missing = [c for c in get_config().eval.grid_classes if c not in cats]
    assert not missing, f"범주 목록에 없는 이름: {missing}"


@network
def test_fetch_rows_matches_full_file_prefix():
    rows = fetch_npy_rows(category_url("The Eiffel Tower"), 10)
    assert rows.shape == (10, 784) and rows.dtype == np.uint8
    assert rows.max() == 255 and rows.min() == 0


@network
def test_build_small_dataset(tmp_path):
    cfg = get_config()
    cfg.paths = Paths(root=tmp_path)
    cfg.data.train_per_class, cfg.data.test_per_class = 20, 5
    out = build_dataset(cfg, categories=["cat", "The Eiffel Tower"])
    a = load_arrays(out)
    assert a["x_train"].shape == (40, 28, 28)
    assert a["x_test"].shape == (10, 28, 28)
    assert list(a["y_train"][:20]) == [0] * 20 and list(a["y_train"][20:]) == [1] * 20
    assert list(a["categories"]) == ["cat", "The Eiffel Tower"]
