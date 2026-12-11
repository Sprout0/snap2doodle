"""1단계: Quick, Draw! 데이터를 받아 quickdraw_28.npz로 저장합니다.

사용 예:
    python scripts/prepare_data.py                      # 345개 범주 전체
    python scripts/prepare_data.py --categories cat dog # 몇 개 범주만 빠르게 시험
    python scripts/prepare_data.py --root /content/drive/MyDrive/snap2doodle
"""

import argparse
import sys
import time
from pathlib import Path

# 저장소 루트에서 바로 실행할 수 있게 패키지 경로를 추가합니다.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from snap2doodle.config import Paths, get_config  # noqa: E402
from snap2doodle.data import build_dataset, load_arrays  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Quick, Draw! 28x28 데이터 준비")
    p.add_argument("--root", type=Path, help="저장 폴더 (기본: Colab이면 Drive)")
    p.add_argument("--categories", nargs="*", help="일부 범주만 받기")
    p.add_argument("--out", type=Path, help="저장할 npz 경로")
    p.add_argument("--train-per-class", type=int)
    p.add_argument("--test-per-class", type=int)
    args = p.parse_args()

    cfg = get_config()
    if args.root:
        cfg.paths = Paths(root=args.root)
    if args.train_per_class:
        cfg.data.train_per_class = args.train_per_class
    if args.test_per_class:
        cfg.data.test_per_class = args.test_per_class

    start = time.time()

    def progress(done: int, total: int, name: str) -> None:
        if done % 25 == 0 or done == total:
            print(f"  {done}/{total} 범주 완료 (마지막: {name}, {time.time() - start:.0f}초)")

    out = build_dataset(cfg, categories=args.categories, out_path=args.out, progress=progress)
    a = load_arrays(out)
    size_mb = out.stat().st_size / 1e6
    print(f"저장 완료: {out} ({size_mb:.1f}MB, {time.time() - start:.0f}초)")
    for k in ("x_train", "y_train", "x_test", "y_test", "categories"):
        print(f"  {k}: {a[k].shape} {a[k].dtype}")


if __name__ == "__main__":
    main()
