"""평가 지표와 데모 후처리 테스트. CLIP은 가짜 모델로 대신합니다 (네트워크 없이)."""

import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from snap2doodle.demo import ClipCategorizer, doodle_to_png, dominant_color  # noqa: E402
from snap2doodle.evaluate import (  # noqa: E402
    accuracy, evaluate_set, fid_from_features, generate, per_class_accuracy, within_class_diversity,
)
from snap2doodle.models import DoodleClassifier  # noqa: E402


def test_fid_zero_for_same_and_grows_with_shift():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(4000, 8, generator=g)
    b = torch.randn(4000, 8, generator=g)
    assert fid_from_features(a, a) == pytest.approx(0, abs=1e-6)
    near = fid_from_features(a, b)
    far = fid_from_features(a, b + 2.0)
    assert near < 0.1 and far == pytest.approx(8 * 4.0, rel=0.05)


def test_fid_matches_closed_form_for_scaled_gaussians():
    # N(0, I) vs N(0, 4I) in d dims: FID = d * (1 + 4 - 2*2) = d
    g = torch.Generator().manual_seed(1)
    a = torch.randn(20000, 4, generator=g)
    b = 2 * torch.randn(20000, 4, generator=g)
    assert fid_from_features(a, b) == pytest.approx(4.0, rel=0.05)


def test_accuracy_and_per_class():
    logits = torch.zeros(4, 345)
    logits[0, 0] = logits[1, 1] = logits[2, 0] = logits[3, 3] = 5
    y = torch.tensor([0, 1, 2, 3])
    assert accuracy(logits, y)["top1"] == 0.75
    pc = per_class_accuracy(logits, y, 345)
    assert pc[0] == 1 and pc[2] == 0


def test_diversity_zero_when_collapsed():
    y = torch.arange(3).repeat_interleave(10)
    same = torch.zeros(30, 5)
    varied = torch.randn(30, 5)
    assert within_class_diversity(same, y, 3) == 0
    assert within_class_diversity(varied, y, 3) > 0.5


def test_generate_and_evaluate_set_shapes():
    clf = DoodleClassifier().eval()
    fake_sampler = lambda y, z: torch.sigmoid(z[:, :1, None, None].expand(-1, 1, 28, 28))  # noqa: E731
    x, y = generate(fake_sampler, 16, 345, 3, "cpu")
    assert x.shape == (345 * 3, 1, 28, 28) and (y[:3] == 0).all()
    ref = clf.features(torch.rand(500, 1, 28, 28)).detach()
    out = evaluate_set(clf, x, y, ref, 345)
    assert {"top1", "top5", "fid", "diversity", "per_class"} <= set(out)
    assert out["per_class"].shape == (345,)


def test_doodle_to_png_is_transparent_outside_strokes():
    d = np.zeros((28, 28), dtype=np.float32)
    d[10:18, 14] = 1.0
    png = doodle_to_png(d, color=(200, 0, 0))
    a = np.asarray(png)
    assert png.mode == "RGBA" and png.size == (112, 112)
    assert a[0, 0, 3] == 0 and a[56, 56, 3] == 255 and tuple(a[56, 56, :3]) == (200, 0, 0)


def test_dominant_color_picks_saturated_color():
    img = Image.new("RGB", (50, 50), (250, 250, 250))
    img.paste((220, 30, 30), (0, 0, 30, 50))
    r, g, b = dominant_color(img)
    assert r > g and r > b
    assert dominant_color(Image.new("RGB", (10, 10), (128, 128, 128))) == (40, 40, 40)


def test_clip_categorizer_with_fake_model(monkeypatch):
    # transformers 없이 인터페이스만 확인: 텍스트 i번째와 이미지가 같은 방향이면 i번째 범주를 골라야 함
    cats = ["cat", "dog", "sun"]

    class FakeModel(torch.nn.Module):
        logit_scale = torch.tensor(np.log(100.0))

        @classmethod
        def from_pretrained(cls, name):
            return cls()

        def get_text_features(self, idx):
            return torch.eye(3)[idx]

        def get_image_features(self, img):
            # transformers 5.x처럼 출력 객체로 돌려주는 경우도 확인
            return types.SimpleNamespace(pooler_output=img)

    class Batch(dict):
        def to(self, device):
            return self

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, name):
            return cls()

        def __call__(self, text=None, images=None, **kw):
            if text is not None:
                return Batch(idx=torch.tensor([["cat", "dog", "sun"].index(t.split()[-1]) for t in text]))
            r = np.asarray(images)[0, 0]
            return Batch(img=torch.tensor([[float(r[0] > 128), float(r[1] > 128), float(r[2] > 128)]]))

    fake = types.ModuleType("transformers")
    fake.CLIPModel, fake.CLIPProcessor = FakeModel, FakeProcessor
    monkeypatch.setitem(sys.modules, "transformers", fake)

    clip = ClipCategorizer(cats, "cpu")
    green = Image.new("RGB", (8, 8), (0, 255, 0))
    top = clip.predict(green, top_k=2)
    assert top[0][0] == "dog" and top[0][1] > 0.9
    assert clip.predict(green, candidates=["cat", "sun"])[0][0] in ("cat", "sun")


def test_fetch_commons_photos_fills_folders_and_skips_full_ones(tmp_path, monkeypatch):
    """네트워크 없이: 목록·다운로드를 가짜로 바꿔 폴더 채우기, 출처 기록, 다시 실행 시 건너뛰기를 확인."""
    import io

    from snap2doodle import demo

    def fake_candidates(cc, **kw):
        return [{"title": f"File:{cc} {i}.jpg", "url": f"https://x/{cc}/{i}.jpg", "license": "CC BY-SA 4.0",
                 "page": f"https://commons/{i}", "artist": "<a href='u'>Someone</a>"} for i in range(3)]

    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (200, 0, 0)).save(buf, format="JPEG")
    monkeypatch.setattr(demo, "commons_candidates", fake_candidates)
    monkeypatch.setattr(demo, "_http_get", lambda url, **kw: buf.getvalue())

    mapping = {"cat": ["A", "B"], "coffee cup": ["C"]}
    added = demo.fetch_commons_photos(tmp_path, per_class=4, mapping=mapping, pause=0, log=lambda *_: None)
    assert added == 4 + 3  # cat은 두 분류에서 4장, coffee cup은 분류 하나뿐이라 3장
    assert len(list((tmp_path / "cat").iterdir())) == 4
    assert (tmp_path / "coffee cup" / "coffee_cup_commons_1.jpg").exists()
    lines = (tmp_path / "sources.csv").read_text(encoding="utf-8-sig").splitlines()
    assert lines[0].startswith("file,category") and len(lines) == 1 + 7
    assert "Someone" in lines[1] and "<a" not in lines[1]

    # 다시 실행하면 이미 꽉 찬 폴더는 건너뜁니다.
    again = demo.fetch_commons_photos(tmp_path, per_class=4, mapping={"cat": ["A"]}, pause=0, log=lambda *_: None)
    assert again == 0
