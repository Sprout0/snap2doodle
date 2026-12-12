"""CVAE 모델과 학습 루프 테스트 (가짜 데이터, CPU)."""

import pytest

torch = pytest.importorskip("torch")

from snap2doodle.config import Paths, get_config  # noqa: E402
from snap2doodle.models import CVAE, DoodleDecoder, cvae_loss  # noqa: E402
from snap2doodle.train import load_cvae, train_cvae  # noqa: E402


def test_decoder_output_shape_for_both_noise_sizes():
    y = torch.tensor([0, 344])
    for z_dim in (32, 100):  # CVAE 잠재 32, CGAN 잡음 100
        out = DoodleDecoder(z_dim)(torch.randn(2, z_dim), y)
        assert out.shape == (2, 1, 28, 28)


def test_cvae_forward_and_loss():
    model = CVAE()
    x = torch.rand(4, 1, 28, 28).round()
    y = torch.randint(0, 345, (4,))
    logits, mu, logvar = model(x, y)
    assert logits.shape == x.shape and mu.shape == (4, 32)
    loss, recon, kl = cvae_loss(logits, x, mu, logvar)
    assert torch.isfinite(loss) and kl >= 0
    assert torch.allclose(loss, recon + kl)


def test_cvae_sample_range():
    model = CVAE().eval()
    imgs = model.sample(torch.tensor([1, 2, 3]))
    assert imgs.shape == (3, 1, 28, 28)
    assert imgs.min() >= 0 and imgs.max() <= 1


def _fake_data(n_per_class=40, classes=345):
    y = torch.arange(classes).repeat_interleave(n_per_class)
    x = (torch.rand(len(y), 1, 28, 28) > 0.8).float()
    return x, y


def test_train_cvae_saves_and_resumes(tmp_path):
    cfg = get_config()
    cfg.paths = Paths(root=tmp_path)
    cfg.cvae.batch_size = 64
    x, y = _fake_data(n_per_class=2)
    cats = [f"c{i}" for i in range(345)]
    cats[:10] = list(cfg.eval.grid_classes)
    logs = []
    _, hist = train_cvae(cfg, x, y, x[:100], y[:100], cats, epochs=1,
                         max_steps_per_epoch=3, resume=False, log=logs.append)
    assert len(hist) == 1
    assert (tmp_path / "checkpoints" / "cvae_last.pt").exists()
    assert (tmp_path / "outputs" / "cvae" / "epoch_01.png").exists()
    assert (tmp_path / "outputs" / "cvae" / "history.json").exists()

    # 이어서 학습하면 2에폭째만 추가됩니다.
    _, hist = train_cvae(cfg, x, y, x[:100], y[:100], cats, epochs=2,
                         max_steps_per_epoch=3, log=logs.append)
    assert [h["epoch"] for h in hist] == [1, 2]
    assert any("이어서" in m for m in logs)
    assert isinstance(load_cvae(cfg, "cpu"), CVAE)


def test_label_effect_detects_ignored_label():
    from snap2doodle.train import label_effect

    def ignores_label(y, z):
        return torch.sigmoid(z[:, :1, None, None].expand(-1, 1, 28, 28))

    def uses_only_label(y, z):
        return (y.float() / 345)[:, None, None, None].expand(-1, 1, 28, 28)

    assert label_effect(ignores_label, 32, 345, "cpu") < 1e-6
    assert label_effect(uses_only_label, 32, 345, "cpu") > 1e3


def test_kl_weight_scales_kl_term():
    x = torch.rand(4, 1, 28, 28).round()
    logits, mu, logvar = torch.zeros(4, 1, 28, 28), torch.ones(4, 32), torch.zeros(4, 32)
    l1, r, kl = cvae_loss(logits, x, mu, logvar, kl_weight=1.0)
    l3, _, _ = cvae_loss(logits, x, mu, logvar, kl_weight=3.0)
    assert torch.allclose(l3 - l1, 2 * kl)
