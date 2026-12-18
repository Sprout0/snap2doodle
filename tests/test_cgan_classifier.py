"""CGAN과 평가용 분류기 테스트 (가짜 데이터, CPU)."""

import pytest

torch = pytest.importorskip("torch")

from snap2doodle.config import Paths, get_config  # noqa: E402
from snap2doodle.models import Discriminator, DoodleClassifier, Generator  # noqa: E402
from snap2doodle.models.decoder import DoodleDecoder  # noqa: E402
from snap2doodle.train import (  # noqa: E402
    classifier_accuracy, load_classifier, load_generator, train_cgan, train_classifier,
)


def _cfg(tmp_path):
    cfg = get_config()
    cfg.paths = Paths(root=tmp_path)
    cfg.cgan.batch_size = 32
    cfg.classifier.batch_size = 32
    return cfg


def _fake_data(n_per_class=2):
    y = torch.arange(345).repeat_interleave(n_per_class)
    x = (torch.rand(len(y), 1, 28, 28) > 0.8).float()
    return x, y


def _cats(cfg):
    cats = [f"c{i}" for i in range(345)]
    cats[:10] = list(cfg.eval.grid_classes)
    return cats


def test_generator_uses_same_decoder_as_cvae():
    gen = Generator()
    assert isinstance(gen.net, DoodleDecoder)
    imgs = gen.eval().sample(torch.tensor([0, 1, 2]))
    assert imgs.shape == (3, 1, 28, 28) and imgs.min() >= 0 and imgs.max() <= 1


def test_discriminator_and_classifier_shapes():
    x, y = torch.rand(4, 1, 28, 28), torch.tensor([0, 1, 2, 344])
    assert Discriminator()(x, y).shape == (4,)
    clf = DoodleClassifier()
    assert clf(x).shape == (4, 345)
    assert clf.features(x).shape == (4, DoodleClassifier.feature_dim)


def test_train_cgan_saves_and_resumes(tmp_path):
    cfg = _cfg(tmp_path)
    x, y = _fake_data()
    logs = []
    _, _, hist = train_cgan(cfg, x, y, _cats(cfg), epochs=1, max_steps_per_epoch=3,
                            resume=False, log=logs.append)
    rec = hist[0]
    for k in ("loss_d", "loss_g", "d_real", "d_fake", "label_effect", "noise_diversity"):
        assert k in rec
    assert (tmp_path / "outputs" / "cgan" / "epoch_01.png").exists()
    _, _, hist = train_cgan(cfg, x, y, _cats(cfg), epochs=2, max_steps_per_epoch=3, log=logs.append)
    assert [h["epoch"] for h in hist] == [1, 2]
    assert isinstance(load_generator(cfg, "cpu"), Generator)
    assert (tmp_path / "checkpoints" / "cgan_G_epoch01.pt").exists()
    assert isinstance(load_generator(cfg, "cpu", epoch=1), Generator)


def test_train_classifier_and_accuracy(tmp_path):
    cfg = _cfg(tmp_path)
    x, y = _fake_data()
    model, hist = train_classifier(cfg, x, y, x[:64], y[:64], epochs=1,
                                   max_steps_per_epoch=3, resume=False, log=lambda m: None)
    assert 0 <= hist[0]["test_top1"] <= hist[0]["test_top5"] <= 1
    assert isinstance(load_classifier(cfg, "cpu"), DoodleClassifier)


def test_classifier_accuracy_counts_topk():
    class Fixed(torch.nn.Module):
        def forward(self, x):
            # 항상 0번이 1등, 1~4번이 2~5등
            out = torch.zeros(len(x), 345)
            out[:, 0], out[:, 1:5] = 10.0, 5.0
            return out
    x = torch.zeros(4, 1, 28, 28)
    acc = classifier_accuracy(Fixed(), x, torch.tensor([0, 1, 4, 100]))
    assert acc["top1"] == 0.25 and acc["top5"] == 0.75


def test_resume_with_changed_settings_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    x, y = _fake_data()
    train_cgan(cfg, x, y, _cats(cfg), epochs=1, max_steps_per_epoch=2, resume=False, log=lambda m: None)
    cfg.cgan.real_label, cfg.cgan.lr_d = 1.0, 2e-4
    with pytest.raises(ValueError, match="RUN_NAME"):
        train_cgan(cfg, x, y, _cats(cfg), epochs=2, max_steps_per_epoch=2, log=lambda m: None)
    # 새 이름이면 처음부터 학습합니다.
    _, _, hist = train_cgan(cfg, x, y, _cats(cfg), epochs=1, max_steps_per_epoch=2,
                            name="cgan_v2", log=lambda m: None)
    assert [h["epoch"] for h in hist] == [1]


def test_spectral_norm_discriminator_has_no_batchnorm():
    d = Discriminator(spectral_norm=True)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in d.modules())
    assert Discriminator(spectral_norm=False).net[3].__class__ is torch.nn.BatchNorm2d
    assert d(torch.rand(2, 1, 28, 28), torch.tensor([0, 1])).shape == (2,)


def test_suggest_best_epoch():
    from snap2doodle.train import suggest_best_epoch
    hist = [{"epoch": e, "noise_diversity": d} for e, d in
            [(1, 0.206), (2, 0.19), (3, 0.194), (4, 0.188), (5, 0.172), (6, 0.150)]]
    assert suggest_best_epoch(hist) == 5
    assert suggest_best_epoch(hist, min_diversity=0.18) == 4
    assert suggest_best_epoch([{"epoch": 1, "noise_diversity": 0.1},
                               {"epoch": 2, "noise_diversity": 0.12}]) == 2


def test_training_stops_on_low_diversity(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.cgan.stop_diversity = 10.0  # 반드시 멈추도록
    x, y = _fake_data()
    logs = []
    _, _, hist = train_cgan(cfg, x, y, _cats(cfg), epochs=5, max_steps_per_epoch=2,
                            resume=False, log=logs.append)
    assert len(hist) == 3 and any("모드 붕괴" in m for m in logs)
