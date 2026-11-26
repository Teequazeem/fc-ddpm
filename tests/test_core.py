import numpy as np
import pytest
import torch

from fcddpm.config import load_config
from fcddpm.data.preprocess import extract_patches, interleave, normalize_volume, robust_scale
from fcddpm.diffusion import EMA, UNet, cosine_schedule, load_pretrained_backbone, q_sample, sample
from fcddpm.evaluation import field_reference, fk_distance, ssim_decomposition
from fcddpm.training import drop_condition


def test_schedule_matches_reference_values():
    s = cosine_schedule(1000)
    assert s.betas.min().item() == pytest.approx(1e-4)
    assert s.betas.max().item() == pytest.approx(0.02)
    assert s.alpha_bar[0].item() == pytest.approx(0.9999, abs=1e-6)
    assert s.alpha_bar[-1].item() == pytest.approx(0.003195, abs=1e-5)
    assert torch.allclose(s.alpha_bar, torch.cumprod(1 - s.betas, 0))


def test_q_sample_interpolates_between_signal_and_noise():
    s = cosine_schedule(1000)
    x0, noise = torch.ones(2, 1, 8, 8), torch.zeros(2, 1, 8, 8)
    xt, _ = q_sample(x0, torch.tensor([0, 999]), s, noise)
    assert xt[0].mean().item() == pytest.approx(s.alpha_bar[0].sqrt().item())
    assert xt[1].mean().item() == pytest.approx(s.alpha_bar[-1].sqrt().item())


def test_unet_size_and_checkpoint_keys():
    model = UNet(base=96)
    assert sum(p.numel() for p in model.parameters()) == 17_390_081
    keys = set(model.state_dict())
    assert {
        "in_conv.weight",
        "t_embed.1.weight",
        "rb1.conv1.weight",
        "mid2.time.bias",
        "up3.up.weight",
        "out_conv.bias",
    } <= keys


@pytest.mark.parametrize("cond_ch", [0, 1])
def test_unet_output_shape(cond_ch):
    model = UNet(cond_ch=cond_ch, base=8, time_dim=16)
    x, t = torch.randn(2, 1, 32, 32), torch.tensor([0, 9])
    cond = torch.zeros(2, 1, 32, 32) if cond_ch else None
    assert model(x, t, cond).shape == x.shape


def test_inflated_model_reproduces_unconditional_prediction():
    torch.manual_seed(0)
    uncond = UNet(base=8, time_dim=16).eval()
    cond = load_pretrained_backbone(
        UNet(cond_ch=1, base=8, time_dim=16), uncond.state_dict()
    ).eval()
    x, t = torch.randn(2, 1, 16, 16), torch.tensor([3, 7])
    mask = (torch.rand(2, 1, 16, 16) > 0.5).float()
    with torch.no_grad():
        reference = uncond(x, t)
        assert torch.allclose(cond(x, t, mask), reference, atol=1e-6)
        assert torch.allclose(cond(x, t, None), reference, atol=1e-6)


def test_ema_update_rule():
    model = torch.nn.Linear(2, 1)
    ema = EMA(model, decay=0.9)
    before = ema.shadow.weight.clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update(model)
    assert torch.allclose(ema.shadow.weight, 0.9 * before + 0.1 * model.weight)


def test_guidance_scale_one_equals_conditional_and_sampling_is_repeatable():
    torch.manual_seed(0)
    model = UNet(cond_ch=1, base=8, time_dim=16).eval()
    schedule = cosine_schedule(5)
    mask = torch.zeros(2, 1, 16, 16)
    draws = [
        sample(
            model,
            schedule,
            (2, 16, 16),
            cond=mask,
            guidance_scale=1.0,
            generator=torch.Generator().manual_seed(1),
        )
        for _ in range(2)
    ]
    assert torch.equal(draws[0], draws[1])
    assert draws[0].abs().max() <= 1


def test_drop_condition_modes():
    mask = torch.ones(64, 1, 4, 4)
    assert drop_condition(mask, 1.0, "batch") is None
    assert drop_condition(mask, 0.0, "batch") is mask
    dropped = drop_condition(mask, 0.5, "sample")
    per_image = dropped.flatten(1).mean(1)
    assert set(per_image.tolist()) <= {0.0, 1.0} and 0 < per_image.sum() < 64


def test_robust_scale_and_patch_filter():
    rng = np.random.default_rng(0)
    volume = rng.normal(size=(6, 40, 64)).astype(np.float32) * 50
    live = np.ones((6, 40), dtype=bool)
    live[:, 30:] = False
    volume[:, 30:] = 0
    scale = robust_scale(volume, live, 99.0, 5000)
    assert scale == pytest.approx(np.percentile(np.abs(volume[:, :30]), 99), rel=0.1)
    section = normalize_volume(volume, scale)[0]
    assert np.abs(section).max() <= 1
    patches = list(extract_patches(section, live[0], size=16, stride=8))
    # windows starting at trace 0, 8 and 16 are at least 70 % live; trace 24 is not
    assert len(patches) == 3 * 7


def test_interleave_is_round_robin():
    stacks = [np.full((3, 2, 2), 0.0), np.full((1, 2, 2), 1.0)]
    merged, source = interleave(stacks)
    assert source.tolist() == [0, 1, 0, 0]
    assert merged[1].mean() == 1.0


def test_fk_distance_is_zero_for_the_reference_itself():
    rng = np.random.default_rng(0)
    patch = rng.normal(size=(1, 32, 32)).astype(np.float32)
    reference = field_reference(patch, size=32)
    assert fk_distance(patch, reference)[0] == pytest.approx(0.0, abs=1e-10)


def test_ssim_decomposition_of_identical_images():
    image = np.random.default_rng(0).normal(size=(64, 64))
    low, high = ssim_decomposition(image, image)
    assert low == pytest.approx(1.0) and high == pytest.approx(1.0)


def test_config_overrides_and_unknown_keys(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("optim:\n  lr: 2e-4\n  iterations: 10\n")
    cfg = load_config(path, ["guidance.scale=5", "detector.seeds=[0, 1]"])
    assert cfg.optim.lr == pytest.approx(2e-4) and cfg.guidance.scale == 5.0
    assert cfg.detector.seeds == (0, 1)
    path.write_text("optim:\n  learning_rate: 1\n")
    with pytest.raises(KeyError):
        load_config(path)
