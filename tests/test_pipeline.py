"""Short end-to-end run of the two training stages and generation on toy data."""

import numpy as np
import pytest

from fcddpm.cli import main
from fcddpm.data.datasets import load_fault_pairs, load_field_patches
from fcddpm.diffusion.checkpoint import load_model, read_checkpoint

OVERRIDES = [
    "device=cpu",
    "image_size=32",
    "diffusion.timesteps=8",
    "model.base_channels=8",
    "model.time_dim=16",
    "optim.iterations=6",
    "optim.batch_size=4",
    "optim.log_every=3",
    "optim.save_every=3",
    "optim.amp=false",
    "patches.size=32",
    "patches.stride=32",
    "patches.scale_samples=500",
]


def run(*args):
    argv = list(args)
    for item in OVERRIDES:
        argv += ["--set", item]
    assert main(argv) == 0


@pytest.mark.slow
def test_training_and_generation(tmp_path):
    data = tmp_path / "data"
    assert main(["toy-data", "--out", str(data), "--size", "32", "--pairs", "12"]) == 0

    field = data / "field.npz"
    run("prepare-field", "--surveys", str(data / "surveys.yaml"), "--out", str(field))
    patches = load_field_patches(field)
    assert patches.shape[1:] == (32, 32) and np.abs(patches).max() <= 1

    run("train-uddpm", "--field", str(field), "--out", str(tmp_path / "u"))
    payload = read_checkpoint(tmp_path / "u" / "uddpm.pt")
    assert payload["step"] == 6 and payload["cond_ch"] == 0
    assert (tmp_path / "u" / "uddpm_step_000003.pt").exists()

    pairs = data / "synthetic_pairs.npz"
    run(
        "train-fcddpm",
        "--pairs",
        str(pairs),
        "--field",
        str(field),
        "--pretrained",
        str(tmp_path / "u" / "uddpm.pt"),
        "--out",
        str(tmp_path / "c"),
    )
    assert load_model(tmp_path / "c" / "fcddpm.pt").cond_ch == 1

    out = tmp_path / "gen.npz"
    run(
        "generate",
        "--checkpoint",
        str(tmp_path / "c" / "fcddpm.pt"),
        "--masks",
        str(pairs),
        "--n",
        "5",
        "--batch-size",
        "4",
        "--out",
        str(out),
    )
    generated = load_fault_pairs(out)
    assert generated["seismic"].shape == (5, 32, 32)
    assert set(np.unique(generated["fault"])) <= {0.0, 1.0}
