# fc-ddpm

Code for *Fault-conditioned seismic image generation using denoising diffusion
probabilistic modeling and neural style transfer* (Agbaje, Pham, Sansal and
Chen, submitted to *Geophysics*).

The package trains two diffusion models for post-stack seismic images:

* **U-DDPM**, an unconditional model pretrained on unlabelled patches from
  three field surveys (F3, Kerry, Teapot Dome);
* **FC-DDPM**, the same network fine-tuned to generate images that honour a
  binary fault mask, using classifier-free guidance.

FC-DDPM is fine-tuned on FaultSeg3D synthetic images whose texture has first
been moved toward field data by neural style transfer. The generated images
come with their fault labels and are used to augment the training set of a
fault detector.

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/Teequazeem/fc-ddpm.git
cd fc-ddpm
pip install -e ".[all]"
```

The core install (`pip install -e .`) covers the diffusion models, sampling
and the spectral metrics. Optional extras add the other stages:

| Extra | Adds | Needed for |
|---|---|---|
| `nst` | torchvision | `stylize`, `sweep-style` |
| `segy` | segyio | `prepare-field` on SEG-Y input |
| `downstream` | Keras 3, scikit-learn | `downstream`, fault-adherence Dice |
| `dev` | pytest, ruff | tests |

Install a PyTorch build that matches your CUDA version first if the default
wheel does not ([pytorch.org](https://pytorch.org/get-started/locally/)).

## Check the installation

```bash
pytest                      # unit tests and a short training run, about 10 s
scripts/smoke_test.sh       # every stage on toy data, about 3 min on a CPU
```

The smoke test writes toy volumes and fault pairs, then runs patch
extraction, both training stages, style transfer, generation, the downstream
comparison, the evaluation tables, both sensitivity sweeps and the figures.
It verifies that the workflow executes; its numbers and images are not
meaningful.

## Data and trained models

The derived datasets and the two checkpoints are archived on Zenodo
(DOI `10.5281/zenodo.24567027`). Unpack the archive into `data/`;
[`data/README.md`](data/README.md) lists every file, its arrays and the axis
conventions.

## Reproducing the paper

```bash
scripts/reproduce.sh              # from the archived checkpoints
TRAIN=1 scripts/reproduce.sh      # retrain both models first
```

The script is a plain sequence of `fcddpm` commands and can be run stage by
stage. Outputs map onto the paper as follows.

| Paper item | Command | Output |
|---|---|---|
| Training patches, eqs. 12-15, Fig. 3 | `fcddpm prepare-field` | `field_patches.npz` |
| Algorithm 3 (U-DDPM training) | `fcddpm train-uddpm` | `runs/uddpm/uddpm.pt` |
| Style transfer, Fig. 4 | `fcddpm stylize` | `stylized_pairs.npz` |
| Algorithm 4 (FC-DDPM training) | `fcddpm train-fcddpm` | `runs/fcddpm/fcddpm.pt` |
| Algorithm 5, Figs. 6-7 | `fcddpm sample` | `results/uddpm_samples.npy` |
| Algorithm 6, Figs. 8 and 10 | `fcddpm generate` | `fc_generated.npz`, `one_to_many.npz` |
| Tables 3 and 4 | `fcddpm evaluate` | `results/tables.json` |
| Fig. 9 | `fcddpm sweep-guidance` | `results/guidance.json` |
| Fig. 12 | `fcddpm sweep-style` | `results/style_weight.json` |
| Table 5, Figs. 14-16 | `fcddpm downstream` | `results/downstream/` |
| All figures except Fig. 2 | `fcddpm figures` | `figures/figNN_*.png` |

Figure 2 shows full sections of the three surveys and needs the original
SEG-Y volumes; it is not regenerated.

Hyperparameters live in `configs/` and correspond to Table 2 of the paper.
Any value can be changed from the command line:

```bash
fcddpm train-fcddpm --config configs/fcddpm.yaml --set optim.iterations=3000 \
    --set guidance.field_weight=0.5 --pairs data/stylized_pairs.npz \
    --field data/field_patches.npy --pretrained data/checkpoints/uddpm.pt --out runs/ablation
```

Approximate cost on one NVIDIA A100 (80 GB): U-DDPM training 2 h, FC-DDPM
fine-tuning 0.4 h, and 2 to 3 s per generated 128 x 128 patch with the full
1,000-step sampler, depending on batch size.

### What to expect when rerunning

Sampling and training are seeded, but results are not bit-identical across
GPU models, library versions or mixed-precision settings. Regenerated images
differ in detail from those printed in the paper, and metrics move in the
second or third significant digit. The detectors of the downstream
experiment are small and their field scores vary between training seeds;
set `detector.seeds` to several values (for example
`--set "detector.seeds=[0, 1, 2]"`) to obtain the mean and spread reported by
`fcddpm downstream`. The paper's detectors were trained with the TensorFlow
backend of Keras; set `KERAS_BACKEND=tensorflow` to do the same, otherwise the
PyTorch backend is used.

## Using the library

```python
import torch
from fcddpm.diffusion import cosine_schedule, sample
from fcddpm.diffusion.checkpoint import load_model

device = "cuda"
model = load_model("data/checkpoints/fcddpm.pt", device=device)   # EMA weights
schedule = cosine_schedule(1000).to(device)

mask = torch.zeros(4, 1, 128, 128, device=device)
mask[:, :, :, 64] = 1.0                                           # one vertical fault
images = sample(model, schedule, (4, 128, 128), cond=mask, guidance_scale=3.0)
```

## Layout

```
configs/                 one YAML file per stage, plus the smoke-test settings
scripts/                 reproduce.sh, smoke_test.sh
src/fcddpm/
    cli.py               command-line entry point
    config.py            typed configuration and overrides
    pipelines.py         file-level stages called by the CLI
    training.py          U-DDPM and FC-DDPM training loops
    generate.py          batch sampling from checkpoints
    data/                volume reading, scaling, patching, datasets, toy inputs
    diffusion/           noise schedule, U-Net, EMA, sampler, checkpoints
    nst/                 VGG-19 style transfer with a spectral consistency term
    evaluation/          F-K distance, SSIM decomposition, amplitude statistics
    downstream/          fault detector and the baseline/augmented comparison
    figures/             figure functions and their assembly
tests/
```

## Implementation notes

* **Noise schedule.** Cosine schedule with T = 1000; betas are clipped to
  [1e-4, 0.02] and the cumulative product is recomputed from the clipped
  values.
* **Network.** Three-level U-Net with 96, 192 and 384 channels, one residual
  block per level and two at the bottleneck, 17.4 M parameters. The fault mask
  enters as a second input channel.
* **Transfer to the conditional model.** All U-DDPM weights are copied; the
  mask slice of the first convolution starts at zero, so fine-tuning begins
  from the unconditional prediction.
* **Classifier-free guidance.** During fine-tuning the mask is replaced by
  zeros with probability 0.2, drawn once per minibatch (`guidance.drop_per`).
  Sampling uses `eps_u + s * (eps_c - eps_u)` with s = 3.
* **Field-texture term.** Each fine-tuning step adds the unconditional loss on
  a batch of field patches, weighted 0.7 against 0.3 for the conditional loss
  (`guidance.field_weight`).
* **EMA.** Decay 0.999, updated every iteration; all sampling uses the EMA
  weights.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT. The field surveys and FaultSeg3D are distributed by their owners under
their own terms.
