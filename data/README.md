# Data

Nothing in this directory is tracked by git. Download the archive from Zenodo
(DOI: `10.5281/zenodo.24567027`) and unpack it here so that the layout is:

| File | Arrays | Shape | Used by |
|---|---|---|---|
| `field_patches.npy` | patches | (16165, 256, 256) | `train-uddpm`, `train-fcddpm`, `stylize`, `evaluate` |
| `faultseg_slices.npz` | `data`, `labels` | (2000, 128, 128) | `stylize`, `downstream` |
| `stylized_pairs.npz` | `seismic`, `fault`, `original` | (2000, 128, 128) | `train-fcddpm`, `generate`, `evaluate` |
| `fc_generated.npz` | `seismic`, `fault` | (20000, 128, 128) | `downstream`, `evaluate` |
| `f3_eval.npz` | `seismic`, `fault` | (128, 462, 951) | `downstream` |
| `kerry_eval.npz` | `seismic` | (128, 1252, 735) | `downstream` |
| `checkpoints/uddpm.pt` | U-DDPM weights | | `sample`, `train-fcddpm` |
| `checkpoints/fcddpm.pt` | FC-DDPM weights | | `generate`, `sweep-guidance` |

## Conventions

* All seismic arrays are `float32`. Training images are scaled to [-1, 1].
* Fault masks are binary; any value above 0.5 is treated as fault.
* Field patches are cut from volumes stored as (inline, crossline, time), so a
  patch has the trace axis first and the time axis second. Synthetic,
  stylized and generated patches, and the evaluation sections, have the time
  axis first. The models take the arrays as stored; only the plotting code
  needs to know the layout (`fcddpm figures --field-layout`).
* Checkpoints are dictionaries with the keys `step`, `model` (training
  weights), `ema` (averaged weights used for sampling) and `opt`.

## Sources of the raw data

* F3 block, Netherlands offshore: dGB Earth Sciences Open Seismic Repository.
* Kerry 3D, New Zealand, and Teapot Dome 3D, Wyoming: SEG Open Data.
* Synthetic images and fault labels: Wu et al. (2019), FaultSeg3D.

`fcddpm prepare-field` rebuilds the field patches from the SEG-Y volumes; see
`configs/surveys.example.yaml`.
