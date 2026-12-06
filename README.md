# flowt v12: single-look SAR despeckler for very-high-resolution X-band

flowt v12 is a flow-matching despeckler. It takes one single-look SAR intensity image and returns a despeckled
intensity image of the same size, in the same units.
- It was trained in September 2026 on repeat-pass temporal references (multi-date means) of Capella and Umbra
  spotlight stacks.
- This repository holds the model only: a standalone loader with the inference chain, the network definition, and
  the normalisation constants.
- The weights are attached to the `v12` release.
- No training code, training data or results are included.

## Files

| File | Contents |
|---|---|
| `flowt_v12.py` | A standalone loader plus the inference chain. It needs only `torch` and `numpy`. |
| `normalization.json` | The model-frame constants (kappa, log-mean, log-std) from the v12 training set. |
| `code/slc_pipeline/models_slc.py`, `code/utils/unet.py`, `code/utils/bucket_schedule.py` | The network definition, unchanged from the training code. `unet.py` is adapted from [bot66/MNISTDiffusion](https://github.com/bot66/MNISTDiffusion) (MIT; see `THIRD_PARTY_NOTICES.md`). |
| `SHA256SUMS` | A checksum for every file, including the weights. |
| `best.pt` (release asset) | The checkpoint, 180,746,942 bytes. It holds the EMA weights, which the loader uses, plus the raw weights, the optimiser and scheduler state, and the training arguments. It loads with `torch.load(..., weights_only=True)`. |

## Getting the weights

`best.pt` is attached to the [v12 release](https://github.com/W-H-Mitchell/flowt-despeckler/releases/tag/v12). Put
it next to `flowt_v12.py` and check it:

```bash
git clone https://github.com/W-H-Mitchell/flowt-despeckler.git
cd flowt-despeckler
curl -LO https://github.com/W-H-Mitchell/flowt-despeckler/releases/download/v12/best.pt
shasum -a 256 -c SHA256SUMS      # on Linux: sha256sum -c SHA256SUMS
```

## Loading and running

It needs Python 3.9 or later, with `torch` and `numpy`. A GPU is optional. The check below ran with Python 3.11.3,
torch 2.5.1 and numpy 1.24.3 on Linux. It has not been run on macOS.

From the command line (a 2-D float32 `.npy` in, the same shape out):

```bash
python flowt_v12.py --input intensity.npy --output denoised.npy            # cuda if available, else cpu
python flowt_v12.py --input intensity.npy --output denoised.npy --device cpu
```

From Python:

```python
import sys
sys.path.insert(0, "/path/to/flowt-despeckler")
import flowt_v12

model, device = flowt_v12.load_model()           # reads best.pt beside flowt_v12.py
denoised, info = flowt_v12.denoise(intensity, model, device)
```

`denoise` runs the same four steps as the production code:
1. **Mask.** Pixels that are not > 0 (zero, negative or NaN) are no-data, and come out NaN.
2. **Level.**
   - The scene is scaled by one factor `s`, so that the mean of `ln(I·s + kappa)` equals the training input's
     log-mean. That target is `log_mean − 0.5772`, the Euler-gamma offset of single-look speckle.
   - The absolute calibration of the input therefore does not matter, but it must be linear intensity.
   - Blocks of 32 px more than 20 dB below the median block (out-of-swath fill, open water) are left out of this
     level.
   - `info["input_scale_applied"]` is `s`.
3. **Denoise.**
   - The model input is `x = (ln(I·s + kappa) − log_mean) / log_std`.
   - The image is cut into 192 px tiles with a 96 px stride. Each tile integrates the learned flow from the
     single-look entry time t(L = 1) to t = 1, in 8 Euler steps.
   - The tiles are blended with a Hann window. Tiles with less than 30% valid pixels are skipped, so those areas
     come out NaN.
4. **Return.** `exp(x·log_std + log_mean) − kappa`, clipped at 0 and divided by `s`, so the output is in the
   input's units.

To call the network directly, pass a model-frame tensor of shape (B, 1, H, W):
`model.denoise(x_norm, L=1.0, steps=8)`. Without the levelling in step 2, its output is wrong.

**Check (2026-12-05).** `flowt_v12.py` was run with only the files in this repository, and compared with the
production chain on the cluster where the model was trained.
- The test input was a 1024 × 1024 single-look crop from the project's despeckling test inputs.
- The two outputs were bit-identical.
- On 16 CPU cores the crop took 83 s, against 78 s for the production code.

**Memory.** Allow about 40 bytes per pixel: a 20,000 × 20,000 scene needs about 16 GB of RAM. Run whole scenes
where you can, because the level in step 2 is set over the whole input.

## What SAR data to use

**Use:** single-look complex (SLC or SICD) products from very-high-resolution X-band sensors.
- **The input is `|SLC|²`.** That is single-look intensity on the product's own slant-plane grid.
  - Do not multilook, resample, geocode or rotate it first.
  - Any linear scale works (sigma0, beta0 or squared digital numbers), because step 2 levels it.
- **Sensors:**
  - Trained on Capella spotlight (Long Beach, Miami, San Jose, Kilauea) and Umbra spotlight (Melbourne).
  - Tested on unseen sites: Capella stripmap (Mexico City) and Umbra spotlight (Panama, Kourou).
  - ICEYE has been run only in evaluation windows (Réunion), with no validated result. ICEYE SLCs store
    amplitude, so square it. A constant calibration factor does not matter, because step 2 levels the scene.
- **The speckle must be uncorrelated between neighbouring pixels.**
  - The flow enters at L = 1, which assumes independent single-look pixels.
  - Native-grid Capella and Umbra SLCs meet this (Umbra lag-1 intensity autocorrelation 0.06).
  - If a product is oversampled, so that neighbouring pixels are correlated, take a strided subsample
    (`I[d//2::d, d//2::d]`). Never interpolate.
- **Out-of-swath areas** should be 0 or NaN. Capella and Umbra zero-fill them, and step 1 handles that.

**Do not use:**
- **Detected, ground-range or geocoded products** (Capella GEO/GEC, Umbra GEC, any GRD). They are resampled and
  often multilooked, so the speckle is correlated and no longer single-look.
- **Multilooked or already-filtered images.** The chain treats every input as one look, so a multilooked input is
  over-smoothed. With a sister model of the same design, 2-, 3- and 5-look means came out at a flat-land ENL of
  183-330, against 19 from one look, and real texture was erased.
- **Amplitude or dB.** Convert them to linear intensity first.
- **Other bands and coarser sensors.** Sentinel-1 (C-band IW, about 2.3 m slant range × 14 m azimuth, with
  correlated speckle) and NISAR (L-band) were never trained on or tested.

## What to expect

The project's aim is to make features and targets easier to identify, not to give an exact dB. The figures below
are measured.
- **Structure.** Edges and buildings come out much cleaner. On Mexico City, the high-pass correlation with a
  leave-one-out multi-date reference is 0.848, against 0.598 for the single look.
- **Point targets lose about 3 dB of peak.**
  - A 20 dB target in clutter loses 3.2 dB (Mexico City) and 3.4 dB (Panama).
  - Small targets are harder to detect than in the single look: Pd at Pfa 1e-2 for a 13 dB target is 0.27,
    against 0.36.
  - **Show the output beside the single look, not instead of it,** using the same dB range and nearest-neighbour
    display.
- **Invented features.** None found: no unsupported bright or dark region in 10.3 Mpx per site (Mexico City,
  Panama).
- **Dark floor.** The model works on `ln(I + kappa)`, so anything more than about 27 dB below the input's mean dB
  comes out flat (typically about −40 dB sigma0). Do not read texture, or ENL, on calm water or radar shadow.
- **Level.** The output stays close to the input's mean level.
  - The bias on land is +0.13 dB.
  - On the check crop, the output's linear mean was 1.029 times the input's (+0.12 dB).
  - Its mean dB sat 2.57 dB above the input's. That is expected: the mean dB of single-look intensity is 2.51 dB
    low.
- **Repeatability.** Across registered repeat collects of San Jose, the per-pixel spread of the output is 1.32 dB.

## Provenance

- **Training run.** Trained in September 2026 on the MIT Engaging cluster. `best.pt` is byte-identical to the
  production copy (sha256 in `SHA256SUMS`).
- **Best checkpoint.** Epoch 18 (stored as index 17), chosen on validation PSNR 28.39. PSNR alone is not a sound
  basis for choosing a model; the fidelity figures above come from separate tests.
- **Training data.**
  - 21,659 training and 1,229 validation tiles, from the five training sites.
  - The teachers are multi-date means, and the flow endpoint is 32 looks.
- **Network.** A U-Net (base width 128, channel multipliers 1, 2, 4, 8; 11.2 M parameters) that predicts the flow
  velocity, with 1,000 time bins.
- **Normalisation.** kappa 1e-4, log-mean −2.4809, log-std 0.8760 (natural log of linear intensity).
- **Inference recipe.** 8 Euler steps from L = 1, with 192 px tiles at a 96 px stride.

## Data credit

The training data come from two open SAR archives, both published under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
- the [Capella Space Synthetic Aperture Radar (SAR) Open Dataset](https://registry.opendata.aws/capella_opendata/),
  by Capella Space;
- [Umbra Synthetic Aperture Radar (SAR) Open Data](https://registry.opendata.aws/umbra-open-data/), by Umbra.

## Licence

The code and the model weights are released under the MIT License (`LICENSE`). `code/utils/unet.py` is adapted
from [bot66/MNISTDiffusion](https://github.com/bot66/MNISTDiffusion) (MIT License, Copyright (c) 2022 Guocheng Tan).
Its notice is in `THIRD_PARTY_NOTICES.md`.
