# Getting Your Guidance Weights Right in Diffusion and Flow-Matching Posterior Sampling

**Liam Moroy, Jean-François Giovannelli, Yoann Altmann, Steve McLaughlin, Frédéric Champagnat, Guillaume Bourmaud**

[![arXiv](https://img.shields.io/badge/arXiv-2610.03503-b31b1b.svg)](https://arxiv.org/abs/2610.03503)
[![Project page](https://img.shields.io/badge/Project-page-2370cd.svg)](https://liammry.github.io/simca/)

Official code for the diffusion experiments of the paper (Accepted at ICLR 2027).

Training-free posterior samplers such as DPS add a measurement-guidance term
to a pretrained unconditional model, weighted by hand-tuned guidance weights.
We show that choosing those weights is a **two-dimensional linear
least-squares problem** at each timestep. It can be solved offline in closed
form from a single minibatch of sampling trajectories, without retraining the
model. The calibrated weights give state-of-the-art reconstructions and let
diffusion samplers go from 1000 to 50 steps with no significant loss in
quality.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/visuals/teaser_dark.webp">
  <img src="assets/visuals/teaser_light.webp" width="100%" alt="Five inverse problems solved in 50 steps with SIMCA, with the fitted guidance weight at each step">
</picture>

*Five inverse problems on FFHQ, each solved in 50 steps with the DPS measurement
term and the weights fitted by SIMCA. Top: measurements. Middle: estimate of the
clean image at each step. Bottom: the fitted measurement-guidance weight
w<sub>f,t</sub>, which grows by six to eight orders of magnitude during sampling.*

## Method

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/visuals/method_dark.png">
  <img src="assets/visuals/method_light.png" width="100%" alt="Method: take N calibration pairs, fit two weights per timestep by least squares, then sample new measurements with these weights">
</picture>

At each timestep *t*, the conditional prediction is approximated by a
weighted sum of the unconditional network output **u**<sub>θ</sub> and a
measurement-guidance term **f** (here the Tweedie-based DPS term):

$$
\mathbf{c}_\theta(\mathbf{x}_t, \mathbf{y}, t) \approx w_{u,t}\,\mathbf{u}_\theta(\mathbf{x}_t, t) + w_{f,t}\,\mathbf{f}(\mathbf{x}_t, \mathbf{y}, t),
\qquad
\mathbf{f}(\mathbf{x}_t, \mathbf{y}, t) \propto \nabla_{\mathbf{x}_t} \lVert \mathbf{y} - \mathcal{A}\hat{\mathbf{x}}_0(\mathbf{x}_t) \rVert^2 .
$$

Regressing onto the score-matching target **ψ**<sub>t</sub> over a minibatch of
*N* calibration pairs gives the weights in closed form:

$$
\mathbf{w}_t^\star = \mathtt{H}^{-1}\mathbf{b},
\qquad
\mathtt{H} = \sum_{i=1}^{N} \begin{bmatrix} \mathbf{u}_i^\top \mathbf{u}_i & \mathbf{u}_i^\top \mathbf{f}_i \\ \mathbf{f}_i^\top \mathbf{u}_i & \mathbf{f}_i^\top \mathbf{f}_i \end{bmatrix},
\qquad
\mathbf{b} = \sum_{i=1}^{N} \begin{bmatrix} \mathbf{u}_i^\top \boldsymbol{\psi}_i \\ \mathbf{f}_i^\top \boldsymbol{\psi}_i \end{bmatrix}.
$$

**SIMCA** (simulation-based calibration) solves this greedily from *t*<sub>K</sub>
down to *t*<sub>1</sub>. It evaluates each step on the calibration trajectories
already guided by the weights fitted so far. The **simulation-free** variant
instead draws **x**<sub>t</sub> directly from the forward process.

### Paper ↔ code

| Paper | Code |
|---|---|
| SIMCA | `calibration.py --calibration backward` |
| Simulation-free calibration | `calibration.py --calibration forward` |
| *w*<sub>u,t</sub> (prior weight), *w*<sub>f,t</sub> (likelihood weight) | `a_star_p`, `a_star_l` (dicts keyed by timestep) |
| DPS measurement term, uncalibrated (*w*<sub>u</sub> = *w*<sub>f</sub> = 1) / calibrated | `bdps_clean` / `bdcdps_clean` |
| ΠGDM measurement term, uncalibrated / calibrated | `pgdm` / `dcpgdm` |
| TMPD measurement term, uncalibrated / calibrated | `tmpd` / `dctmpd` |
| Number of calibration images *N* | `--N_sample` |
| Number of steps *K*, sampler | `timestep_respacing`, `sampler` in `configs_*/diffusion_config.yaml`; ready-made DDPM variants for *K* = 50, 500 and 1000 in `configs_ffhq/diffusion_config_<K>.yaml` |

`bdps_clean` is the DPS term with the exact Gaussian likelihood weight, not
the DPS baseline of Tables 1 and 4: that row is the published result of the
original, residual-normalized and hand-tuned DPS. Used without calibration,
`bdps_clean` diverges.

The guidance methods are in
[`guided_diffusion/condition_methods.py`](guided_diffusion/condition_methods.py).
The samplers (DDPM, DDIM, Euler–Maruyama, Euler ODE) are in
[`guided_diffusion/gaussian_diffusion.py`](guided_diffusion/gaussian_diffusion.py).

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/visuals/results_dark.jpg">
  <img src="assets/visuals/results_light.jpg" width="100%" alt="Measurement, SIMCA reconstruction and ground truth for five tasks on FFHQ">
</picture>

*Selected FFHQ test images, reconstructed by SIMCA with the DPS term in 50 steps
(weights fitted on N = 100 calibration images).*

## Quick demo

After [Setup](#setup), [`demo.py`](demo.py) runs SIMCA calibration and then
sampling, for random or box inpainting on FFHQ:

1. It fits the weights on the first `--n_calib` calibration pairs (default 30).
2. It reconstructs the next `--n_sample` held-out pairs (default 5), once with
   uncalibrated DPS guidance (`bdps_clean`) and once with SIMCA weights
   (`bdcdps_clean`).

```bash
python demo.py --operator box_inpainting      # or random_inpainting
```

Outputs go to `results/demo/` (or `--out_dir`): for each sample,
`NN_{label,measurement,baseline,calibrated}.png`, plus the fitted weights
`a_star_p.pth` and `a_star_l.pth`. With random inpainting and `--n_calib 10`
(50 steps), the uncalibrated term diverges (about 7 dB PSNR) while SIMCA reaches
30–37 dB.

## Reproducing the paper

Every experiment has two stages: fit the weights on the calibration split,
then sample the 100 test images. For example, here is SIMCA-50 with the DPS
term on FFHQ box inpainting (Table 1):

```bash
# 1. Calibrate -> calibration_weights/ffhq_daps/calibration_backward/box_inpainting/bdps_clean/a_star_{p,l}_50_100_ddpm.pth
python calibration.py \
    --model_config configs_ffhq/model_config.yaml \
    --diffusion_config configs_ffhq/diffusion_config.yaml \
    --task_config configs_ffhq/task_configs/box_inpainting/inpainting_config_bdps_clean.yaml \
    --calibration backward \
    --calibration_data datasets/ffhq/calibration \
    --N_sample 100 --batch_size 10

# 2. Sample: uncalibrated DPS term, then SIMCA (this config points at the weights from step 1)
for cfg in inpainting_config_bdps_clean.yaml backward/inpainting_config_bcdps_clean_ddpm_50.yaml; do
    python sample_condition.py \
        --model_config configs_ffhq/model_config.yaml \
        --diffusion_config configs_ffhq/diffusion_config.yaml \
        --task_config configs_ffhq/task_configs/box_inpainting/$cfg \
        --save_dir results --n_sample 100 --batch_size 10
done
```

`sample_condition.py` writes reconstructions to
`results/<task>/<method>_<seed>/recon/`. It also writes per-image PSNR, SSIM
and measurement residual to `metrics.csv` in the same folder. Calibration
writes the weights, plus a plot of *w*<sub>u,t</sub> and *w*<sub>f,t</sub>
against *t* (as in Figure 1), to `calibration_weights/`.

To reproduce the other diffusion experiments, change these settings:

| Experiment | What to change |
|---|---|
| Table 1: five tasks, FFHQ and ImageNet, *K* ∈ {1000, 500, 50} | Task config (`configs_ffhq/` or `configs_imagenet/`); diffusion config: `configs_ffhq/diffusion_config_<K>.yaml` for FFHQ, `timestep_respacing` in `configs_imagenet/diffusion_config.yaml` for ImageNet |
| Table 4: simulation-free vs SIMCA, DPS/ΠGDM/TMPD, FFHQ random inpainting, *K* = 1000 | `configs_ffhq/diffusion_config_1000.yaml`; `--calibration forward` or `backward`; task configs `inpainting_config_{bdps_clean,pgdm,tmpd}.yaml` to calibrate, `backward/` (SIMCA) and `forward/` (simulation-free) to sample |
| Table 5: number of calibration images, *K* = 1000 | `configs_ffhq/diffusion_config_1000.yaml`; `--N_sample` ∈ {1, 2, 5, 10, 20, 50, 100} |
| Table 6: sampler and number of steps | `sampler` ∈ {`ddpm`, `ddim`, `euler_maruyama`, `euler_ode`} and `timestep_respacing` in the diffusion config |

Each sampler and step count needs its own calibration, and the calibrated task
config must point at the matching weights. `calibration.py` names them
`a_star_{p,l}_<K>_<N>_<sampler>.pth` (SIMCA) or `a_star_{p,l}_<K>_<N>.pth`
(simulation-free). For a combination without a ready-made config, copy one from
`backward/` and edit `a_star_p` and `a_star_l`. **Never sample with
weights fitted for a larger *K***: they load without an error but belong to
other timesteps.

The ImageNet weights are fitted with *N* = 50. Pass
`--calibration_data datasets/imagenet/calibration --N_sample 50` to
`calibration.py`; the `*_clean_50_ddpm_<K>.yaml` configs expect these
weights. `configs_imagenet/diffusion_config.yaml` is set to *K* = 1000.

[`cmd/`](cmd) has our Slurm scripts for FFHQ, with one block per run. Comment
out the runs you don't want and submit from the repository root. Run a
calibration before the sampling that uses its weights.

Calibration takes about 7 s per timestep with *N* = 100 on one A40, so about
6 minutes for 50 steps and 2 hours for 1000.

The flow-matching experiments (Tables 2–3: CelebA and AFHQ-Cat, built on
Flower) are not part of this repository.

### Additional experiments

Each script in [`expes/`](expes) is one standalone experiment. Run it from the
repository root; it writes to `results/expes/<script name>/`. The SIMCA weights
in the last column must be calibrated first with `calibration.py --calibration backward`
(*N* = 100 for FFHQ, 50 for ImageNet).

| Script | Question | Weights needed |
|---|---|---|
| `noise_misspecification.py --task <task>` | What if the observations are noisier or cleaner than assumed? | FFHQ, *K* = 1000 |
| `kernel_misspecification.py` | What if the blur kernel is not the assumed one? | FFHQ Gaussian deblurring, *K* = 1000 |
| `noise_sweep_calibration.py` | How do the weights change with the noise level? | – |
| `single_image_calibration.py --dataset <dataset>` | How much do the weights depend on the calibration images? | – |
| `single_image_metrics.py` | What is the reconstruction quality with a single calibration image? | FFHQ, *K* = 50, and the output of `single_image_calibration.py` |
| `schedule_transfer.py --target <dataset> --source <dataset>` | Do the weights transfer between FFHQ and ImageNet? | Both datasets, *K* = 50 |
| `baseline_schedules.py` | How do the guidance weights of DPS compare with SIMCA's? | FFHQ, *K* = 1000 |

The two misspecification scripts and `schedule_transfer.py` save the
reconstructions without computing metrics. `single_image_metrics.py` also needs
`pip install lpips`, and [cmmd-pytorch](https://github.com/sayakpaul/cmmd-pytorch)
for its `--cmmd` option.

## Setup

1. **Python environment**

   ```bash
   conda create -n simca python=3.8
   conda activate simca
   pip install -r requirements.txt
   pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 \
       --extra-index-url https://download.pytorch.org/whl/cu113
   ```

   This is the environment the paper's experiments ran in. Any torch/CUDA
   build that can load the checkpoints below should work.

2. **External operator code.** `guided_diffusion/measurements.py` imports
   the `motionblur` package for every task. It also imports `bkse`, but only
   for the nonlinear-blur operator:

   ```bash
   git clone https://github.com/LeviBorodenko/motionblur motionblur
   git clone https://github.com/VinAIResearch/blur-kernel-space-exploring bkse
   ```

3. **Pretrained diffusion checkpoints** (not included in this repo). These
   are the public FFHQ and ImageNet pixel-space checkpoints (`ffhq_10m.pt`,
   `imagenet256.pt`) used by [DPS](https://github.com/DPS2022/diffusion-posterior-sampling)
   and [DAPS](https://github.com/zhangbingliang2019/DAPS). Download them
   [from this Google Drive folder](https://drive.google.com/drive/folders/1jElnRoFv7b31fG0v6pTSQkelbSX3xGZh),
   or with [`gdown`](https://github.com/wkentaro/gdown):

   ```bash
   mkdir -p models
   gdown https://drive.google.com/uc?id=1BGwhRWUoguF-D8wlZ65tf227gp3cDUDh -O models/ffhq_10m.pt      # for configs_ffhq/*
   gdown https://drive.google.com/uc?id=1HAy7P19PckQLczVNXmVF-e_CRxq098uW -O models/imagenet256.pt  # for configs_imagenet/*
   ```

   Every script stops with an error if the checkpoint is missing.

4. **Data.** Following the DAPS protocol, the experiments use FFHQ images
   49000–49999 at 512×512. Images 49000–49099 are the 100 test images, and
   49100–49999 are the calibration split.
   [`prepare_data.py`](prepare_data.py) resizes them to 256×256 and simulates
   the observations, **y** = 𝒜(**x**) + 0.05·**ε**. It uses the paper's exact
   inpainting masks ([`assets/masks/`](assets/masks)) and blur kernels
   ([`assets/operators/`](assets/operators)):

   ```bash
   python prepare_data.py --images /path/to/ffhq-test --out_dir datasets/ffhq \
       --task_config configs_ffhq/task_configs/box_inpainting/inpainting_config_bdps_clean.yaml \
                     configs_ffhq/task_configs/random_inpainting/inpainting_config_bdps_clean.yaml
   ```

   This takes about 30 s on a CPU and writes about 2.2 GB to `datasets/ffhq/`
   (git-ignored). For the other tasks, add their `*_bdps_clean.yaml` to
   `--task_config`.

   ```
   datasets/ffhq/{inference,calibration}/label/x.pth
   datasets/ffhq/{inference,calibration}/obs/<task>/{yn.pth,mask.pth}
   ```

   For ImageNet, use validation images `ILSVRC2012_val_00049000` to
   `ILSVRC2012_val_00049999`, split the same way (the first 100 are the test
   images):

   ```bash
   python prepare_data.py --images /path/to/imagenet-test --out_dir datasets/imagenet \
       --mask_dir assets/masks/imagenet \
       --task_config configs_imagenet/task_configs/*/*_bdps_clean.yaml
   ```

   The images, masks and kernels are identical to the paper's. Only the
   noise draws differ.

## Repository layout

```
calibration.py             Weight calibration: SIMCA and simulation-free
sample_condition.py        Posterior sampling + per-image metrics on the test images
demo.py                    Calibrate + sample on a few FFHQ images
prepare_data.py            Builds the image/observation tensors (Setup step 4)
run_demo.sh, cmd/          Slurm scripts for the demo and the FFHQ experiments
expes/                     Additional experiments, one standalone script each
guided_diffusion/
  condition_methods.py       Measurement terms (DPS, ΠGDM, TMPD), uncalibrated and calibrated
  gaussian_diffusion.py      Samplers (DDPM, DDIM, Euler–Maruyama, Euler ODE)
  measurements.py            Forward operators (inpainting, blur, super-resolution, ...)
  unet.py, nn.py, ...        Upstream DPS code
configs_ffhq/, configs_imagenet/   Model, diffusion and task configs
assets/masks/              The paper's exact inpainting masks
assets/operators/          The paper's fixed blur kernels
assets/visuals/            Figures of this README and the project page
data/, util/               Dataset loader and helpers (from upstream DPS)
```

## Citation

```bibtex
@inproceedings{moroy2027guidance,
  title     = {Getting Your Guidance Weights Right in Diffusion and Flow-Matching Posterior Sampling},
  author    = {Moroy, Liam and Giovannelli, Jean-Fran{\c{c}}ois and Altmann, Yoann and McLaughlin, Steve and Champagnat, Fr{\'e}d{\'e}ric and Bourmaud, Guillaume},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements

This code builds on [DPS](https://github.com/DPS2022/diffusion-posterior-sampling)
(Chung et al., ICLR 2023), whose code builds on OpenAI's
[guided-diffusion](https://github.com/openai/guided-diffusion). The data
protocol follows [DAPS](https://github.com/zhangbingliang2019/DAPS). The
operators use [motionblur](https://github.com/LeviBorodenko/motionblur) and
[bkse](https://github.com/VinAIResearch/blur-kernel-space-exploring).
