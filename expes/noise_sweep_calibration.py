"""SIMCA weights calibrated at different noise levels sigma_y (FFHQ, 50 steps).

The likelihood term uses the same sigma_y as the observations, which share one noise
realisation across noise levels.

python expes/noise_sweep_calibration.py
"""

import argparse
import csv
import os
import sys
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, ".")  # run from the repository root

from guided_diffusion.condition_methods import get_conditioning_method
from guided_diffusion.gaussian_diffusion import create_sampler
from guided_diffusion.measurements import get_noise, get_operator
from guided_diffusion.unet import create_model

MODEL_CONFIG = "configs_ffhq/model_config.yaml"
DIFFUSION_CONFIG = "configs_ffhq/diffusion_config_50.yaml"
DATA = "datasets/ffhq/calibration"
TASKS = {
    "random_inpainting": "configs_ffhq/task_configs/random_inpainting/inpainting_config_bdps_clean.yaml",
    "box_inpainting": "configs_ffhq/task_configs/box_inpainting/inpainting_config_bdps_clean.yaml",
    "super_resolution": "configs_ffhq/task_configs/super_resolution/super_resolution_config_bdps_clean.yaml",
}
COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]


def load_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def calibrate(model, sampler, cond_fn, x0, y, batch_size):
    """Backward calibration (see calibration.py). Returns ap, al indexed by timestep."""
    T = sampler.num_timesteps
    ap, al = np.zeros(T), np.zeros(T)
    xt = torch.randn_like(x0)
    for j in range(T - 1, -1, -1):
        gt2 = sampler._score_coeff(j)
        sums, steps = 0, []
        for b in range(0, len(x0), batch_size):
            x = xt[b : b + batch_size].detach().requires_grad_()
            target = -(
                (x.detach() - sampler.sqrt_alphas_cumprod[j] * x0[b : b + batch_size])
                / sampler.sqrt_one_minus_alphas_cumprod[j] ** 2
            )
            out = sampler.p_sample(x=x, t=torch.tensor([j] * len(x), device=x.device), model=model)
            grad = cond_fn(x_prev=x, x_0_hat=out["pred_xstart"], measurement=y[b : b + batch_size])
            score, sample = out["score"].detach(), out["sample"].detach()

            s, f, g = (v.double().flatten() for v in (score, grad, target))
            sums = sums + torch.stack([s @ s, f @ f, s @ f, s @ g, f @ g])
            steps.append((sample, score, grad))

        ss, ff, sf, sg, fg = sums.tolist()
        det = ss * ff - sf**2
        ap[j] = (ff * sg - sf * fg) / det
        al[j] = (ss * fg - sf * sg) / det
        xt = torch.cat(
            [smp + gt2 * (ap[j] - 1.0) * sc + gt2 * al[j] * gr for smp, sc, gr in steps]
        )
    return ap, al


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--n_images", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_dir", default="results/expes/noise_sweep_calibration")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    model = create_model(**load_yaml(MODEL_CONFIG)).to(device).eval()
    sampler = create_sampler(**load_yaml(DIFFUSION_CONFIG))
    T = sampler.num_timesteps
    x0 = torch.load(f"{DATA}/label/x.pth", map_location="cpu")[: args.n_images].to(device)

    fig, axs = plt.subplots(2, len(args.tasks), figsize=(4.2 * len(args.tasks) + 1, 7.5), sharex=True, squeeze=False)
    rows = []
    for c, task in enumerate(args.tasks):
        config = load_yaml(TASKS[task])
        operator = get_operator(device=device, **config["measurement"]["operator"])
        y = torch.load(f"{DATA}/obs/{task}/yn.pth", map_location="cpu")[: args.n_images].to(device)
        mask = None
        if "inpainting" in task:
            mask = torch.load(f"{DATA}/obs/{task}/mask.pth", map_location=device)
        with torch.no_grad():
            Ax0 = operator.forward(x0, mask=mask)

        for sigma, color in zip(args.sigmas, COLORS):
            y_sigma = Ax0 + sigma / config["measurement"]["noise"]["sigma"] * (y - Ax0)
            cond = get_conditioning_method("bdps_clean", operator, get_noise("gaussian", sigma=sigma))
            cond_fn = partial(cond.conditioning, mask=mask)
            torch.manual_seed(args.seed)  # same sampling noise for every sigma
            ap, al = calibrate(model, sampler, cond_fn, x0, y_sigma, args.batch_size)
            print(f"{task}, sigma_y = {sigma:g}: done", flush=True)

            rows += [[task, sigma, t, ap[t], al[t]] for t in range(T)]
            axs[0, c].plot(ap, color=color, label=f"$\\sigma_y$ = {sigma:g}")
            axs[1, c].plot(al, color=color)

        axs[0, c].set_title(task)
        axs[1, c].set_yscale("log")
        axs[1, c].set_xlabel("timestep t")

    with open(f"{args.save_dir}/weights.csv", "w", newline="") as f:
        csv.writer(f).writerows([["task", "sigma", "t", "ap", "al"]] + rows)

    for ax in axs.flat:
        ax.grid(alpha=0.3)
    axs[0, 0].invert_xaxis()  # sampling goes from left to right
    axs[0, 0].set_ylabel("prior weight $w_{u,t}$")
    axs[1, 0].set_ylabel("likelihood weight $w_{f,t}$")
    axs[0, 0].legend()
    fig.tight_layout()
    fig.savefig(f"{args.save_dir}/weights.png", dpi=150)


if __name__ == "__main__":
    main()
