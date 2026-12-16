"""Effective likelihood weight of DPS, compared with the SIMCA weights (FFHQ, 1000 steps).

Both guidance terms are w(t) * g_t, with g_t = -1/(2 sigma_y^2) grad ||y - A x0_hat||^2:
    SIMCA   w = al(t)
    DPS     w = zeta sigma_y^2 / (gt2 ||y - A x0_hat||), measured while running DPS

python expes/baseline_schedules.py
"""

import argparse
import csv
import os
import sys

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
DIFFUSION_CONFIG = "configs_ffhq/diffusion_config_1000.yaml"
DATA = "datasets/ffhq/calibration"
TASKS = {
    "super_resolution": "configs_ffhq/task_configs/super_resolution/backward/super_resolution_config_bcdps_clean_ddpm_1000.yaml",
    "box_inpainting": "configs_ffhq/task_configs/box_inpainting/backward/inpainting_config_bcdps_clean_ddpm_1000.yaml",
    "random_inpainting": "configs_ffhq/task_configs/random_inpainting/backward/inpainting_config_bcdps_clean_ddpm_1000.yaml",
}
ZETA = 1.0  # DPS step size


def load_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def dps_weight(model, sampler, operator, noiser, y, mask, batch_size):
    """Runs DPS on the observations y and returns its effective weight, (T, n_images)."""
    w = np.zeros((sampler.num_timesteps, len(y)))
    g = get_conditioning_method("bdps_clean", operator, noiser)
    for b in range(0, len(y), batch_size):
        yb = y[b : b + batch_size]

        def dps(x_prev, x_0_hat, measurement, gt2, idx, **kwargs):
            residual = (measurement - operator.forward(x_0_hat, mask=mask)).detach()
            w_t = ZETA * noiser.sigma**2 / (gt2 * residual.flatten(1).norm(dim=1))
            w[idx, b : b + len(yb)] = w_t.cpu().numpy()
            grad = g.conditioning(x_prev=x_prev, x_0_hat=x_0_hat, measurement=measurement, mask=mask)
            return w_t[:, None, None, None] * grad

        x_start = torch.randn(len(yb), 3, 256, 256, device=y.device)
        sampler.p_sample_loop(
            model=model, x_start=x_start, measurement=yb, measurement_cond_fn=dps, record=False, save_root=None
        )
    return w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--n_images", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_dir", default="results/expes/baseline_schedules")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    model = create_model(**load_yaml(MODEL_CONFIG)).to(device).eval()
    sampler = create_sampler(**load_yaml(DIFFUSION_CONFIG))
    T = sampler.num_timesteps

    fig, axs = plt.subplots(1, len(args.tasks), figsize=(4.6 * len(args.tasks) + 1, 4.8), squeeze=False)
    rows = []
    for ax, task in zip(axs[0], args.tasks):
        config = load_yaml(TASKS[task])
        operator = get_operator(device=device, **config["measurement"]["operator"])
        noiser = get_noise(**config["measurement"]["noise"])
        y = torch.load(f"{DATA}/obs/{task}/yn.pth", map_location="cpu")[: args.n_images].to(device)
        mask = None
        if "inpainting" in task:
            mask = torch.load(f"{DATA}/obs/{task}/mask.pth", map_location=device)

        al = torch.load(config["conditioning"]["params"]["a_star_l"], map_location="cpu")
        simca = np.array([float(al[str(t)]) for t in range(T)])

        torch.manual_seed(args.seed)
        dps = dps_weight(model, sampler, operator, noiser, y, mask, args.batch_size)

        rows += [[task, t, dps[t].mean(), simca[t]] for t in range(T)]
        low, high = np.percentile(dps, [10, 90], axis=1)
        ax.fill_between(range(T), low, high, color="#2a78d6", alpha=0.2)
        ax.plot(dps.mean(1), color="#2a78d6", label="DPS (mean, 10-90% of images)")
        ax.plot(simca, color="#1a1a19", lw=2, label="calibrated DPS")
        ax.set_title(task)
        ax.set_yscale("log")
        ax.set_xlabel("timestep t")
        ax.invert_xaxis()  # sampling goes from left to right
        ax.grid(alpha=0.3)

    with open(f"{args.save_dir}/weights.csv", "w", newline="") as f:
        csv.writer(f).writerows([["task", "t", "dps", "simca"]] + rows)
    axs[0, 0].set_ylabel("likelihood weight $w_{f,t}$")
    axs[0, 0].legend()
    fig.tight_layout()
    fig.savefig(f"{args.save_dir}/weights.png", dpi=150)


if __name__ == "__main__":
    main()
