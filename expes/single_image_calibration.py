"""How much do the SIMCA weights depend on the calibration images? (50 steps)

Calibrates on --n_sets disjoint sets of N images, for each N in --set_sizes. The sampling
noise is the same for every set, so the spread only comes from the images.

python expes/single_image_calibration.py --dataset ffhq      # or imagenet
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

STEPS = 50
TASKS = {
    "box_inpainting": "box_inpainting/inpainting_config_bdps_clean.yaml",
    "random_inpainting": "random_inpainting/inpainting_config_bdps_clean.yaml",
    "super_resolution": "super_resolution/super_resolution_config_bdps_clean.yaml",
    "gaussian_blur": "gaussian_deblur/gaussian_deblur_config_bdps_clean.yaml",
    "motion_blur": "motion_deblur/motion_deblur_config_bdps_clean.yaml",
}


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


def plot(curves, path):
    """curves: {task: array (n_sets, 2, T)}"""
    fig, axs = plt.subplots(2, len(curves), figsize=(3.8 * len(curves) + 1, 7.5), sharex=True, squeeze=False)
    for c, (task, w) in enumerate(curves.items()):
        mean, std, t = w.mean(0), w.std(0, ddof=1), range(w.shape[2])
        for r in range(2):
            axs[r, c].plot(w[:, r].T, color="#8c8c8c", lw=0.6, alpha=0.45)
            axs[r, c].fill_between(t, mean[r] - std[r], mean[r] + std[r], color="#2a78d6", alpha=0.25)
            axs[r, c].plot(mean[r], color="#2a78d6", lw=2)
            axs[r, c].grid(alpha=0.3)
        axs[0, c].set_title(task)
        axs[1, c].set_yscale("log")
        axs[1, c].set_xlabel("timestep t")
    axs[0, 0].invert_xaxis()  # sampling goes from left to right
    axs[0, 0].set_ylabel("prior weight $w_{u,t}$")
    axs[1, 0].set_ylabel("likelihood weight $w_{f,t}$")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ffhq", choices=["ffhq", "imagenet"])
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--set_sizes", nargs="+", type=int, default=[1, 2, 5, 10])
    parser.add_argument("--n_sets", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_dir", default="results/expes/single_image_calibration")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    configs, data = f"configs_{args.dataset}", f"datasets/{args.dataset}/calibration"
    model = create_model(**load_yaml(f"{configs}/model_config.yaml")).to(device).eval()
    sampler = create_sampler(
        **{**load_yaml(f"{configs}/diffusion_config.yaml"), "timestep_respacing": STEPS}
    )
    n_images = args.n_sets * max(args.set_sizes)
    x0 = torch.load(f"{data}/label/x.pth", map_location="cpu")[:n_images].clone()
    assert len(x0) == n_images

    curves = {N: {} for N in args.set_sizes}
    rows = []
    for task in args.tasks:
        measurement = load_yaml(f"{configs}/task_configs/{TASKS[task]}")["measurement"]
        operator = get_operator(device=device, **measurement["operator"])
        cond = get_conditioning_method("bdps_clean", operator, get_noise(**measurement["noise"]))
        y = torch.load(f"{data}/obs/{task}/yn.pth", map_location="cpu")[:n_images].clone()
        mask = None
        if "inpainting" in task:
            mask = torch.load(f"{data}/obs/{task}/mask.pth", map_location=device)
        cond_fn = partial(cond.conditioning, mask=mask)

        for N in args.set_sizes:
            w = []
            for k in range(args.n_sets):
                idx = slice(k * N, (k + 1) * N)
                torch.manual_seed(args.seed)  # same sampling noise for every set
                w.append(calibrate(model, sampler, cond_fn, x0[idx].to(device), y[idx].to(device), args.batch_size))
            w = np.array(w)  # (n_sets, 2, T)
            curves[N][task] = w
            torch.save(
                {"ap": torch.tensor(w[:, 0]), "al": torch.tensor(w[:, 1])},
                f"{args.save_dir}/{args.dataset}_{task}_N{N}.pth",
            )

            mean, std = w.mean(0), w.std(0, ddof=1)
            rel = np.median(std / np.abs(mean), axis=1)
            print(f"{task}, N = {N}: median std/mean {rel[0]:.2e} (ap), {rel[1]:.2e} (al)", flush=True)
            rows += [[task, N, t, mean[0, t], std[0, t], mean[1, t], std[1, t]] for t in range(STEPS)]

    with open(f"{args.save_dir}/{args.dataset}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["task", "N", "t", "ap_mean", "ap_std", "al_mean", "al_std"]] + rows)
    for N in args.set_sizes:
        plot(curves[N], f"{args.save_dir}/{args.dataset}_N{N}.png")


if __name__ == "__main__":
    main()
