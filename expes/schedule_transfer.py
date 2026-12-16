"""Do the SIMCA weights transfer from one dataset (and its model) to another?

Compares the FFHQ and ImageNet weights of each task. With --target, also reconstructs
the test images of that dataset with the weights calibrated on --source.

python expes/schedule_transfer.py                                   # compare the weights
python expes/schedule_transfer.py --target ffhq --source imagenet   # ... and transfer them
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
from PIL import Image

sys.path.insert(0, ".")  # run from the repository root

from guided_diffusion.condition_methods import get_conditioning_method
from guided_diffusion.gaussian_diffusion import create_sampler
from guided_diffusion.measurements import get_noise, get_operator
from guided_diffusion.unet import create_model

WEIGHTS = {  # {} = task, p or l, number of steps
    "ffhq": "calibration_weights/ffhq_daps/calibration_backward/{}/bdps_clean/a_star_{}_{}_100_ddpm.pth",
    "imagenet": "calibration_weights/imagenet/calibration_backward/{}/bdps_clean/a_star_{}_{}_50_ddpm.pth",
}
TASKS = {  # same operators for both datasets
    "super_resolution": "super_resolution/super_resolution_config_bdps_clean.yaml",
    "box_inpainting": "box_inpainting/inpainting_config_bdps_clean.yaml",
    "random_inpainting": "random_inpainting/inpainting_config_bdps_clean.yaml",
    "gaussian_blur": "gaussian_deblur/gaussian_deblur_config_bdps_clean.yaml",
    "motion_blur": "motion_deblur/motion_deblur_config_bdps_clean.yaml",
}
COLORS = {"ffhq": "#2a78d6", "imagenet": "#eb6834"}


def load_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def save_png(x, path):
    x = (x * 0.5 + 0.5).clip(0, 1).permute(1, 2, 0).cpu().numpy() * 255
    Image.fromarray(x.astype(np.uint8)).save(path)


def compare(tasks, T, save_dir):
    fig, axs = plt.subplots(2, len(tasks), figsize=(4.2 * len(tasks) + 1, 7.5), sharex=True, squeeze=False)
    rows = []
    for c, task in enumerate(tasks):
        curves = {}
        for dataset, path in WEIGHTS.items():
            for r, name in enumerate("pl"):
                w = torch.load(path.format(task, name, T), map_location="cpu")
                curves[dataset, name] = np.array([float(w[str(t)]) for t in range(T)])
                axs[r, c].plot(curves[dataset, name], color=COLORS[dataset], label=dataset)
            rows += [
                [task, dataset, t, curves[dataset, "p"][t], curves[dataset, "l"][t]] for t in range(T)
            ]
        fold = np.exp(np.abs(np.log(curves["imagenet", "l"] / curves["ffhq", "l"])))
        print(f"{task}: likelihood weights differ by a factor {np.median(fold):.3f} (median), {fold.max():.3f} (max)")
        axs[0, c].set_title(task)
        axs[1, c].set_yscale("log")
        axs[1, c].set_xlabel("timestep t")

    with open(f"{save_dir}/weights_{T}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["task", "dataset", "t", "ap", "al"]] + rows)

    for ax in axs.flat:
        ax.grid(alpha=0.3)
    axs[0, 0].invert_xaxis()  # sampling goes from left to right
    axs[0, 0].set_ylabel("prior weight $w_{u,t}$")
    axs[1, 0].set_ylabel("likelihood weight $w_{f,t}$")
    axs[0, 0].legend()
    fig.tight_layout()
    fig.savefig(f"{save_dir}/weights_{T}.png", dpi=150)


def transfer(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    configs, data = f"configs_{args.target}", f"datasets/{args.target}/inference"
    model = create_model(**load_yaml(f"{configs}/model_config.yaml")).to(device).eval()
    sampler = create_sampler(
        **{**load_yaml(f"{configs}/diffusion_config.yaml"), "timestep_respacing": args.steps}
    )

    for task in args.tasks:
        measurement = load_yaml(f"{configs}/task_configs/{TASKS[task]}")["measurement"]
        operator = get_operator(device=device, **measurement["operator"])
        cond = get_conditioning_method(
            "bdcdps_clean", operator, get_noise(**measurement["noise"]),
            a_star_p=WEIGHTS[args.source].format(task, "p", args.steps),
            a_star_l=WEIGHTS[args.source].format(task, "l", args.steps),
        )  # fmt: skip
        y = torch.load(f"{data}/obs/{task}/yn.pth", map_location="cpu")[: args.n_images]
        mask = None
        if "inpainting" in task:
            mask = torch.load(f"{data}/obs/{task}/mask.pth", map_location=device)

        out = f"{args.save_dir}/{args.target}_from_{args.source}_{args.steps}/{task}"
        os.makedirs(f"{out}/input", exist_ok=True)
        os.makedirs(f"{out}/recon", exist_ok=True)
        torch.manual_seed(args.seed)  # same sampling noise for every source
        for b in range(0, len(y), args.batch_size):
            yb = y[b : b + args.batch_size]
            x_start = torch.randn(len(yb), 3, 256, 256, device=device)
            recon = sampler.p_sample_loop(
                model=model, x_start=x_start, measurement=yb.to(device),
                measurement_cond_fn=partial(cond.conditioning, mask=mask), record=False, save_root=out,
            )  # fmt: skip
            for k in range(len(yb)):
                save_png(yb[k], f"{out}/input/{b + k:05d}.png")
                save_png(recon[k], f"{out}/recon/{b + k:05d}.png")
        print(f"{task}: saved in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=list(WEIGHTS), help="Dataset to reconstruct.")
    parser.add_argument("--source", choices=list(WEIGHTS), help="Dataset the weights come from.")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--n_images", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_dir", default="results/expes/schedule_transfer")
    args = parser.parse_args()
    if (args.target is None) != (args.source is None):
        parser.error("--target and --source go together")

    os.makedirs(args.save_dir, exist_ok=True)
    compare(args.tasks, args.steps, args.save_dir)
    if args.target:
        transfer(args)


if __name__ == "__main__":
    main()
