"""Reconstruction when the noise level of the observations is not the assumed one.

The sampler and its SIMCA weights assume sigma_y = 0.05. The noise of the observations
is rescaled to each value of --sigmas.

python expes/noise_misspecification.py --task box_inpainting
"""

import argparse
import os
import sys
from functools import partial

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, ".")  # run from the repository root

from guided_diffusion.condition_methods import get_conditioning_method
from guided_diffusion.gaussian_diffusion import create_sampler
from guided_diffusion.measurements import get_noise, get_operator
from guided_diffusion.unet import create_model

MODEL_CONFIG = "configs_ffhq/model_config.yaml"
DIFFUSION_CONFIG = "configs_ffhq/diffusion_config_1000.yaml"
TASKS = {
    "box_inpainting": "configs_ffhq/task_configs/box_inpainting/backward/inpainting_config_bcdps_clean_ddpm_1000.yaml",
    "random_inpainting": "configs_ffhq/task_configs/random_inpainting/backward/inpainting_config_bcdps_clean_ddpm_1000.yaml",
    "super_resolution": "configs_ffhq/task_configs/super_resolution/backward/super_resolution_config_bcdps_clean_ddpm_1000.yaml",
}


def load_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def save_png(x, path):
    x = (x * 0.5 + 0.5).clip(0, 1).permute(1, 2, 0).cpu().numpy() * 255
    Image.fromarray(x.astype(np.uint8)).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(TASKS))
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0.02, 0.04, 0.06, 0.08, 0.1])
    parser.add_argument("--n_images", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_dir", default="results/expes/noise_misspecification")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True

    config = load_yaml(TASKS[args.task])
    model = create_model(**load_yaml(MODEL_CONFIG)).to(device).eval()
    sampler = create_sampler(**load_yaml(DIFFUSION_CONFIG))
    operator = get_operator(device=device, **config["measurement"]["operator"])
    noiser = get_noise(**config["measurement"]["noise"])
    cond = get_conditioning_method(
        config["conditioning"]["method"], operator, noiser, **config["conditioning"]["params"]
    )

    # Test images, observations y = A x0 + 0.05 * eps
    root = config["data"]["root"]
    x0 = torch.load(f"{root}/label/x.pth", map_location="cpu")[: args.n_images]
    y = torch.load(f"{root}/obs/{args.task}/yn.pth", map_location="cpu")[: args.n_images]
    mask = None
    if "inpainting" in args.task:
        mask = torch.load(f"{root}/obs/{args.task}/mask.pth", map_location=device)
    cond_fn = partial(cond.conditioning, mask=mask)
    with torch.no_grad():
        Ax0 = torch.cat([operator.forward(x.to(device), mask=mask).cpu() for x in x0.split(10)])

    for sigma in args.sigmas:
        y_sigma = Ax0 + sigma / noiser.sigma * (y - Ax0)
        out = f"{args.save_dir}/{args.task}/sigma_{sigma:g}"
        os.makedirs(f"{out}/input", exist_ok=True)
        os.makedirs(f"{out}/recon", exist_ok=True)

        torch.manual_seed(args.seed)  # same sampling noise for every sigma
        for b in range(0, len(y), args.batch_size):
            yb = y_sigma[b : b + args.batch_size]
            x_start = torch.randn(len(yb), 3, 256, 256, device=device)
            recon = sampler.p_sample_loop(
                model=model, x_start=x_start, measurement=yb.to(device),
                measurement_cond_fn=cond_fn, record=False, save_root=out,
            )  # fmt: skip
            for k in range(len(yb)):
                save_png(yb[k], f"{out}/input/{b + k:05d}.png")
                save_png(recon[k], f"{out}/recon/{b + k:05d}.png")
        print(f"sigma = {sigma:g}: saved in {out}", flush=True)


if __name__ == "__main__":
    main()
