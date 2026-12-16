"""Gaussian deblurring when the blur kernel of the observations is not the assumed one.

The sampler and its SIMCA weights assume a kernel of std 3.0. The observations are
blurred with a kernel of std --kernel_stds, with the same noise.

python expes/kernel_misspecification.py --kernel_stds 3.5
"""

import argparse
import os
import sys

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
TASK_CONFIG = "configs_ffhq/task_configs/gaussian_deblur/backward/gaussian_deblur_config_bcdps_clean_ddpm_1000.yaml"


def load_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def save_png(x, path):
    x = (x * 0.5 + 0.5).clip(0, 1).permute(1, 2, 0).cpu().numpy() * 255
    Image.fromarray(x.astype(np.uint8)).save(path)


@torch.no_grad()
def blur(operator, x0, device):
    return torch.cat([operator.forward(x.to(device)).cpu() for x in x0.split(10)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel_stds", nargs="+", type=float, default=[3.5])
    parser.add_argument("--n_images", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_dir", default="results/expes/kernel_misspecification")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True

    config = load_yaml(TASK_CONFIG)
    op_config = config["measurement"]["operator"]
    model = create_model(**load_yaml(MODEL_CONFIG)).to(device).eval()
    sampler = create_sampler(**load_yaml(DIFFUSION_CONFIG))
    operator = get_operator(device=device, **op_config)
    noiser = get_noise(**config["measurement"]["noise"])
    cond = get_conditioning_method(
        config["conditioning"]["method"], operator, noiser, **config["conditioning"]["params"]
    )

    root = config["data"]["root"]
    x0 = torch.load(f"{root}/label/x.pth", map_location="cpu")[: args.n_images]
    y = torch.load(f"{root}/obs/gaussian_blur/yn.pth", map_location="cpu")[: args.n_images]
    noise = y - blur(operator, x0, device)

    for std in args.kernel_stds:
        true_operator = get_operator(device=device, **{**op_config, "intensity": std})
        y_std = blur(true_operator, x0, device) + noise
        out = f"{args.save_dir}/std_{std:g}"
        os.makedirs(f"{out}/input", exist_ok=True)
        os.makedirs(f"{out}/recon", exist_ok=True)

        torch.manual_seed(args.seed)  # same sampling noise for every kernel
        for b in range(0, len(y), args.batch_size):
            yb = y_std[b : b + args.batch_size]
            x_start = torch.randn(len(yb), 3, 256, 256, device=device)
            recon = sampler.p_sample_loop(
                model=model, x_start=x_start, measurement=yb.to(device),
                measurement_cond_fn=cond.conditioning, record=False, save_root=out,
            )  # fmt: skip
            for k in range(len(yb)):
                save_png(yb[k], f"{out}/input/{b + k:05d}.png")
                save_png(recon[k], f"{out}/recon/{b + k:05d}.png")
        print(f"kernel std = {std:g}: saved in {out}", flush=True)


if __name__ == "__main__":
    main()
