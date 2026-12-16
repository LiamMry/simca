"""Reconstruction quality when the weights are calibrated on a single image (FFHQ, 50 steps).

Reconstructs the test images with each set of weights of single_image_calibration.py (N = 1),
and with the weights calibrated on 100 images ("full").

python expes/single_image_metrics.py                               # sampling, PSNR, SSIM, LPIPS
python expes/single_image_metrics.py --cmmd /path/to/cmmd-pytorch  # then CMMD of the saved images
"""

import argparse
import csv
import os
import sys
from functools import partial

import numpy as np

sys.path.insert(0, ".")  # run from the repository root

MODEL_CONFIG = "configs_ffhq/model_config.yaml"
DIFFUSION_CONFIG = "configs_ffhq/diffusion_config_50.yaml"
DATA = "datasets/ffhq/inference"
TASKS = {
    "gaussian_blur": "configs_ffhq/task_configs/gaussian_deblur/backward/gaussian_deblur_config_bcdps_clean_ddpm_50.yaml",
    "box_inpainting": "configs_ffhq/task_configs/box_inpainting/backward/inpainting_config_bcdps_clean_ddpm_50.yaml",
    "random_inpainting": "configs_ffhq/task_configs/random_inpainting/backward/inpainting_config_bcdps_clean_ddpm_50.yaml",
}


def report(path, names, rows):
    """rows: [run, metric 1, metric 2, ...], the last one being the "full" run"""
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([["run"] + names] + rows)
    print(path)
    for i, name in enumerate(names, 1):
        single = [r[i] for r in rows[:-1]]
        print(f"  {name}: {np.mean(single):.4f} +- {np.std(single, ddof=1):.4f} (single image), {rows[-1][i]:.4f} (full)", flush=True)


def sample(args):
    import lpips
    import torch
    import yaml
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    from guided_diffusion.condition_methods import get_conditioning_method
    from guided_diffusion.gaussian_diffusion import create_sampler
    from guided_diffusion.measurements import get_noise, get_operator
    from guided_diffusion.unet import create_model

    def load_yaml(path):
        with open(path) as f:
            return yaml.load(f, Loader=yaml.FullLoader)

    def save_png(x, path):
        x = (x * 0.5 + 0.5).clip(0, 1).permute(1, 2, 0).cpu().numpy() * 255
        Image.fromarray(x.astype(np.uint8)).save(path)

    def read_png(path):
        return np.asarray(Image.open(path), dtype=np.float32) / 255

    def to_tensor(img):
        return torch.from_numpy(img).permute(2, 0, 1)[None].to(device) * 2 - 1

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    model = create_model(**load_yaml(MODEL_CONFIG)).to(device).eval()
    sampler = create_sampler(**load_yaml(DIFFUSION_CONFIG))
    lpips_fn = lpips.LPIPS(net="vgg").to(device)
    x0 = torch.load(f"{DATA}/label/x.pth", map_location="cpu")[: args.n_images]

    for task in args.tasks:
        config = load_yaml(TASKS[task])
        operator = get_operator(device=device, **config["measurement"]["operator"])
        noiser = get_noise(**config["measurement"]["noise"])
        cond = get_conditioning_method(
            config["conditioning"]["method"], operator, noiser, **config["conditioning"]["params"]
        )
        y = torch.load(f"{DATA}/obs/{task}/yn.pth", map_location="cpu")[: args.n_images]
        mask = None
        if "inpainting" in task:
            mask = torch.load(f"{DATA}/obs/{task}/mask.pth", map_location=device)

        label = f"{args.save_dir}/{task}/label"
        os.makedirs(label, exist_ok=True)
        for i, x in enumerate(x0):
            save_png(x, f"{label}/{i:05d}.png")

        w = torch.load(f"{args.weights_dir}/ffhq_{task}_N1.pth")
        runs = {
            f"calib_{k:02d}": [{str(t): float(v) for t, v in enumerate(w[c][k])} for c in ("ap", "al")]
            for k in range(len(w["ap"]))
        }
        runs["full"] = [cond.a_star_p, cond.a_star_l]

        rows = []
        for run, weights in runs.items():
            cond.a_star_p, cond.a_star_l = weights
            out = f"{args.save_dir}/{task}/{run}"
            os.makedirs(out, exist_ok=True)
            torch.manual_seed(args.seed)  # same sampling noise for every run
            for b in range(0, len(y), args.batch_size):
                yb = y[b : b + args.batch_size].to(device)
                recon = sampler.p_sample_loop(
                    model=model, x_start=torch.randn(len(yb), 3, 256, 256, device=device), measurement=yb,
                    measurement_cond_fn=partial(cond.conditioning, mask=mask), record=False, save_root=out,
                )  # fmt: skip
                for k in range(len(yb)):
                    save_png(recon[k], f"{out}/{b + k:05d}.png")

            scores = []
            for i in range(len(y)):
                ref, rec = read_png(f"{label}/{i:05d}.png"), read_png(f"{out}/{i:05d}.png")
                with torch.no_grad():
                    lp = lpips_fn(to_tensor(rec), to_tensor(ref)).item()
                psnr = peak_signal_noise_ratio(ref, rec, data_range=1.0)
                ssim = structural_similarity(ref, rec, channel_axis=2, data_range=1.0)
                scores.append((psnr, ssim, lp))
            rows.append([run, *np.mean(scores, axis=0)])
        report(f"{args.save_dir}/{task}.csv", ["psnr", "ssim", "lpips"], rows)


def cmmd(args):
    sys.path.insert(0, args.cmmd)
    import distance
    import embedding
    import io_util

    model = embedding.ClipEmbeddingModel()

    def embed(folder):
        return io_util.compute_embeddings_for_dir(folder, model, 10).astype("float32")

    for task in args.tasks:
        root = f"{args.save_dir}/{task}"
        label = embed(f"{root}/label")
        runs = sorted(d for d in os.listdir(root) if d.startswith("calib_")) + ["full"]
        rows = [[run, float(distance.mmd(label, embed(f"{root}/{run}")))] for run in runs]
        report(f"{args.save_dir}/{task}_cmmd.csv", ["cmmd"], rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--n_images", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weights_dir", default="results/expes/single_image_calibration")
    parser.add_argument("--save_dir", default="results/expes/single_image_metrics")
    parser.add_argument("--cmmd", metavar="PATH", help="cmmd-pytorch folder; only compute the CMMD.")
    args = parser.parse_args()

    if args.cmmd:
        cmmd(args)
    else:
        sample(args)


if __name__ == "__main__":
    main()
