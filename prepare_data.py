"""Build the image/observation tensors used for calibration and evaluation.

Follows the paper's data protocol: the 1k-image FFHQ test set used by DPS/DAPS
(FFHQ images 49000-49999), resized and center-cropped to 256x256 and scaled to
[-1, 1]. Images [0, 100) form the inference split and [100, 1000) the
calibration split. Inpainting uses the paper's exact masks from
assets/masks/<dataset>/ (a fresh mask is drawn from the task config if none is
shipped), shared by both splits. The observation is y = A(x) + noise, with the
operator and noise taken from the task config.

Output layout (read by data/dataloader.py, sample_condition.py,
calibration.py and demo.py):

    <out_dir>/inference/label/x.pth             [100, 3, 256, 256]
    <out_dir>/inference/obs/<task>/yn.pth
    <out_dir>/inference/obs/<task>/mask.pth     [1, 1, 256, 256] (inpainting)
    <out_dir>/calibration/...                    same, with 900 images

Usage:
    python prepare_data.py --images /path/to/ffhq-test --out_dir datasets/ffhq \
        --task_config configs_ffhq/task_configs/box_inpainting/inpainting_config_bdps_clean.yaml \
                      configs_ffhq/task_configs/random_inpainting/inpainting_config_bdps_clean.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
import yaml
from PIL import Image

from guided_diffusion.measurements import get_noise, get_operator
from util.img_utils import mask_generator

SPLITS = {"inference": (0, 100), "calibration": (100, 1000)}
INPAINTING = ("box_inpainting", "random_inpainting")


def load_images(paths, resolution):
    transform = T.Compose([T.ToTensor(), T.Resize(resolution, antialias=True), T.CenterCrop(resolution)])
    images = torch.empty(len(paths), 3, resolution, resolution)
    for i, p in enumerate(paths):
        images[i] = transform(Image.open(p).convert("RGB")) * 2 - 1
    return images


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--images", required=True, help="Folder with the 1k FFHQ test images.")
    parser.add_argument("--out_dir", default="datasets/ffhq")
    parser.add_argument("--mask_dir", default="assets/masks/ffhq", help="Paper masks, <task>.pth.")
    parser.add_argument("--task_config", nargs="+", required=True)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)

    paths = sorted(
        p for p in Path(args.images).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    n_needed = max(end for _, end in SPLITS.values())
    if len(paths) < n_needed:
        raise ValueError(f"Found {len(paths)} images in {args.images}, need {n_needed}.")

    # One operator (and hence one mask) per task, shared by both splits.
    tasks = []
    for config_path in args.task_config:
        with open(config_path) as f:
            measure_config = yaml.load(f, Loader=yaml.FullLoader)["measurement"]
        operator = get_operator(device=device, **measure_config["operator"])
        noiser = get_noise(**measure_config["noise"])
        kwargs = {}
        mask_path = Path(args.mask_dir) / f"{measure_config['operator']['name']}.pth"
        if measure_config["operator"]["name"] in INPAINTING and mask_path.exists():
            kwargs["mask"] = torch.load(mask_path).float().to(device)
        elif measure_config["operator"]["name"] in INPAINTING:
            dummy = torch.zeros(1, 3, args.resolution, args.resolution, device=device)
            kwargs["mask"] = mask_generator(**measure_config["mask_opt"])(dummy)[:, :1]
        tasks.append((measure_config["operator"]["name"], operator, noiser, kwargs))

    for split, (start, end) in SPLITS.items():
        images = load_images(paths[start:end], args.resolution)
        (out_dir / split / "label").mkdir(parents=True, exist_ok=True)
        torch.save(images, out_dir / split / "label" / "x.pth")
        print(f"[{split}] saved {len(images)} images ({paths[start].name} to {paths[end - 1].name})", flush=True)  # fmt: skip

        for task, operator, noiser, kwargs in tasks:
            task_dir = out_dir / split / "obs" / task
            task_dir.mkdir(parents=True, exist_ok=True)
            yn = torch.cat(
                [
                    noiser(operator.forward(x.to(device), **kwargs)).cpu()
                    for x in images.split(args.batch_size)
                ]
            )
            torch.save(yn, task_dir / "yn.pth")
            del yn
            if "mask" in kwargs:
                torch.save(kwargs["mask"].cpu(), task_dir / "mask.pth")
            print(f"[{split}] saved {task} observations to {task_dir}", flush=True)
        del images


if __name__ == "__main__":
    main()
