"""Demo of calibrated diffusion posterior sampling, calibrated on the fly.

Fits backward calibration coefficients (see
calibration.py) for either random or box inpainting against a held-out
set of FFHQ image/observation pairs, then reconstructs 5 further held-out
images once with the uncalibrated baseline guidance ("bdps_clean", DPS
-equivalent) and once with the resulting calibrated guidance
("bdcdps_clean").

Requirements before running:
  - FFHQ checkpoint downloaded to models/ffhq_10m.pt (see README.md)
  - `motionblur` cloned next to this file (see README.md) -- it is imported
    by guided_diffusion.measurements even though this demo uses inpainting,
    not motion blur.
  - The calibration split built by prepare_data.py (see README.md):
      <calibration_data>/label/x.pth
      <calibration_data>/obs/<operator>/yn.pth
      <calibration_data>/obs/<operator>/mask.pth

Usage:
    python demo.py --operator box_inpainting --device cuda
"""

from functools import partial
from pathlib import Path
import argparse

import numpy as np
import torch
import yaml
from PIL import Image

from calibration import backward_calibration
from guided_diffusion.measurements import get_noise, get_operator
from guided_diffusion.condition_methods import get_conditioning_method
from guided_diffusion.gaussian_diffusion import create_sampler
from guided_diffusion.unet import create_model

REPO_ROOT = Path(__file__).resolve().parent

MODEL_CONFIG = REPO_ROOT / "configs_ffhq" / "model_config.yaml"
DIFFUSION_CONFIG = REPO_ROOT / "configs_ffhq" / "diffusion_config.yaml"


def load_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def to_pil(x):
    x = (x.detach().cpu() * 0.5 + 0.5).clamp(0, 1)  # [-1, 1] -> [0, 1]
    x = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(x)


def psnr(a, b):
    mse = torch.mean((a - b) ** 2).item()
    return (
        float("inf") if mse == 0 else 10 * np.log10(4.0 / mse)
    )  # tensors live in [-1, 1]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--operator", choices=["random_inpainting", "box_inpainting"], default="random_inpainting"
    )
    parser.add_argument(
        "--calibration_data",
        default=str(REPO_ROOT / "datasets" / "ffhq" / "calibration"),
        help="Calibration split from prepare_data.py: label/x.pth and obs/<operator>/{yn,mask}.pth.",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--n_calib", type=int, default=30,
        help="Number of held-out image/observation pairs used to fit the calibration coefficients.",
    )
    parser.add_argument(
        "--n_sample", type=int, default=5, help="Number of images to reconstruct."
    )
    parser.add_argument("--calib_batch_size", type=int, default=10)
    parser.add_argument("--out_dir", default=str(REPO_ROOT / "results" / "demo"))
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.calibration_data)
    label_path = data_dir / "label" / "x.pth"
    obs_dir = data_dir / "obs"
    obs_path = obs_dir / args.operator / "yn.pth"
    mask_path = obs_dir / args.operator / "mask.pth"

    # The calibration coefficients are fit on the first --n_calib pairs; the
    # next --n_sample pairs are held out for reconstruction below.
    n_needed = args.n_calib + args.n_sample
    all_labels = torch.load(label_path, map_location="cpu")
    all_obs = torch.load(obs_path, map_location="cpu")
    if n_needed > all_labels.shape[0]:
        raise ValueError(
            f"Need {n_needed} image/observation pairs but only {all_labels.shape[0]} "
            f"are available in {label_path}; lower --n_calib/--n_sample."
        )
    test_labels = all_labels[args.n_calib : n_needed].to(device)
    test_obs = all_obs[args.n_calib : n_needed].to(device)
    mask = torch.load(mask_path, map_location=device)

    task_config_path = (
        REPO_ROOT
        / "configs_ffhq"
        / "task_configs"
        / args.operator
        / "inpainting_config_bdps_clean.yaml"
    )
    task_config = load_yaml(task_config_path)
    measure_config = task_config["measurement"]

    model_config = load_yaml(MODEL_CONFIG)
    diffusion_config = load_yaml(DIFFUSION_CONFIG)

    print(f"Loading FFHQ checkpoint from {model_config['model_path']} ...")
    model = create_model(**model_config).to(device).eval()
    sampler = create_sampler(**diffusion_config)

    operator = get_operator(device=device, **measure_config["operator"])
    noiser = get_noise(**measure_config["noise"])

    print(
        f"Calibrating ({args.operator}) on {args.n_calib} held-out pairs over "
        f"{sampler.num_timesteps} timesteps ..."
    )
    calib_args = argparse.Namespace(
        model_config=str(MODEL_CONFIG),
        diffusion_config=str(DIFFUSION_CONFIG),
        task_config=str(task_config_path),
        N_sample=args.n_calib,
        batch_size=args.calib_batch_size,
        fname="a_star",
        calibration_data=str(data_dir),
        seed=args.seed,
    )
    ap_star, al_star, _ = backward_calibration(calib_args, device)
    a_star_p_path = out_dir / "a_star_p.pth"
    a_star_l_path = out_dir / "a_star_l.pth"
    torch.save(ap_star, a_star_p_path)
    torch.save(al_star, a_star_l_path)

    print("Sampling with the uncalibrated baseline (bdps_clean / DPS-equivalent) ...")
    baseline_cond = get_conditioning_method("bdps_clean", operator, noiser)
    x_start = torch.randn_like(test_labels).requires_grad_()
    baseline = sampler.p_sample_loop(
        model=model,
        x_start=x_start,
        measurement=test_obs,
        measurement_cond_fn=partial(baseline_cond.conditioning, mask=mask),
        record=False,
        save_root=None,
    )

    print("Sampling with the calibrated guidance (bdcdps_clean) ...")
    calibrated_cond = get_conditioning_method(
        "bdcdps_clean",
        operator,
        noiser,
        a_star_p=str(a_star_p_path),
        a_star_l=str(a_star_l_path),
    )
    x_start = torch.randn_like(test_labels).requires_grad_()
    calibrated = sampler.p_sample_loop(
        model=model,
        x_start=x_start,
        measurement=test_obs,
        measurement_cond_fn=partial(calibrated_cond.conditioning, mask=mask),
        record=False,
        save_root=None,
    )

    print(f"\nSaving label/measurement/baseline/calibrated images to {out_dir}")
    for k in range(test_labels.shape[0]):
        to_pil(test_labels[k]).save(out_dir / f"{k:02d}_label.png")
        to_pil(test_obs[k]).save(out_dir / f"{k:02d}_measurement.png")
        to_pil(baseline[k]).save(out_dir / f"{k:02d}_baseline.png")
        to_pil(calibrated[k]).save(out_dir / f"{k:02d}_calibrated.png")
        print(
            f"Sample {k}: PSNR baseline={psnr(baseline[k], test_labels[k]):.2f} dB, "
            f"calibrated={psnr(calibrated[k], test_labels[k]):.2f} dB"
        )


if __name__ == "__main__":
    main()
