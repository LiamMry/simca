from functools import partial
import os
import argparse
import yaml

import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# --- Added libraries --- #
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
# ----------------------- #

from guided_diffusion.condition_methods import get_conditioning_method
from guided_diffusion.measurements import get_noise, get_operator
from guided_diffusion.unet import create_model
from guided_diffusion.gaussian_diffusion import create_sampler
from data.dataloader import get_dataset, get_dataloader
from util.img_utils import clear_color, mask_generator
from util.logger import get_logger


def load_yaml(file_path: str) -> dict:
    with open(file_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_config", type=str)
    parser.add_argument("--diffusion_config", type=str)
    parser.add_argument("--task_config", type=str)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default="./results")
    # --- Code addedd here --- #
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_sample", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--tag", type=str, default="")
    # ------------------------ #
    args = parser.parse_args()

    # Set the seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    # torch.cuda.set_device('cuda:{}'.format(args.gpu))

    # logger
    logger = get_logger()

    # Device setting
    device_str = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device set to {device_str}.")
    device = torch.device(device_str)

    # Load configurations
    model_config = load_yaml(args.model_config)
    diffusion_config = load_yaml(args.diffusion_config)
    task_config = load_yaml(args.task_config)

    # assert model_config['learn_sigma'] == diffusion_config['learn_sigma'], \
    # "learn_sigma must be the same for model and diffusion configuartion."

    # Load model
    model = create_model(**model_config)
    model = model.to(device)
    model.eval()

    # Prepare Operator and noise
    measure_config = task_config["measurement"]
    operator = get_operator(device=device, **measure_config["operator"])
    noiser = get_noise(**measure_config["noise"])
    logger.info(
        f"Operation: {measure_config['operator']['name']} / Noise: {measure_config['noise']['name']}"
    )

    # Prepare conditioning method
    cond_config = task_config["conditioning"]
    cond_method = get_conditioning_method(
        cond_config["method"], operator, noiser, **cond_config["params"]
    )
    measurement_cond_fn = cond_method.conditioning
    logger.info(f"Conditioning method : {task_config['conditioning']['method']}")

    # Load diffusion sampler
    sampler = create_sampler(**diffusion_config)
    sample_fn = partial(
        sampler.p_sample_loop, model=model, measurement_cond_fn=measurement_cond_fn
    )

    # Working directory
    # out_path = os.path.join(args.save_dir, measure_config['operator']['name'], f"{cond_config['method']}_{args.seed}", f"global_scale_{cond_config['params']['global_scale']}")
    out_path = os.path.join(
        args.save_dir,
        measure_config["operator"]["name"],
        f"{cond_config['method']}{args.tag}_{args.seed}",
    )
    os.makedirs(out_path, exist_ok=True)
    for img_dir in [
        "input",
        "recon",
    ]:
        os.makedirs(os.path.join(out_path, img_dir), exist_ok=True)

    # --- Cod added here --- #
    os.makedirs(os.path.join(out_path, "tensor"), exist_ok=True)
    # ---------------------- #

    # --- Code added here: per-sample metrics file --- #
    metrics_path = os.path.join(out_path, "metrics.csv")
    with open(metrics_path, "w") as f:
        f.write("idx,psnr,ssim,mse_reproj\n")
    # ------------------------------------------------- #

    # Prepare dataloader
    data_config = task_config["data"]
    dataset = get_dataset(**data_config)
    dataset = torch.utils.data.Subset(dataset, range(min(args.n_sample, len(dataset))))
    loader = get_dataloader(
        dataset, batch_size=args.batch_size, num_workers=0, train=False
    )

    # Do Inference
    for i, (ref_img, obs) in enumerate(loader):
        # i is now a batch index; i0 is the global index of the batch's first image
        # i0 = i * args.batch_size
        # if i0 >= args.n_sample:
        #     break
        # # Trim the last batch so that exactly n_sample images are processed
        # ref_img = ref_img[: args.n_sample - i0]

        # logger.info(f"Inference for images {i0} to {i0 + ref_img.shape[0] - 1}")
        ref_img = ref_img.to(device)
        obs = obs.to(device).detach()

        # Exception) In case of inpainging,
        if measure_config["operator"]["name"] in ["random_inpainting","box_inpainting"]:  # fmt: skip
            mask = torch.load(os.path.join(data_config["root"], "obs", data_config["task_name"], "mask.pth"))  # fmt: skip
            measurement_cond_fn = partial(cond_method.conditioning, mask=mask)
            sample_fn = partial(sample_fn, measurement_cond_fn=measurement_cond_fn)

        # Sampling
        x_start = torch.randn(ref_img.shape, device=device).requires_grad_()
        sample = sample_fn(x_start=x_start, measurement=obs, record=True, save_root=out_path)  # fmt: skip

        # --- Code added here --- #
        # if measure_config["operator"]["name"] in ["random_inpainting", "box_inpainting"]:  # fmt: skip
        #     yhat = operator.forward(sample, mask=mask)
        # else:
        #     yhat = operator.forward(sample).detach()

        op_kwargs = {"mask": mask} if measure_config["operator"]["name"] in ["random_inpainting", "box_inpainting"] else {}  # fmt: skip
        yhat = operator.forward(sample.detach(), **op_kwargs)

        # Save and evaluate each image of the batch under its global index
        for k in range(ref_img.shape[0]):
            g = i * args.batch_size + k
            fname = str(g).zfill(5) + ".png"

            dapsPostProcess(sample[k]).save(os.path.join(out_path, "recon", f"{fname}"))  # fmt: skip

            x = (ref_img[k] * 0.5 + 0.5).clip(0, 1).permute(1, 2, 0).cpu().numpy()
            xhat = (sample[k].detach() * 0.5 + 0.5).clip(0, 1).permute(1, 2, 0).cpu().numpy()  # fmt: skip
            psnr = peak_signal_noise_ratio(x, xhat, data_range=1.0)
            ssim = structural_similarity(x, xhat, channel_axis=2, data_range=1.0)
            mse_reproj = torch.mean((yhat[k] - obs[k]) ** 2).item()
            with open(metrics_path, "a") as f:
                f.write(f"{g},{psnr:.4f},{ssim:.4f},{mse_reproj:.6f}\n")
        logger.info(f"Batch {i}: last PSNR {psnr:.2f} dB, SSIM {ssim:.3f}")


# # --- Function added here --- #
# def toNumpyImage(sample):

#     # sample = sample[0, ...].detach()  # remove batch dimension
#     sample = (sample * 0.5 + 0.5).clip(0, 1)  # rescale [0, 1]
#     sample = sample.permute(1, 2, 0).cpu().numpy()  # shape [256, 256, 3]

#     return sample


# # --------------------------- #


# --- Function added here --- #
def dapsPostProcess(sample):

    # sample = sample[0, ...]  # remove batch dimension
    sample = (sample * 0.5 + 0.5).clip(0, 1)  # rescale [0, 1]
    sample = (
        sample.permute(1, 2, 0).cpu().numpy() * 255
    )  # shape [256, 256, 3] and rescale [0, 255]
    sample = sample.astype(np.uint8)  # Cast int
    sample = Image.fromarray(sample)

    return sample


def dpsPostProcess(sample):
    sample = sample.detach().cpu()
    sample -= sample.min()
    sample /= sample.max()
    sample = np.transpose(sample, (1, 2, 0)).numpy() * 255
    sample = sample.astype(np.uint8)  # Cast int
    sample = Image.fromarray(sample)

    return sample


# --------------------------- #

if __name__ == "__main__":
    main()
