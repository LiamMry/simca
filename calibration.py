from functools import partial
import gc
import os
import argparse
import yaml
from tqdm import tqdm

import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

from guided_diffusion.condition_methods import get_conditioning_method
from guided_diffusion.measurements import get_noise, get_operator
from guided_diffusion.unet import create_model
from guided_diffusion.gaussian_diffusion import create_sampler


def load_yaml(file_path: str) -> dict:
    with open(file_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config


def main():

    # Map --calibration values to the function that runs them. Built inside
    # main() so the names resolve (the functions are defined below, but main()
    # is only invoked at module load, after every def).
    calibrations = {
        "forward": forward_calibration,
        "backward": backward_calibration,
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_config", type=str)
    parser.add_argument("--diffusion_config", type=str)
    parser.add_argument("--task_config", type=str)
    parser.add_argument("--N_sample", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--fname", type=str, default="a_star")
    parser.add_argument(
        "--calibration_data",
        type=str,
        default="datasets/ffhq/calibration",
        help="Calibration split from prepare_data.py: label/x.pth and obs/<task>/{yn,mask}.pth.",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--calibration",
        type=str,
        nargs="+",
        required=True,
        choices=sorted(calibrations),
        metavar="NAME",
        help="One or more calibrations to run, e.g. backward.",
    )

    args = parser.parse_args()

    # Device setting
    device_str = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    print(f"[INFO]: Using device {device_str}.", flush=True)

    # Set the seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    for name in args.calibration:
        print(f"[INFO]: Running calibration {name}.", flush=True)
        calibrations[name](args, device)
        plt.close("all")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def forward_calibration(args, device):

    # Load configurations
    model_config = load_yaml(args.model_config)
    diffusion_config = load_yaml(args.diffusion_config)
    task_config = load_yaml(args.task_config)

    # Setup directories
    os.makedirs(
        os.path.join(
            f"./calibration_weights/{task_config['data']['name']}/",
            "calibration_forward/",
            f"{task_config['measurement']['operator']['name']}",
            f"{task_config['conditioning']['method']}",
        ),
        exist_ok=True,
    )
    save_dir = os.path.join(
        f"./calibration_weights/{task_config['data']['name']}/",
        "calibration_forward/",
        f"{task_config['measurement']['operator']['name']}",
        f"{task_config['conditioning']['method']}",
    )

    # Load model
    model = create_model(**model_config)
    model = model.to(device)
    model.eval()

    # Prepare Operator and noise
    measure_config = task_config["measurement"]
    operator = get_operator(device=device, **measure_config["operator"])
    noiser = get_noise(**measure_config["noise"])

    # Prepare dataloader
    calibration_set_label = torch.load(os.path.join(args.calibration_data, "label", "x.pth"))

    # Prepare conditioning method (the uncalibrated measurement term to weight)
    cond_config = task_config["conditioning"]
    cond_method = get_conditioning_method(
        cond_config["method"], operator, noiser, **cond_config["params"]
    )
    measurement_cond_fn = cond_method.conditioning

    ## Exception) In case of inpainting, we need to generate a mask
    if measure_config["operator"]["name"] in ["random_inpainting", "box_inpainting"]:
        mask = torch.load(
            f"{args.calibration_data}/obs/{measure_config['operator']['name']}/mask.pth"
        )
        measurement_cond_fn = partial(cond_method.conditioning, mask=mask)

    # Load diffusion sampler
    sampler = create_sampler(**diffusion_config)

    # Load observations
    print(
        f"[INFO] : Loading observation : {args.calibration_data}/obs/{measure_config['operator']['name']}/yn.pth"
    )
    obs = torch.load(
        f"{args.calibration_data}/obs/{measure_config['operator']['name']}/yn.pth"
    )

    # Auxiliary variables
    N_sample = args.N_sample
    batch_size = args.batch_size
    assert N_sample <= calibration_set_label.shape[0]
    fname = args.fname

    ap_star_num = {}
    al_star_num = {}
    a_star_denum = {}

    avg_s_square_norm = {}
    avg_f_square_norm = {}
    avg_stf = {}
    avg_stgrad = {}
    avg_ftgrad = {}

    # --- Computation of a_star_num --- #
    # Loop over timesteps t
    for j in tqdm(list(range(sampler.num_timesteps))[::-1]):
        # --- Compute gt2 --- #
        # Part of the conditioning interface; the registered terms do not use
        # its value, so the simulation-free weights do not depend on it.
        gt2 = sampler.betas[j] / np.sqrt(1 - sampler.betas[j])

        # Loop over batches of images x0
        for i in range(0, N_sample, batch_size):
            end = min(i + batch_size, N_sample)
            x0 = calibration_set_label[i:end, ...].to(device)
            yn = obs[i:end, ...].to(device)

            # --- Sample xt ~ p_t(xt | x0) --- #
            tnsr_j = torch.tensor([j] * x0.shape[0], device=device)
            xt = sampler.q_sample(x0, t=tnsr_j)

            # --- Compute intermediate terms --- #
            # ∇ log p_t(xt | x0)
            gradx_log_p_xt_x0 = -(
                (xt - sampler.sqrt_alphas_cumprod[j] * x0)
                / sampler.sqrt_one_minus_alphas_cumprod[j] ** 2
            ).cpu()
            # x0hat & score
            xt = xt.requires_grad_()
            out = sampler.p_sample(x=xt, t=tnsr_j, model=model)
            x0hat = out["pred_xstart"]
            score = out["score"].detach().cpu()

            # ∇ log p_t(y | xt)
            grad = measurement_cond_fn(
                measurement=yn,
                x_prev=xt,
                x_0_hat=x0hat,
                gt2=gt2,
                alpha_bar=sampler.alphas_cumprod[j],
            )

            xt = xt.detach()
            x0hat = x0hat.detach().cpu()
            grad = grad.detach().cpu()
            del out

            # Reference cycles between graph nodes and their saved tensors are
            # not freed by refcounting; collect() keeps them from accumulating
            # on the GPU across the timestep loop.
            gc.collect()

            # Both terms sum over the batch dimension, so the accumulated
            # values match the batch_size=1 computation.
            try:
                avg_s_square_norm[str(j)] += torch.sum(torch.square(score))
                avg_f_square_norm[str(j)] += torch.sum(torch.square(grad))
                avg_stf[str(j)] += torch.sum(score * grad)
                avg_stgrad[str(j)] += torch.sum(score * gradx_log_p_xt_x0)
                avg_ftgrad[str(j)] += torch.sum(grad * gradx_log_p_xt_x0)

            except KeyError:
                avg_s_square_norm[str(j)] = torch.sum(torch.square(score))
                avg_f_square_norm[str(j)] = torch.sum(torch.square(grad))
                avg_stf[str(j)] = torch.sum(score * grad)
                avg_stgrad[str(j)] = torch.sum(score * gradx_log_p_xt_x0)
                avg_ftgrad[str(j)] = torch.sum(grad * gradx_log_p_xt_x0)

        # --- Conditional sampler step using a*_t (backward pass) --- #
        # a*_t now uses the statistics accumulated over *all* samples at this
        # timestep, instead of only the batches seen so far.
        ap_star_num[str(j)] = (avg_f_square_norm[str(j)] / N_sample) * (avg_stgrad[str(j)] / N_sample) - (avg_stf[str(j)] / N_sample) * (avg_ftgrad[str(j)] / N_sample)  # fmt: skip
        al_star_num[str(j)] = (avg_s_square_norm[str(j)] / N_sample) * (avg_ftgrad[str(j)] / N_sample) - (avg_stf[str(j)] / N_sample) * (avg_stgrad[str(j)] / N_sample)  # fmt: skip
        a_star_denum[str(j)] = (avg_s_square_norm[str(j)] / N_sample) * (avg_f_square_norm[str(j)] / N_sample) - (avg_stf[str(j)] / N_sample)**2  # fmt: skip

    # --- Compute a_star --- #
    # Raw
    ap_star_raw = {}
    al_star_raw = {}
    for key in ap_star_num:
        ap_star_raw[key] = ap_star_num[key] / a_star_denum[key]
        al_star_raw[key] = al_star_num[key] / a_star_denum[key]
    torch.save(
        ap_star_raw,
        os.path.join(save_dir, f"{fname}_p_{sampler.num_timesteps}_{N_sample}.pth"),
    )
    torch.save(
        al_star_raw,
        os.path.join(save_dir, f"{fname}_l_{sampler.num_timesteps}_{N_sample}.pth"),
    )

    # --- Plot weights --- #
    xx = [float(key) for key in list(ap_star_raw.keys())][::-1]

    fig, axs = plt.subplots(2, 3, figsize=(18, 14))
    axs[0, 0].semilogy(xx, list(ap_star_raw.values())[::-1])
    axs[0, 0].grid()
    axs[0, 0].set_title("ap_star")
    axs[0, 1].semilogy(xx, list(ap_star_num.values())[::-1])
    axs[0, 1].grid()
    axs[0, 1].set_title("ap_star_num")
    axs[0, 2].semilogy(xx, list(a_star_denum.values())[::-1])
    axs[0, 2].grid()
    axs[0, 2].set_title("ap_star_denum")

    axs[1, 0].semilogy(xx, list(al_star_raw.values())[::-1])
    axs[1, 0].grid()
    axs[1, 0].set_title("al_star")
    axs[1, 1].semilogy(xx, list(al_star_num.values())[::-1])
    axs[1, 1].grid()
    axs[1, 1].set_title("al_star_num")
    axs[1, 2].semilogy(xx, list(a_star_denum.values())[::-1])
    axs[1, 2].grid()
    axs[1, 2].set_title("al_star_denum")
    fig.suptitle(
        f"a_(p,l)* {task_config['conditioning']['method']} {task_config['measurement']['operator']['name']}",
        fontsize=14,
    )
    plt.savefig(
        os.path.join(
            save_dir,
            f"plot_{fname}_{sampler.num_timesteps}_{N_sample}_{diffusion_config['sampler']}.png",
        )
    )
    plt.close()

    return (
        ap_star_raw,
        al_star_raw,
        os.path.join(save_dir, f"{fname}_{sampler.num_timesteps}_{N_sample}.pth"),
    )


def backward_calibration(args, device):

    # Load configurations
    model_config = load_yaml(args.model_config)
    diffusion_config = load_yaml(args.diffusion_config)
    task_config = load_yaml(args.task_config)

    # Setup directories
    os.makedirs(
        os.path.join(
            f"./calibration_weights/{task_config['data']['name']}/",
            "calibration_backward/",
            f"{task_config['measurement']['operator']['name']}",
            f"{task_config['conditioning']['method']}",
        ),
        exist_ok=True,
    )
    save_dir = os.path.join(
        f"./calibration_weights/{task_config['data']['name']}/",
        "calibration_backward/",
        f"{task_config['measurement']['operator']['name']}",
        f"{task_config['conditioning']['method']}",
    )

    # Load model
    model = create_model(**model_config)
    model = model.to(device)
    model.eval()

    # Prepare Operator and noise
    measure_config = task_config["measurement"]
    operator = get_operator(device=device, **measure_config["operator"])
    noiser = get_noise(**measure_config["noise"])

    # Prepare dataloader
    calibration_set_label = torch.load(os.path.join(args.calibration_data, "label", "x.pth"))

    # Prepare conditioning method (the uncalibrated measurement term to weight)
    cond_config = task_config["conditioning"]
    cond_method = get_conditioning_method(
        cond_config["method"], operator, noiser, **cond_config["params"]
    )
    measurement_cond_fn = cond_method.conditioning

    ## Exception) In case of inpainting, we need to generate a mask
    if measure_config["operator"]["name"] in ["random_inpainting", "box_inpainting"]:
        mask = torch.load(
            f"{args.calibration_data}/obs/{measure_config['operator']['name']}/mask.pth"
        )
        measurement_cond_fn = partial(cond_method.conditioning, mask=mask)

    # Load diffusion sampler
    sampler = create_sampler(**diffusion_config)

    # Load observations
    print(
        f"[INFO] : Loading observation : {args.calibration_data}/obs/{measure_config['operator']['name']}/yn.pth"
    )
    obs = torch.load(
        f"{args.calibration_data}/obs/{measure_config['operator']['name']}/yn.pth"
    )

    # Auxiliary variables
    N_sample = args.N_sample
    batch_size = args.batch_size
    assert N_sample <= calibration_set_label.shape[0]
    fname = args.fname

    ap_star_num = {}
    al_star_num = {}
    a_star_denum = {}

    avg_s_square_norm = {}
    avg_f_square_norm = {}
    avg_stf = {}
    avg_stgrad = {}
    avg_ftgrad = {}

    # Persistent state of the reverse chain for *every* sample. With the loops
    # inverted (timesteps outer, batches inner) each sample's xt must survive
    # across timesteps, so we keep them all in one CPU tensor and move batch
    # slices to the device on demand.
    xt_all = torch.randn_like(calibration_set_label[:N_sample, ...])

    # --- Computation of a_star_num --- #
    # Loop over timesteps t
    for j in tqdm(list(range(sampler.num_timesteps))[::-1]):
        # --- Compute gt2 --- #
        # gt2 is the coefficient multiplying `score` inside sampler.p_sample's
        # output, i.e. out["sample"] = <score-free terms> + gt2 * score.
        # sampler._score_coeff(j) supplies the value for whichever sampler is
        # active (see the p_sample overrides in gaussian_diffusion.py). Both
        # corrections applied further down, gt2 * al_star_t * grad and
        # gt2 * (ap_star_t - 1) * score, use it, exactly as p_sample_loop does
        # at sampling time.
        gt2 = sampler._score_coeff(j)

        # Per-batch quantities needed to apply the conditional update once
        # a*_t has been accumulated over all samples at this timestep.
        batch_samples = []
        batch_grads = []
        batch_scores = []
        batch_slices = []

        # Loop over batches of images x0
        for i in range(0, N_sample, batch_size):
            end = min(i + batch_size, N_sample)
            x0 = calibration_set_label[i:end, ...].to(device)
            yn = obs[i:end, ...].to(device)
            xt = xt_all[i:end, ...].to(device)

            # --- Sample xt ~ p_t(xt | x0) --- #
            tnsr_j = torch.tensor([j] * x0.shape[0], device=device)

            # --- Compute intermediate terms --- #
            # ∇ log p_t(xt | x0)
            gradx_log_p_xt_x0 = -(
                (xt - sampler.sqrt_alphas_cumprod[j] * x0)
                / sampler.sqrt_one_minus_alphas_cumprod[j] ** 2
            ).cpu()
            # x0hat & score
            xt = xt.requires_grad_()
            out = sampler.p_sample(x=xt, t=tnsr_j, model=model)
            x0hat = out["pred_xstart"]
            score = out["score"].detach().cpu()

            # ∇ log p_t(y | xt)
            grad = measurement_cond_fn(
                measurement=yn,
                x_prev=xt,
                x_0_hat=x0hat,
                gt2=gt2,
                alpha_bar=sampler.alphas_cumprod[j],
            )

            xt = xt.detach()
            x0hat = x0hat.detach().cpu()
            grad = grad.detach().cpu()
            sample = out["sample"].detach().cpu()
            del out

            # Reference cycles between graph nodes and their saved tensors are
            # not freed by refcounting; collect() keeps them from accumulating
            # on the GPU across the timestep loop.
            gc.collect()

            # Both terms sum over the batch dimension, so the accumulated
            # values match the batch_size=1 computation.
            try:
                avg_s_square_norm[str(j)] += torch.sum(torch.square(score))
                avg_f_square_norm[str(j)] += torch.sum(torch.square(grad))
                avg_stf[str(j)] += torch.sum(score * grad)
                avg_stgrad[str(j)] += torch.sum(score * gradx_log_p_xt_x0)
                avg_ftgrad[str(j)] += torch.sum(grad * gradx_log_p_xt_x0)

            except KeyError:
                avg_s_square_norm[str(j)] = torch.sum(torch.square(score))
                avg_f_square_norm[str(j)] = torch.sum(torch.square(grad))
                avg_stf[str(j)] = torch.sum(score * grad)
                avg_stgrad[str(j)] = torch.sum(score * gradx_log_p_xt_x0)
                avg_ftgrad[str(j)] = torch.sum(grad * gradx_log_p_xt_x0)

            # Defer the conditional update until a*_t sees every sample.
            batch_samples.append(sample)
            batch_grads.append(grad)
            batch_scores.append(score)
            batch_slices.append((i, end))

        # --- Conditional sampler step using a*_t (backward pass) --- #
        # a*_t now uses the statistics accumulated over *all* samples at this
        # timestep, instead of only the batches seen so far.
        ap_star_num[str(j)] = (avg_f_square_norm[str(j)] / N_sample) * (avg_stgrad[str(j)] / N_sample) - (avg_stf[str(j)] / N_sample) * (avg_ftgrad[str(j)] / N_sample)  # fmt: skip
        al_star_num[str(j)] = (avg_s_square_norm[str(j)] / N_sample) * (avg_ftgrad[str(j)] / N_sample) - (avg_stf[str(j)] / N_sample) * (avg_stgrad[str(j)] / N_sample)  # fmt: skip
        a_star_denum[str(j)] = (avg_s_square_norm[str(j)] / N_sample) * (avg_f_square_norm[str(j)] / N_sample) - (avg_stf[str(j)] / N_sample)**2  # fmt: skip

        ap_star_t = (ap_star_num[str(j)] / a_star_denum[str(j)]).to(device)
        al_star_t = (al_star_num[str(j)] / a_star_denum[str(j)]).to(device)

        # Reproduce the conditional update of p_sample_loop, but scale *both*
        # the prior score (by ap*_t) and the likelihood gradient (by al*_t).
        # The likelihood: grad approximates the score of p(y | xt), so it enters
        # the update with the same coefficient gt2 as the prior score.
        # The prior: out["sample"] already contains gt2 * score implicitly
        # (prior scale = 1), where gt2 is the sampler-specific score
        # coefficient computed above. Adding gt2 * (ap_star_t - 1) * score
        # upgrades that implicit scale to ap*_t without touching p_sample.
        for sample, grad, score, (i, end) in zip(
            batch_samples, batch_grads, batch_scores, batch_slices
        ):
            xt = (
                sample.to(device)
                + gt2 * (ap_star_t - 1.0) * score.to(device)
                + gt2 * al_star_t * grad.to(device)
            )
            xt_all[i:end, ...] = xt.detach().cpu()

    # End of the reverse chain: xt_all now holds the final reconstructions.
    final_xt = [xt_all]

    # --- Compute a_star --- #
    # Raw
    ap_star_raw = {}
    al_star_raw = {}
    for key in ap_star_num:
        ap_star_raw[key] = ap_star_num[key] / a_star_denum[key]
        al_star_raw[key] = al_star_num[key] / a_star_denum[key]
    torch.save(
        ap_star_raw,
        os.path.join(
            save_dir,
            f"{fname}_p_{sampler.num_timesteps}_{N_sample}_{diffusion_config['sampler']}.pth",
        ),
    )
    torch.save(
        al_star_raw,
        os.path.join(
            save_dir,
            f"{fname}_l_{sampler.num_timesteps}_{N_sample}_{diffusion_config['sampler']}.pth",
        ),
    )

    # --- Plot weights --- #
    xx = [float(key) for key in list(ap_star_raw.keys())][::-1]

    fig, axs = plt.subplots(2, 3, figsize=(18, 14))
    axs[0, 0].semilogy(xx, list(ap_star_raw.values())[::-1])
    axs[0, 0].grid()
    axs[0, 0].set_title("ap_star")
    axs[0, 1].semilogy(xx, list(ap_star_num.values())[::-1])
    axs[0, 1].grid()
    axs[0, 1].set_title("ap_star_num")
    axs[0, 2].semilogy(xx, list(a_star_denum.values())[::-1])
    axs[0, 2].grid()
    axs[0, 2].set_title("ap_star_denum")

    axs[1, 0].semilogy(xx, list(al_star_raw.values())[::-1])
    axs[1, 0].grid()
    axs[1, 0].set_title("al_star")
    axs[1, 1].semilogy(xx, list(al_star_num.values())[::-1])
    axs[1, 1].grid()
    axs[1, 1].set_title("al_star_num")
    axs[1, 2].semilogy(xx, list(a_star_denum.values())[::-1])
    axs[1, 2].grid()
    axs[1, 2].set_title("al_star_denum")
    fig.suptitle(
        f"a_(p,l)* {task_config['conditioning']['method']} {task_config['measurement']['operator']['name']}",
        fontsize=14,
    )
    plt.savefig(
        os.path.join(
            save_dir,
            f"plot_{fname}_{sampler.num_timesteps}_{N_sample}_{diffusion_config['sampler']}.png",
        )
    )
    plt.close()

    # --- Grid plot of the last xt (final reconstructions) --- #
    final_xt = torch.cat(final_xt, dim=0).cpu()
    # Images live in [-1, 1]; rescale to [0, 1] for display.
    final_xt = (final_xt * 0.5 + 0.5).clamp(0, 1)
    nrow = int(np.ceil(np.sqrt(final_xt.shape[0])))
    grid = make_grid(final_xt, nrow=nrow, padding=2)
    grid = grid.permute(1, 2, 0).numpy()

    plt.figure(figsize=(12, 12))
    plt.imshow(grid)
    plt.axis("off")
    plt.title(
        f"last xt {task_config['conditioning']['method']} {task_config['measurement']['operator']['name']}"
    )
    plt.savefig(
        os.path.join(
            save_dir,
            f"grid_xt_{fname}_{sampler.num_timesteps}_{N_sample}_{diffusion_config['sampler']}.png",
        ),
        bbox_inches="tight",
    )
    plt.close()

    return (
        ap_star_raw,
        al_star_raw,
        os.path.join(
            save_dir,
            f"{fname}_{sampler.num_timesteps}_{N_sample}_{diffusion_config['sampler']}.pth",
        ),
    )


if __name__ == "__main__":
    main()
