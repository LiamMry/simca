import math
import os
from functools import partial
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm.auto import tqdm

from util.img_utils import clear_color
from .posterior_mean_variance import get_mean_processor, get_var_processor


__SAMPLER__ = {}


def register_sampler(name: str):
    def wrapper(cls):
        if __SAMPLER__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __SAMPLER__[name] = cls
        return cls

    return wrapper


def get_sampler(name: str):
    if __SAMPLER__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __SAMPLER__[name]


def create_sampler(
    sampler,
    steps,
    noise_schedule,
    model_mean_type,
    model_var_type,
    dynamic_threshold,
    clip_denoised,
    rescale_timesteps,
    timestep_respacing="",
    model_num_timesteps=1000,
):

    sampler = get_sampler(name=sampler)

    betas = get_named_beta_schedule(noise_schedule, steps)

    if not timestep_respacing:
        timestep_respacing = [steps]

    return sampler(
        use_timesteps=space_timesteps(steps, timestep_respacing),
        betas=betas,
        model_mean_type=model_mean_type,
        model_var_type=model_var_type,
        dynamic_threshold=dynamic_threshold,
        clip_denoised=clip_denoised,
        rescale_timesteps=rescale_timesteps,
        model_num_timesteps=model_num_timesteps,
    )


class GaussianDiffusion:
    def __init__(
        self,
        betas,
        model_mean_type,
        model_var_type,
        dynamic_threshold,
        clip_denoised,
        rescale_timesteps,
    ):

        # use float64 for accuracy.
        betas = np.array(betas, dtype=np.float64)
        self.betas = betas
        assert self.betas.ndim == 1, "betas must be 1-D"
        assert (0 < self.betas).all() and (self.betas <= 1).all(), (
            "betas must be in (0..1]"
        )

        self.num_timesteps = int(self.betas.shape[0])
        self.rescale_timesteps = rescale_timesteps

        # print(self.num_timesteps)
        # print(self.betas, self.betas.shape)
        # exit()

        alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)
        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # log calculation clipped because the posterior variance is 0 at the
        # beginning of the diffusion chain.
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        )
        self.posterior_mean_coef1 = (
            betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev)
            * np.sqrt(alphas)
            / (1.0 - self.alphas_cumprod)
        )

        self.mean_processor = get_mean_processor(
            model_mean_type,
            betas=betas,
            dynamic_threshold=dynamic_threshold,
            clip_denoised=clip_denoised,
        )

        self.var_processor = get_var_processor(model_var_type, betas=betas)

    def q_mean_variance(self, x_start, t):
        """
        Get the distribution q(x_t | x_0).

        :param x_start: the [N x C x ...] tensor of noiseless inputs.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :return: A tuple (mean, variance, log_variance), all of x_start's shape.
        """

        mean = extract_and_expand(self.sqrt_alphas_cumprod, t, x_start) * x_start
        variance = extract_and_expand(1.0 - self.alphas_cumprod, t, x_start)
        log_variance = extract_and_expand(self.log_one_minus_alphas_cumprod, t, x_start)

        return mean, variance, log_variance

    def q_sample(self, x_start, t):
        """
        Diffuse the data for a given number of diffusion steps.

        In other words, sample from q(x_t | x_0).

        :param x_start: the initial data batch.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :param noise: if specified, the split-out normal noise.
        :return: A noisy version of x_start.
        """
        noise = torch.randn_like(x_start)
        assert noise.shape == x_start.shape

        coef1 = extract_and_expand(self.sqrt_alphas_cumprod, t, x_start)
        coef2 = extract_and_expand(self.sqrt_one_minus_alphas_cumprod, t, x_start)

        return coef1 * x_start + coef2 * noise

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """
        Compute the mean and variance of the diffusion posterior:

            q(x_{t-1} | x_t, x_0)

        """
        assert x_start.shape == x_t.shape
        coef1 = extract_and_expand(self.posterior_mean_coef1, t, x_start)
        coef2 = extract_and_expand(self.posterior_mean_coef2, t, x_t)
        posterior_mean = coef1 * x_start + coef2 * x_t
        posterior_variance = extract_and_expand(self.posterior_variance, t, x_t)
        posterior_log_variance_clipped = extract_and_expand(
            self.posterior_log_variance_clipped, t, x_t
        )

        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def _score_coeff(self, idx):
        """
        Coefficient multiplying `score` implicit in this sampler's p_sample
        output, i.e. out["sample"] = <score-free terms> + _score_coeff * score.
        Default is DDPM's: posterior mean = x/sqrt(alpha_t) + gt2*score.
        Subclasses whose p_sample uses a different coefficient (e.g. the
        Euler samplers) must override this.
        """
        beta_t = self.betas[idx]
        return beta_t / np.sqrt(1 - beta_t)

    def p_sample_loop(
        self, model, x_start, measurement, measurement_cond_fn, record, save_root
    ):
        """
        The function used for sampling from noise.
        """
        img = x_start
        device = x_start.device

        for idx in tqdm(list(range(self.num_timesteps))[::-1]):
            time = torch.tensor([idx] * img.shape[0], device=device)
            img = img.requires_grad_()
            out = self.p_sample(x=img, t=time, model=model)

            # --- Compute sampler's coeff that scale measurement consistency --- #
            gt2 = self._score_coeff(idx)

            # --- Compute gradient of likelihood --- #
            grad = measurement_cond_fn(
                measurement=measurement,
                x_prev=img,
                x_0_hat=out["pred_xstart"],
                gt2=gt2,
                idx=idx,
                score=out["score"],
                alpha_bar=self.alphas_cumprod[idx],
            )

            # --- Update diffusing image --- #
            img = out["sample"] + gt2 * grad
            img = img.detach_()

        return img

    def p_sample(self, model, x, t):
        raise NotImplementedError

    def p_mean_variance(self, model, x, t):
        model_output = model(x, self._scale_timesteps(t))

        # In the case of "learned" variance, model will give twice channels.
        if model_output.shape[1] == 2 * x.shape[1]:
            model_output, model_var_values = torch.split(
                model_output, x.shape[1], dim=1
            )
        else:
            # The name of variable is wrong.
            # This will just provide shape information, and
            # will not be used for calculating something important in variance.
            model_var_values = model_output

        model_mean, pred_xstart = self.mean_processor.get_mean_and_xstart(
            x, t, model_output
        )
        model_variance, model_log_variance = self.var_processor.get_variance(
            model_var_values, t
        )
        score = self.mean_processor.get_score(x, t, model_output)

        assert (
            model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        )

        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
            "score": score,
        }

    def _scale_timesteps(self, t):
        if self.rescale_timesteps:
            # print("_scale_timesteps gaussian_diffusion")
            # exit()
            return t.float() * (1000.0 / self.num_timesteps)
        return t


def space_timesteps(num_timesteps, section_counts):
    """
    Create a list of timesteps to use from an original diffusion process,
    given the number of timesteps we want to take from equally-sized portions
    of the original process.
    For example, if there's 300 timesteps and the section counts are [10,15,20]
    then the first 100 timesteps are strided to be 10 timesteps, the second 100
    are strided to be 15 timesteps, and the final 100 are strided to be 20.
    If the stride is a string starting with "ddim", then the fixed striding
    from the DDIM paper is used, and only one section is allowed.
    :param num_timesteps: the number of diffusion steps in the original
                          process to divide up.
    :param section_counts: either a list of numbers, or a string containing
                           comma-separated numbers, indicating the step count
                           per section. As a special case, use "ddimN" where N
                           is a number of steps to use the striding from the
                           DDIM paper.
    :return: a set of diffusion steps from the original process to use.
    """
    if isinstance(section_counts, str):
        if section_counts.startswith("ddim"):
            desired_count = int(section_counts[len("ddim") :])
            for i in range(1, num_timesteps):
                if len(range(0, num_timesteps, i)) == desired_count:
                    return set(range(0, num_timesteps, i))
            raise ValueError(
                f"cannot create exactly {num_timesteps} steps with an integer stride"
            )
        section_counts = [int(x) for x in section_counts.split(",")]
    elif isinstance(section_counts, int):
        section_counts = [section_counts]

    size_per = num_timesteps // len(section_counts)
    extra = num_timesteps % len(section_counts)
    start_idx = 0
    all_steps = []
    for i, section_count in enumerate(section_counts):
        size = size_per + (1 if i < extra else 0)
        if size < section_count:
            raise ValueError(
                f"cannot divide section of {size} steps into {section_count}"
            )
        if section_count <= 1:
            frac_stride = 1
        else:
            frac_stride = (size - 1) / (section_count - 1)
        cur_idx = 0.0
        taken_steps = []
        for _ in range(section_count):
            taken_steps.append(start_idx + round(cur_idx))
            cur_idx += frac_stride
        all_steps += taken_steps
        start_idx += size
    return set(all_steps)


class SpacedDiffusion(GaussianDiffusion):
    """
    A diffusion process which can skip steps in a base diffusion process.
    :param use_timesteps: a collection (sequence or set) of timesteps from the
                          original diffusion process to retain.
    :param kwargs: the kwargs to create the base diffusion process.
    """

    def __init__(self, use_timesteps, **kwargs):
        self.use_timesteps = set(use_timesteps)
        self.timestep_map = []
        self.original_num_steps = len(kwargs["betas"])
        self.model_num_timesteps = kwargs.pop(
            "model_num_timesteps", self.original_num_steps
        )

        base_diffusion = GaussianDiffusion(**kwargs)  # pylint: disable=missing-kwoa
        last_alpha_cumprod = 1.0
        new_betas = []
        for i, alpha_cumprod in enumerate(base_diffusion.alphas_cumprod):
            if i in self.use_timesteps:
                new_betas.append(1 - alpha_cumprod / last_alpha_cumprod)
                last_alpha_cumprod = alpha_cumprod
                self.timestep_map.append(i)
        kwargs["betas"] = np.array(new_betas)
        super().__init__(**kwargs)

    def p_mean_variance(self, model, *args, **kwargs):  # pylint: disable=signature-differs
        return super().p_mean_variance(self._wrap_model(model), *args, **kwargs)

    def training_losses(self, model, *args, **kwargs):  # pylint: disable=signature-differs
        return super().training_losses(self._wrap_model(model), *args, **kwargs)

    def condition_mean(self, cond_fn, *args, **kwargs):
        return super().condition_mean(self._wrap_model(cond_fn), *args, **kwargs)

    def condition_score(self, cond_fn, *args, **kwargs):
        return super().condition_score(self._wrap_model(cond_fn), *args, **kwargs)

    def _wrap_model(self, model):
        if isinstance(model, _WrappedModel):
            return model
        return _WrappedModel(
            model,
            self.timestep_map,
            self.rescale_timesteps,
            self.original_num_steps,
            self.model_num_timesteps,
        )

    def _scale_timesteps(self, t):
        # Scaling is done by the wrapped model.
        return t


class _WrappedModel:
    def __init__(
        self,
        model,
        timestep_map,
        rescale_timesteps,
        original_num_steps,
        model_num_timesteps=None,
    ):
        self.model = model
        self.timestep_map = timestep_map
        self.rescale_timesteps = rescale_timesteps
        self.original_num_steps = original_num_steps
        self.model_num_timesteps = (
            model_num_timesteps
            if model_num_timesteps is not None
            else original_num_steps
        )

    def __call__(self, x, ts, **kwargs):
        map_tensor = torch.tensor(self.timestep_map, device=ts.device, dtype=ts.dtype)
        new_ts = map_tensor[ts]
        if self.rescale_timesteps:
            new_ts = new_ts.float() * (
                self.model_num_timesteps / self.original_num_steps
            )
        return self.model(x, new_ts, **kwargs)


@register_sampler(name="ddpm")
class DDPM(SpacedDiffusion):
    def p_sample(self, model, x, t):
        out = self.p_mean_variance(model, x, t)
        sample = out["mean"]

        noise = torch.randn_like(x)
        if t[0] != 0:  # no noise when t == 0
            sample += torch.exp(0.5 * out["log_variance"]) * noise

        return {
            "sample": sample,
            "pred_xstart": out["pred_xstart"],
            "score": out["score"],
        }


@register_sampler(name="euler_maruyama")
class EulerMaruyama(SpacedDiffusion):
    def _score_coeff(self, idx):
        # drift = 0.5*beta_t*x + beta_t*score, so score's coefficient is beta_t.
        return self.betas[idx]

    def p_sample(self, model, x, t):
        out = self.p_mean_variance(model, x, t)

        # Discretised reverse-time VP-SDE (Euler-Maruyama):
        #   dx = [β_t/2 · x_t + β_t · score(x_t, t)] dt + sqrt(β_t) dW
        # score is obtained from the epsilon prediction:
        #   score = -eps / sqrt(1 - ᾱ_t)   (see EpsilonXMeanProcessor.get_score)
        beta_t = extract_and_expand(self.betas, t, x)
        drift = 0.5 * beta_t * x + beta_t * out["score"]

        noise = torch.randn_like(x)
        diffusion = torch.sqrt(beta_t) * noise if t[0] != 0 else torch.zeros_like(x)

        sample = x + drift + diffusion

        return {
            "sample": sample,
            "pred_xstart": out["pred_xstart"],
            "score": out["score"],
        }


@register_sampler(name="euler_ode")
class EulerODE(SpacedDiffusion):
    def _score_coeff(self, idx):
        # drift = 0.5*beta_t*(x + score), so score's coefficient is 0.5*beta_t.
        return 0.5 * self.betas[idx]

    def p_sample(self, model, x, t):
        out = self.p_mean_variance(model, x, t)

        beta_t = extract_and_expand(self.betas, t, x)

        # Probability flow ODE (deterministic): half score coefficient vs the SDE.
        # Reverse ODE: dx/dτ = β_t/2 · x_t + β_t/2 · score(x_t, t)
        drift = 0.5 * beta_t * (x + out["score"])
        sample = x + drift

        return {
            "sample": sample,
            "pred_xstart": out["pred_xstart"],
            "score": out["score"],
        }


@register_sampler(name="ddim")
class DDIM(SpacedDiffusion):
    """
    Deterministic DDIM (Song et al. 2021), eta=0:
        x_{t-1} = sqrt(abar_{t-1}) * pred_xstart + sqrt(1 - abar_{t-1}) * eps
    eps is recovered from the score the same way every other sampler here
    does: eps = -sqrt(1 - abar_t) * score (see EpsilonXMeanProcessor.get_score).
    """

    def _score_coeff(self, idx):
        # Substituting pred_xstart and eps as affine functions of score into
        # the update above gives out["sample"] = coeff_x * x + _score_coeff * score,
        # with:
        #   _score_coeff = sqrt(abar_{t-1})*(1-abar_t)/sqrt(abar_t) - sqrt(1-abar_{t-1})*sqrt(1-abar_t)
        alpha_bar = self.alphas_cumprod[idx]
        alpha_bar_prev = self.alphas_cumprod_prev[idx]
        return np.sqrt(alpha_bar_prev) * (1.0 - alpha_bar) / np.sqrt(
            alpha_bar
        ) - np.sqrt(1.0 - alpha_bar_prev) * np.sqrt(1.0 - alpha_bar)

    def p_sample(self, model, x, t):
        out = self.p_mean_variance(model, x, t)

        alpha_bar = extract_and_expand(self.alphas_cumprod, t, x)
        alpha_bar_prev = extract_and_expand(self.alphas_cumprod_prev, t, x)
        eps = -torch.sqrt(1.0 - alpha_bar) * out["score"]

        sample = (
            torch.sqrt(alpha_bar_prev) * out["pred_xstart"]
            + torch.sqrt(1.0 - alpha_bar_prev) * eps
        )

        return {
            "sample": sample,
            "pred_xstart": out["pred_xstart"],
            "score": out["score"],
        }


# =================
# Helper functions
# =================


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    """
    Get a pre-defined beta schedule for the given name.

    The beta schedule library consists of beta schedules which remain similar
    in the limit of num_diffusion_timesteps.
    Beta schedules may be added, but should not be removed or changed once
    they are committed to maintain backwards compatibility.
    """
    if schedule_name == "linear":
        # Linear schedule from Ho et al, extended to work for any number of
        # diffusion steps.
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02

        # beta_start = 0.0001
        # beta_end = 0.02

        return np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].

    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


# ================
# Helper function
# ================


def extract_and_expand(array, time, target):
    array = torch.from_numpy(array).to(target.device)[time].float()
    while array.ndim < target.ndim:
        array = array.unsqueeze(-1)
    return array.expand_as(target)


def expand_as(array, target):
    if isinstance(array, np.ndarray):
        array = torch.from_numpy(array)
    elif isinstance(array, np.float):
        array = torch.tensor([array])

    while array.ndim < target.ndim:
        array = array.unsqueeze(-1)

    return array.expand_as(target).to(target.device)


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.

    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = torch.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)
