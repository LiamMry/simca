from abc import ABC, abstractmethod
import torch
import numpy as np
import matplotlib.pyplot as plt

__CONDITIONING_METHOD__ = {}


def register_conditioning_method(name: str):
    def wrapper(cls):
        if __CONDITIONING_METHOD__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __CONDITIONING_METHOD__[name] = cls
        return cls

    return wrapper


def get_conditioning_method(name: str, operator, noiser, **kwargs):
    if __CONDITIONING_METHOD__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __CONDITIONING_METHOD__[name](operator=operator, noiser=noiser, **kwargs)


class ConditioningMethod(ABC):
    def __init__(self, operator, noiser, **kwargs):
        self.operator = operator
        self.noiser = noiser

    def project(self, data, noisy_measurement, **kwargs):
        return self.operator.project(data=data, measurement=noisy_measurement, **kwargs)

    def grad_and_value(self, x_prev, x_0_hat, measurement, **kwargs):
        if self.noiser.__name__ == "gaussian":
            difference = measurement - self.operator.forward(x_0_hat, **kwargs)
            norm = torch.linalg.norm(difference)
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]

        elif self.noiser.__name__ == "poisson":
            Ax = self.operator.forward(x_0_hat, **kwargs)
            difference = measurement - Ax
            norm = torch.linalg.norm(difference) / measurement.abs()
            norm = norm.mean()
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]

        else:
            raise NotImplementedError

        return norm_grad, norm

    @abstractmethod
    def conditioning(self, x_prev, measurement, **kwargs):
        pass


@register_conditioning_method(name="bdps_clean")
class BatchedPosteriorSamplingClean(ConditioningMethod):
    """
    DPS term with the exact Gaussian likelihood weight:
    -1/(2 sigma^2) * grad ||y - A(x0hat)||^2, i.e. w_u = w_f = 1. The original
    DPS instead normalizes the step by the residual norm and tunes it by hand.
    """

    def __init__(self, operator, noiser, **kwargs):
        super().__init__(operator, noiser)

    def conditioning(self, x_prev, x_0_hat, measurement, **kwargs):
        sq_difference = torch.square(measurement - self.operator.forward(x_0_hat, **kwargs))  # fmt: skip # (B, C_y, H_y, W_y)
        sq_norm = (sq_difference.reshape(sq_difference.shape[0], -1).sum(dim=1))  # fmt: skip # (B,)
        grad = torch.autograd.grad(outputs=sq_norm.sum(), inputs=x_prev)[0]  # fmt: skip # (B, C_x, H_x, W_x)

        return -1 / (2 * self.noiser.sigma**2) * grad


# --- Code added here --- #
@register_conditioning_method(name="bdcdps_clean")
class BatchedDualCalibratedPosteriorSamplingClean(ConditioningMethod):
    def __init__(self, operator, noiser, **kwargs):
        super().__init__(operator, noiser)
        self.a_star_p = torch.load(kwargs.get("a_star_p", None))
        self.a_star_l = torch.load(kwargs.get("a_star_l", None))

    def conditioning(self, x_prev, x_0_hat, measurement, **kwargs):

        idx = kwargs.get("idx", None)
        assert idx != None

        score = kwargs.get("score", None)
        assert score is not None

        sq_difference = torch.square(measurement - self.operator.forward(x_0_hat, **kwargs))  # fmt: skip # (B, C_y, H_y, W_y)
        sq_norm = (sq_difference.reshape(sq_difference.shape[0], -1).sum(dim=1))  # fmt: skip # (B,)
        grad = torch.autograd.grad(outputs=sq_norm.sum(), inputs=x_prev)[0]  # fmt: skip # (B, C_x, H_x, W_x)

        alpha_star_p_t = self.a_star_p[str(idx)]
        if isinstance(alpha_star_p_t, torch.Tensor):
            alpha_star_p_t = alpha_star_p_t.to(grad.device)

        alpha_star_l_t = self.a_star_l[str(idx)]
        if isinstance(alpha_star_l_t, torch.Tensor):
            alpha_star_l_t = alpha_star_l_t.to(grad.device)

        return (
            -alpha_star_l_t / (2 * self.noiser.sigma**2) * grad
            + (alpha_star_p_t - 1.0) * score
        )


@register_conditioning_method(name="pgdm")
class PseudoInverseGuidance(ConditioningMethod):
    """
    Pi-GDM (Song et al., ICLR 2023). Instead of a hand-tuned fixed step size
    like DPS, the residual (y - A(x0hat)) is reweighted by the closed-form
    r_t^2 * (r_t^2 * A A^T + sigma_y^2 * I)^-1 before backpropagating through
    the operator, where r_t^2 = 1 - abar_t.

    The guidance vector is obtained with a single autograd call rather than
    an explicit operator.transpose: for a linear operator A and any fixed
    (detached) v, <v, A(x)> and <A^T v, x> are identical by definition of the
    adjoint, so differentiating <v.detach(), A(x0hat)> w.r.t. x_prev already
    gives (d(x0hat)/d(x_prev))^T A^T v via the chain rule. This sidesteps
    operator.transpose entirely, which matters here because it's a no-op
    stub (not the real adjoint) for the blur operators.

    Only implemented where A A^T has a simple, known form:
      - random_inpainting / box_inpainting: A = diag(mask), so A A^T is
        exactly diagonal (= mask, since mask is 0/1).
      - super_resolution: A A^T is only APPROXIMATED as (1/k^2) * I, where
        k^2 is the pixel-count downsampling ratio. This operator's Resizer
        uses an overlapping cubic antialiasing kernel rather than
        disjoint-block averaging, so A A^T is not actually a scalar multiple
        of the identity here -- treat super-resolution results from this
        method as approximate.
    """

    def __init__(self, operator, noiser, **kwargs):
        super().__init__(operator, noiser)

        if self.noiser.__name__ != "gaussian":
            raise NotImplementedError(
                "PseudoInverseGuidance assumes Gaussian measurement noise."
            )

        op_name = type(operator).__name__
        if op_name == "InpaintingOperator":
            self._aat_weight = self._aat_weight_inpainting
        elif op_name == "SuperResolutionOperator":
            self._aat_weight = self._aat_weight_super_resolution
        else:
            raise NotImplementedError(
                "PseudoInverseGuidance is only implemented for the "
                "random_inpainting / box_inpainting / super_resolution "
                f"operators (got operator class {op_name})."
            )

    def _aat_weight_inpainting(self, r_t2, x_0_hat, measurement, **kwargs):
        mask = kwargs.get("mask", None)
        assert mask is not None, "InpaintingOperator requires a `mask`."
        mask = mask.to(x_0_hat.device)
        return 1.0 / (r_t2 * mask + self.noiser.sigma**2)

    def _aat_weight_super_resolution(self, r_t2, x_0_hat, measurement, **kwargs):
        # Scalar approximation of A A^T's diagonal -- see class docstring.
        k2 = (x_0_hat.shape[-2] * x_0_hat.shape[-1]) / (
            measurement.shape[-2] * measurement.shape[-1]
        )
        return 1.0 / (r_t2 / k2 + self.noiser.sigma**2)

    def conditioning(self, x_prev, x_0_hat, measurement, **kwargs):
        gt2 = kwargs.get("gt2", None)
        assert gt2 is not None

        alpha_bar = kwargs.get("alpha_bar", None)
        assert alpha_bar is not None, (
            "PseudoInverseGuidance requires `alpha_bar` (passed by "
            "p_sample_loop / the calibration loops alongside `gt2`)."
        )

        r_t2 = 1.0 - alpha_bar
        weight = self._aat_weight(
            r_t2, x_0_hat=x_0_hat, measurement=measurement, **kwargs
        )

        Ax0hat = self.operator.forward(x_0_hat, **kwargs)
        # v is the (detached) target vector for the VJP trick described
        # above; it must not carry gradient back through x0hat itself.
        v = (r_t2 * weight * (measurement - Ax0hat)).detach()

        loss = torch.sum(v * Ax0hat)
        guidance = torch.autograd.grad(outputs=loss, inputs=x_prev)[0]

        return guidance


@register_conditioning_method(name="dcpgdm")
class DualCalibratedPseudoInverseGuidance(ConditioningMethod):
    """
    Pi-GDM (Song et al., ICLR 2023). Instead of a hand-tuned fixed step size
    like DPS, the residual (y - A(x0hat)) is reweighted by the closed-form
    r_t^2 * (r_t^2 * A A^T + sigma_y^2 * I)^-1 before backpropagating through
    the operator, where r_t^2 = 1 - abar_t.

    The guidance vector is obtained with a single autograd call rather than
    an explicit operator.transpose: for a linear operator A and any fixed
    (detached) v, <v, A(x)> and <A^T v, x> are identical by definition of the
    adjoint, so differentiating <v.detach(), A(x0hat)> w.r.t. x_prev already
    gives (d(x0hat)/d(x_prev))^T A^T v via the chain rule. This sidesteps
    operator.transpose entirely, which matters here because it's a no-op
    stub (not the real adjoint) for the blur operators.

    Only implemented where A A^T has a simple, known form:
      - random_inpainting / box_inpainting: A = diag(mask), so A A^T is
        exactly diagonal (= mask, since mask is 0/1).
      - super_resolution: A A^T is only APPROXIMATED as (1/k^2) * I, where
        k^2 is the pixel-count downsampling ratio. This operator's Resizer
        uses an overlapping cubic antialiasing kernel rather than
        disjoint-block averaging, so A A^T is not actually a scalar multiple
        of the identity here -- treat super-resolution results from this
        method as approximate.
    """

    def __init__(self, operator, noiser, **kwargs):
        super().__init__(operator, noiser)
        self.a_star_p = torch.load(kwargs.get("a_star_p", None))
        self.a_star_l = torch.load(kwargs.get("a_star_l", None))

        if self.noiser.__name__ != "gaussian":
            raise NotImplementedError(
                "PseudoInverseGuidance assumes Gaussian measurement noise."
            )

        op_name = type(operator).__name__
        if op_name == "InpaintingOperator":
            self._aat_weight = self._aat_weight_inpainting
        elif op_name == "SuperResolutionOperator":
            self._aat_weight = self._aat_weight_super_resolution
        else:
            raise NotImplementedError(
                "PseudoInverseGuidance is only implemented for the "
                "random_inpainting / box_inpainting / super_resolution "
                f"operators (got operator class {op_name})."
            )

    def _aat_weight_inpainting(self, r_t2, x_0_hat, measurement, **kwargs):
        mask = kwargs.get("mask", None)
        assert mask is not None, "InpaintingOperator requires a `mask`."
        mask = mask.to(x_0_hat.device)
        return 1.0 / (r_t2 * mask + self.noiser.sigma**2)

    def _aat_weight_super_resolution(self, r_t2, x_0_hat, measurement, **kwargs):
        # Scalar approximation of A A^T's diagonal -- see class docstring.
        k2 = (x_0_hat.shape[-2] * x_0_hat.shape[-1]) / (
            measurement.shape[-2] * measurement.shape[-1]
        )
        return 1.0 / (r_t2 / k2 + self.noiser.sigma**2)

    def conditioning(self, x_prev, x_0_hat, measurement, **kwargs):
        gt2 = kwargs.get("gt2", None)
        assert gt2 is not None

        alpha_bar = kwargs.get("alpha_bar", None)
        assert alpha_bar is not None, (
            "PseudoInverseGuidance requires `alpha_bar` (passed by "
            "p_sample_loop / the calibration loops alongside `gt2`)."
        )

        idx = kwargs.get("idx", None)
        assert idx != None

        score = kwargs.get("score", None)
        assert score is not None

        r_t2 = 1.0 - alpha_bar
        weight = self._aat_weight(
            r_t2, x_0_hat=x_0_hat, measurement=measurement, **kwargs
        )

        Ax0hat = self.operator.forward(x_0_hat, **kwargs)
        # v is the (detached) target vector for the VJP trick described
        # above; it must not carry gradient back through x0hat itself.
        v = (r_t2 * weight * (measurement - Ax0hat)).detach()

        loss = torch.sum(v * Ax0hat)
        guidance = torch.autograd.grad(outputs=loss, inputs=x_prev)[0]

        alpha_star_p_t = self.a_star_p[str(idx)]
        if isinstance(alpha_star_p_t, torch.Tensor):
            alpha_star_p_t = alpha_star_p_t.to(guidance.device)

        alpha_star_l_t = self.a_star_l[str(idx)]
        if isinstance(alpha_star_l_t, torch.Tensor):
            alpha_star_l_t = alpha_star_l_t.to(guidance.device)

        return alpha_star_l_t * guidance + (alpha_star_p_t - 1.0) * score


@register_conditioning_method(name="tmpd")
class TweedieMomentProjectedGuidance(ConditioningMethod):
    """
    TMPD (Boys et al., "Tweedie Moment Projected Diffusions for Inverse
    Problems"), deterministic row-sum variant.

    Second-order Tweedie identity relates the posterior covariance of
    p(x0|xt) to the Jacobian of the denoiser:
        Cov(x0|xt) = (1 - abar_t)/sqrt(abar_t) * d(x0hat)/d(x_prev)
    (this collapses to the isotropic (1 - abar_t)/abar_t * I when
    d(x0hat)/d(x_prev) is approximated as I/sqrt(abar_t) -- TMPD's point is
    to use the real, data-dependent Jacobian instead of that fixed
    approximation).

    The DxD Jacobian is never formed. Its diagonal is approximated by a
    single deterministic backward pass, J^T 1 (see _rowsum_diag_jacobian):
    J is symmetric for a VP denoiser, so column sums equal row sums, and no
    Rademacher-probe double-backward is needed.

    A^T v (mapping a y-space vector back to x-space) is also obtained
    without operator.transpose, via a second, independent adjoint probe on a
    dummy zero input (valid because every operator here is linear, so its
    Jacobian doesn't depend on the input).

    Only implemented for random_inpainting/box_inpainting/super_resolution,
    same as PseudoInverseGuidance and for the same reason: A A^T (here,
    A Cov A^T) needs a simple closed form -- exact for inpainting, a scalar-
    like approximation for super_resolution (see PseudoInverseGuidance's
    docstring for why the Resizer here isn't an exact box filter).
    """

    def __init__(self, operator, noiser, **kwargs):
        super().__init__(operator, noiser)
        self.scale = kwargs.get("scale", 1.0)
        self.min_cov = kwargs.get("min_cov", 1e-6)

        if self.noiser.__name__ != "gaussian":
            raise NotImplementedError(
                "TweedieMomentProjectedGuidance assumes Gaussian measurement noise."
            )

        op_name = type(operator).__name__
        if op_name == "InpaintingOperator":
            self._acov_diag = self._acov_diag_inpainting
        elif op_name == "SuperResolutionOperator":
            self._acov_diag = self._acov_diag_super_resolution
        else:
            raise NotImplementedError(
                "TweedieMomentProjectedGuidance is only implemented for the "
                "random_inpainting / box_inpainting / super_resolution "
                f"operators (got operator class {op_name})."
            )

    def _acov_diag_inpainting(self, cov_diag, x_0_hat, measurement, **kwargs):
        mask = kwargs.get("mask", None)
        assert mask is not None, "InpaintingOperator requires a `mask`."
        mask = mask.to(x_0_hat.device)
        return mask * cov_diag

    def _acov_diag_super_resolution(self, cov_diag, x_0_hat, measurement, **kwargs):
        k2 = (x_0_hat.shape[-2] * x_0_hat.shape[-1]) / (
            measurement.shape[-2] * measurement.shape[-1]
        )
        return self.operator.forward(cov_diag) / k2

    def _rowsum_diag_jacobian(self, x_0_hat, x_prev):
        """Deterministic row-sum approx to diag(d x0hat / d x_prev): J^T 1.
        (J is symmetric for a VP denoiser, so column sums == row sums.)
        One backward pass, no Rademacher noise, no double-backward."""
        return torch.autograd.grad(
            outputs=x_0_hat,
            inputs=x_prev,
            grad_outputs=torch.ones_like(x_0_hat),
            retain_graph=True,  # final guidance grad still needs the graph
        )[0]

    def _apply_adjoint(self, v, x_0_hat, **kwargs):
        """A^T v via a throwaway probe -- no operator.transpose needed."""
        w = torch.zeros_like(x_0_hat, requires_grad=True)
        Aw = self.operator.forward(w, **kwargs)
        loss = torch.sum(v.detach() * Aw)
        return torch.autograd.grad(outputs=loss, inputs=w)[0]

    def conditioning(self, x_prev, x_0_hat, measurement, **kwargs):
        gt2 = kwargs.get("gt2", None)
        assert gt2 is not None

        alpha_bar = kwargs.get("alpha_bar", None)
        assert alpha_bar is not None, (
            "TweedieMomentProjectedGuidance requires `alpha_bar` (passed by "
            "p_sample_loop / the calibration loops alongside `gt2`)."
        )

        jac_diag = self._rowsum_diag_jacobian(x_0_hat, x_prev)

        cov_diag = (1.0 - alpha_bar) / np.sqrt(alpha_bar) * jac_diag
        # The row-sum approximation can go negative even though the true
        # variance can't; clamp to keep it usable as a variance.
        cov_diag = cov_diag.clamp(min=self.min_cov)

        acov_diag = self._acov_diag(
            cov_diag, x_0_hat=x_0_hat, measurement=measurement, **kwargs
        )
        weight = 1.0 / (acov_diag + self.noiser.sigma**2)

        Ax0hat = self.operator.forward(x_0_hat, **kwargs)
        v = (weight * (measurement - Ax0hat)).detach()
        Atv = self._apply_adjoint(v, x_0_hat, **kwargs)

        target = Atv.detach()
        loss = torch.sum(target * x_0_hat)
        guidance = torch.autograd.grad(outputs=loss, inputs=x_prev)[0]

        return guidance


@register_conditioning_method(name="dctmpd")
class DualCalibratedTweedieMomentProjectedGuidance(ConditioningMethod):
    """
    TMPD (Boys et al., "Tweedie Moment Projected Diffusions for Inverse
    Problems"), deterministic row-sum variant.

    Second-order Tweedie identity relates the posterior covariance of
    p(x0|xt) to the Jacobian of the denoiser:
        Cov(x0|xt) = (1 - abar_t)/sqrt(abar_t) * d(x0hat)/d(x_prev)
    (this collapses to the isotropic (1 - abar_t)/abar_t * I when
    d(x0hat)/d(x_prev) is approximated as I/sqrt(abar_t) -- TMPD's point is
    to use the real, data-dependent Jacobian instead of that fixed
    approximation).

    The DxD Jacobian is never formed. Its diagonal is approximated by a
    single deterministic backward pass, J^T 1 (see _rowsum_diag_jacobian):
    J is symmetric for a VP denoiser, so column sums equal row sums, and no
    Rademacher-probe double-backward is needed.

    A^T v (mapping a y-space vector back to x-space) is also obtained
    without operator.transpose, via a second, independent adjoint probe on a
    dummy zero input (valid because every operator here is linear, so its
    Jacobian doesn't depend on the input).

    Only implemented for random_inpainting/box_inpainting/super_resolution,
    same as PseudoInverseGuidance and for the same reason: A A^T (here,
    A Cov A^T) needs a simple closed form -- exact for inpainting, a scalar-
    like approximation for super_resolution (see PseudoInverseGuidance's
    docstring for why the Resizer here isn't an exact box filter).
    """

    def __init__(self, operator, noiser, **kwargs):
        super().__init__(operator, noiser)
        self.scale = kwargs.get("scale", 1.0)
        self.min_cov = kwargs.get("min_cov", 1e-6)
        self.a_star_p = torch.load(kwargs.get("a_star_p", None))
        self.a_star_l = torch.load(kwargs.get("a_star_l", None))

        if self.noiser.__name__ != "gaussian":
            raise NotImplementedError(
                "TweedieMomentProjectedGuidance assumes Gaussian measurement noise."
            )

        op_name = type(operator).__name__
        if op_name == "InpaintingOperator":
            self._acov_diag = self._acov_diag_inpainting
        elif op_name == "SuperResolutionOperator":
            self._acov_diag = self._acov_diag_super_resolution
        else:
            raise NotImplementedError(
                "TweedieMomentProjectedGuidance is only implemented for the "
                "random_inpainting / box_inpainting / super_resolution "
                f"operators (got operator class {op_name})."
            )

    def _acov_diag_inpainting(self, cov_diag, x_0_hat, measurement, **kwargs):
        mask = kwargs.get("mask", None)
        assert mask is not None, "InpaintingOperator requires a `mask`."
        mask = mask.to(x_0_hat.device)
        # A = diag(mask), so (A Cov A^T)_diag = mask^2 * cov_diag = mask * cov_diag.
        return mask * cov_diag

    def _acov_diag_super_resolution(self, cov_diag, x_0_hat, measurement, **kwargs):
        k2 = (x_0_hat.shape[-2] * x_0_hat.shape[-1]) / (
            measurement.shape[-2] * measurement.shape[-1]
        )
        return self.operator.forward(cov_diag) / k2

    def _rowsum_diag_jacobian(self, x_0_hat, x_prev):
        """Deterministic row-sum approx to diag(d x0hat / d x_prev): J^T 1.
        (J is symmetric for a VP denoiser, so column sums == row sums.)
        One backward pass, no Rademacher noise, no double-backward."""
        return torch.autograd.grad(
            outputs=x_0_hat,
            inputs=x_prev,
            grad_outputs=torch.ones_like(x_0_hat),
            retain_graph=True,  # final guidance grad still needs the graph
        )[0]

    def _apply_adjoint(self, v, x_0_hat, **kwargs):
        """A^T v via a throwaway probe -- no operator.transpose needed."""
        w = torch.zeros_like(x_0_hat, requires_grad=True)
        Aw = self.operator.forward(w, **kwargs)
        loss = torch.sum(v.detach() * Aw)
        return torch.autograd.grad(outputs=loss, inputs=w)[0]

    def conditioning(self, x_prev, x_0_hat, measurement, **kwargs):
        gt2 = kwargs.get("gt2", None)
        assert gt2 is not None

        alpha_bar = kwargs.get("alpha_bar", None)
        assert alpha_bar is not None, (
            "TweedieMomentProjectedGuidance requires `alpha_bar` (passed by "
            "p_sample_loop / the calibration loops alongside `gt2`)."
        )

        idx = kwargs.get("idx", None)
        assert idx != None

        score = kwargs.get("score", None)
        assert score is not None

        jac_diag = self._rowsum_diag_jacobian(x_0_hat, x_prev)
        cov_diag = (1.0 - alpha_bar) / np.sqrt(alpha_bar) * jac_diag
        # The row-sum approximation can go negative even though the true
        # variance can't; clamp to keep it usable as a variance.
        cov_diag = cov_diag.clamp(min=self.min_cov)

        acov_diag = self._acov_diag(
            cov_diag, x_0_hat=x_0_hat, measurement=measurement, **kwargs
        )
        weight = 1.0 / (acov_diag + self.noiser.sigma**2)

        Ax0hat = self.operator.forward(x_0_hat, **kwargs)
        v = (weight * (measurement - Ax0hat)).detach()
        Atv = self._apply_adjoint(v, x_0_hat, **kwargs)

        target = Atv.detach()
        loss = torch.sum(target * x_0_hat)
        guidance = torch.autograd.grad(outputs=loss, inputs=x_prev)[0]

        alpha_star_p_t = self.a_star_p[str(idx)]
        if isinstance(alpha_star_p_t, torch.Tensor):
            alpha_star_p_t = alpha_star_p_t.to(guidance.device)

        alpha_star_l_t = self.a_star_l[str(idx)]
        if isinstance(alpha_star_l_t, torch.Tensor):
            alpha_star_l_t = alpha_star_l_t.to(guidance.device)

        return alpha_star_l_t * self.scale * guidance + (alpha_star_p_t - 1.0) * score
