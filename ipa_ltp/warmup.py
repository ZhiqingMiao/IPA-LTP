"""Known-source noisy observations: no gating or association uncertainty."""
from types import SimpleNamespace
import numpy as np
from scipy.special import logsumexp


def confirmed_step(f, measurements):
    z = np.asarray(measurements, dtype=float)
    if z.shape != (1, 2) or not np.isfinite(z).all():
        raise ValueError('Confirmed warmup requires exactly one finite measurement')
    xp, pp, prior = f._predict_models()
    center = f.h @ (xp @ (prior / prior.sum()))
    xn, pn = np.empty_like(xp), np.empty_like(pp)
    log_l = np.empty(f.model_count)
    for j in range(f.model_count):
        s = f.h @ pp[:, :, j] @ f.h.T + f.r
        residual = z[0] - f.h @ xp[:, j]
        sign, logdet = np.linalg.slogdet(s)
        assert sign > 0
        log_l[j] = -.5 * (2*np.log(2*np.pi) + logdet + residual @ np.linalg.solve(s, residual))
        xn[:, j], pn[:, :, j] = f._pda_update_one(xp[:, j], pp[:, :, j], z, np.array([0., 1.]))
    joint = np.log(np.maximum(prior, np.finfo(float).tiny)) + log_l
    f.x_models, f.p_models, f.mu = xn, pn, np.exp(joint-logsumexp(joint))
    info = SimpleNamespace(selected_index=0, valid_indices=np.array([0]),
        gate_center=center, imm_center=center, betas=np.array([0., 1.]),
        target_in_gate=False)  # No gate is applied during confirmed warmup.
    return f.combined_state()[:2], f.predict_horizon(), info
