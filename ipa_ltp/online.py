"""Confirmed-track IPA-LTP with fixed conditional soft input."""
import numpy as np
import torch
from .pda_core import IMMPDATrack
from .interface import compute_gate_center, soft_measurement_or_fallback
from .warmup import confirmed_step
from .streams import seed


class Online:
    def __init__(self, parameters, z01, predictor, stream):
        self.p, self.predictor, self.stream = parameters, predictor, stream
        cfg = dict(parameters['imm_pda'], dt=6., pred_len=5)
        self.f = IMMPDATrack(cfg, parameters['area_half_m'], parameters['measurement_sigma_m'])
        z0, z1 = np.asarray(z01, dtype=float)
        self.f.init_from_target_measurements(z1, 2*z1-z0)
        self.history = [z0.copy(), z1.copy()]
        self.prior = None

    @torch.inference_mode()
    def step(self, candidates, k):
        warm = k <= 30
        self.f.pd = 1. if warm else self.p['imm_pda']['pd']
        self.f.clutter_density = 1e-20 if warm else self.p['density_per_m2']
        gate = None
        if self.prior is not None:
            gate, _, _ = compute_gate_center(self.p, self.f, self.prior)
        if warm:
            current, future, info = confirmed_step(self.f, candidates)
            feed = candidates[0].astype(np.float64)
        else:
            current, future, info = self.f.step(candidates, None, gate)
            feed, _, _ = soft_measurement_or_fallback(candidates, info, current, 1e-6)
        self.history.append(feed.copy())
        if k >= 30:
            torch.manual_seed(seed(20261021, 'inference', *self.stream, int(k)))
            out = self.predictor.predict_norm(np.diff(np.array(self.history[-31:]), axis=0)[None]/2700.)
            current, future = self.predictor.decode(out, self.history[-2])
            self.prior = future[0].copy()
        return np.vstack([current, future]), feed


def run_track(parameters, frames, z01, predictor, stream):
    obj = Online(parameters, z01, predictor, stream)
    n = len(frames)
    pred = np.full((n, 6, 2), np.nan)
    feed = np.full((n, 2), np.nan)
    pred[:2, 0] = z01
    pred[1, 1:] = obj.f.predict_horizon()
    feed[:2] = z01
    for k in range(2, n):
        pred[k], feed[k] = obj.step(frames[k], k)
    if not np.isfinite(pred[31:n-5]).all():
        raise RuntimeError('Nonfinite evaluated prediction; do not omit this run')
    return pred, feed
