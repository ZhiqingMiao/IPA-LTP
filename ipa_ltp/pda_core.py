from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


MODEL_NAMES = ["CV", "CA", "CT+", "CT-", "Singer"]


ASSOCIATION_MODE_ALIASES = {
    "kernel": "kernel_pda",
    "kernel_pda": "kernel_pda",
    "gate_normalized_kernel": "kernel_pda",
    "gate_normalized_kernel_pda": "kernel_pda",
    "standard": "standard_pda",
    "standard_pda": "standard_pda",
    "gaussian": "standard_pda",
    "gaussian_pdf": "standard_pda",
}


def normalize_association_mode(mode: str | None) -> str:
    key = str(mode or "kernel_pda").strip().lower().replace("-", "_")
    if key not in ASSOCIATION_MODE_ALIASES:
        choices = ", ".join(sorted(set(ASSOCIATION_MODE_ALIASES.values())))
        raise ValueError(f"Unsupported association_mode={mode!r}; expected one of {choices}")
    return ASSOCIATION_MODE_ALIASES[key]


def symmetrize(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) * 0.5


def constant_turn_matrix(dt: float, omega: float) -> np.ndarray:
    if abs(omega) < 1e-12:
        return np.array(
            [
                [1, 0, dt, 0, 0, 0],
                [0, 1, 0, dt, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ],
            dtype=np.float64,
        )
    s = math.sin(omega * dt)
    c = math.cos(omega * dt)
    return np.array(
        [
            [1, 0, s / omega, (c - 1) / omega, 0, 0],
            [0, 1, (1 - c) / omega, s / omega, 0, 0],
            [0, 0, c, -s, 0, 0],
            [0, 0, s, c, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )


def build_models(dt: float, omega_deg: float, singer_beta: float) -> list[tuple[str, np.ndarray]]:
    omega = math.radians(float(omega_deg))
    beta = float(singer_beta)
    cv = np.array(
        [
            [1, 0, dt, 0, 0, 0],
            [0, 1, 0, dt, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    ca = np.array(
        [
            [1, 0, dt, 0, 0.5 * dt * dt, 0],
            [0, 1, 0, dt, 0, 0.5 * dt * dt],
            [0, 0, 1, 0, dt, 0],
            [0, 0, 0, 1, 0, dt],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ],
        dtype=np.float64,
    )
    a1 = (beta * dt - 1.0 + math.exp(-beta * dt)) / (beta * beta)
    a2 = (1.0 - math.exp(-beta * dt)) / beta
    a3 = math.exp(-beta * dt)
    singer = np.array(
        [
            [1, 0, dt, 0, a1, 0],
            [0, 1, 0, dt, 0, a1],
            [0, 0, 1, 0, a2, 0],
            [0, 0, 0, 1, 0, a2],
            [0, 0, 0, 0, a3, 0],
            [0, 0, 0, 0, 0, a3],
        ],
        dtype=np.float64,
    )
    return [
        ("CV", cv),
        ("CA", ca),
        ("CT+", constant_turn_matrix(dt, omega)),
        ("CT-", constant_turn_matrix(dt, -omega)),
        ("Singer", singer),
    ]


def sticky_transition(model_count: int, self_prob: float) -> np.ndarray:
    if model_count <= 1:
        return np.ones((1, 1), dtype=np.float64)
    off = (1.0 - float(self_prob)) / float(model_count - 1)
    mat = np.full((model_count, model_count), off, dtype=np.float64)
    np.fill_diagonal(mat, float(self_prob))
    return mat


def gaussian_pdf_2d(innovation: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    covariance = symmetrize(covariance)
    det = max(float(np.linalg.det(covariance)), np.finfo(float).tiny)
    inv = np.linalg.pinv(covariance)
    quad = np.einsum("ni,ij,nj->n", innovation, inv, innovation)
    return np.exp(-0.5 * quad) / (2.0 * math.pi * math.sqrt(det))


def gaussian_kernel_2d(innovation: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    covariance = symmetrize(covariance)
    inv = np.linalg.pinv(covariance)
    quad = np.einsum("ni,ij,nj->n", innovation, inv, innovation)
    return np.exp(-0.5 * quad)


def logsumexp(values: np.ndarray) -> float:
    vmax = float(np.max(values))
    return vmax + math.log(float(np.sum(np.exp(values - vmax))))


@dataclass
class PDAStepInfo:
    selected_index: int
    valid_indices: np.ndarray
    gate_center: np.ndarray
    imm_center: np.ndarray
    betas: np.ndarray
    target_in_gate: bool


class IMMPDATrack:
    def __init__(self, config: dict, area_half_m: float, measurement_sigma_m: float):
        self.cfg = dict(config)
        self.dt = float(self.cfg["dt"])
        self.pred_len = int(self.cfg["pred_len"])
        self.h = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=np.float64)
        self.r = np.diag([float(measurement_sigma_m) ** 2, float(measurement_sigma_m) ** 2]).astype(np.float64)
        q_std = np.array(
            [
                self.cfg["q_position_std"],
                self.cfg["q_position_std"],
                self.cfg["q_velocity_std"],
                self.cfg["q_velocity_std"],
                self.cfg["q_acceleration_std"],
                self.cfg["q_acceleration_std"],
            ],
            dtype=np.float64,
        )
        self.q = np.diag(q_std * q_std)
        self.models = build_models(self.dt, self.cfg["omega_deg"], self.cfg["singer_beta"])
        self.model_count = len(self.models)
        self.transition = sticky_transition(self.model_count, self.cfg["transition_self_prob"])
        self.pd = float(self.cfg["pd"])
        self.pg = float(self.cfg["pg"])
        self.gate_chi2 = float(self.cfg["gate_chi2"])
        self.association_mode = normalize_association_mode(self.cfg.get("association_mode", "kernel_pda"))
        expected_clutter = float(self.cfg.get("expected_clutter_per_frame", 1.0))
        surveillance_area = (2.0 * float(area_half_m)) ** 2
        self.clutter_density = expected_clutter / max(surveillance_area, 1.0)
        self.x_models: np.ndarray | None = None
        self.p_models: np.ndarray | None = None
        self.mu: np.ndarray | None = None

    def init_from_target_measurements(self, z0: np.ndarray, z1: np.ndarray | None = None) -> None:
        z0 = np.asarray(z0, dtype=np.float64)
        if z1 is None:
            velocity = np.zeros(2, dtype=np.float64)
        else:
            velocity = (np.asarray(z1, dtype=np.float64) - z0) / self.dt
        x0 = np.array([z0[0], z0[1], velocity[0], velocity[1], 0.0, 0.0], dtype=np.float64)
        p0 = np.diag(
            [
                self.cfg["initial_position_std"] ** 2,
                self.cfg["initial_position_std"] ** 2,
                self.cfg["initial_velocity_std"] ** 2,
                self.cfg["initial_velocity_std"] ** 2,
                self.cfg["initial_acceleration_std"] ** 2,
                self.cfg["initial_acceleration_std"] ** 2,
            ]
        )
        self.x_models = np.repeat(x0[:, None], self.model_count, axis=1)
        self.p_models = np.repeat(p0[:, :, None], self.model_count, axis=2)
        self.mu = np.ones(self.model_count, dtype=np.float64) / self.model_count

    def init_from_state(self, state: np.ndarray) -> None:
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        if state.shape[0] < 6:
            raise ValueError(f"Expected 6D initial state, got {state.shape}")
        p0 = np.diag(
            [
                self.cfg["initial_position_std"] ** 2,
                self.cfg["initial_position_std"] ** 2,
                self.cfg["initial_velocity_std"] ** 2,
                self.cfg["initial_velocity_std"] ** 2,
                self.cfg["initial_acceleration_std"] ** 2,
                self.cfg["initial_acceleration_std"] ** 2,
            ]
        )
        self.x_models = np.repeat(state[:6, None], self.model_count, axis=1)
        self.p_models = np.repeat(p0[:, :, None], self.model_count, axis=2)
        self.mu = np.ones(self.model_count, dtype=np.float64) / self.model_count

    def combined_state(self) -> np.ndarray:
        if self.x_models is None or self.mu is None:
            raise RuntimeError("Track is not initialized")
        return self.x_models @ self.mu

    def peek_measurement_prediction(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the next-step IMM measurement prediction without mutating state."""
        x_pred, p_pred, cbar = self._predict_models()
        mu_pred = cbar / np.sum(cbar)
        x_comb_pred = self._combined_from(x_pred, mu_pred)
        p_comb_pred = self._combined_cov_from(x_pred, p_pred, mu_pred)
        meas_cov = symmetrize(self.h @ p_comb_pred @ self.h.T)
        innov_cov = symmetrize(meas_cov + self.r)
        return (self.h @ x_comb_pred).astype(np.float64), meas_cov, innov_cov

    def _mix(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.x_models is not None and self.p_models is not None and self.mu is not None
        cbar = self.transition.T @ self.mu
        cbar = np.maximum(cbar, np.finfo(float).tiny)
        x_mixed = np.zeros_like(self.x_models)
        p_mixed = np.zeros_like(self.p_models)
        for j in range(self.model_count):
            weights = self.transition[:, j] * self.mu / cbar[j]
            xj = self.x_models @ weights
            pj = np.zeros((6, 6), dtype=np.float64)
            for i in range(self.model_count):
                dx = (self.x_models[:, i] - xj).reshape(-1, 1)
                pj += weights[i] * (self.p_models[:, :, i] + dx @ dx.T)
            x_mixed[:, j] = xj
            p_mixed[:, :, j] = symmetrize(pj)
        return x_mixed, p_mixed, cbar

    def _predict_models(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_mixed, p_mixed, cbar = self._mix()
        x_pred = np.zeros_like(x_mixed)
        p_pred = np.zeros_like(p_mixed)
        for j, (_, f) in enumerate(self.models):
            x_pred[:, j] = f @ x_mixed[:, j]
            p_pred[:, :, j] = symmetrize(f @ p_mixed[:, :, j] @ f.T + self.q)
        return x_pred, p_pred, cbar

    def _combined_from(self, x_models: np.ndarray, mu: np.ndarray) -> np.ndarray:
        return x_models @ mu

    def _combined_cov_from(self, x_models: np.ndarray, p_models: np.ndarray, mu: np.ndarray) -> np.ndarray:
        x = self._combined_from(x_models, mu)
        p = np.zeros((6, 6), dtype=np.float64)
        for j in range(self.model_count):
            dx = (x_models[:, j] - x).reshape(-1, 1)
            p += mu[j] * (p_models[:, :, j] + dx @ dx.T)
        return symmetrize(p)

    def _standard_pda_scores(self, innovation: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, float]:
        """Return standard PDA likelihood ratios and the null-event weight.

        For validated measurements, the association weight is proportional to
        `P_D * N(z; z_hat, S) / lambda_c`, where `lambda_c` is the Poisson
        clutter spatial density. The missed-detection/out-of-gate hypothesis is
        weighted by `1 - P_D P_G`.
        """
        lambda_c = max(float(self.clutter_density), np.finfo(float).tiny)
        ratios = self.pd * gaussian_pdf_2d(innovation, covariance) / lambda_c
        null_weight = max(1.0 - self.pd * self.pg, np.finfo(float).tiny)
        return ratios.astype(np.float64), float(null_weight)

    def _gate_and_betas(
        self,
        z_frame: np.ndarray,
        center: np.ndarray,
        covariance: np.ndarray,
        target_index: int | None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        if z_frame.size == 0:
            return np.zeros(0, dtype=np.int64), np.array([1.0], dtype=np.float64), False
        s = symmetrize(covariance + self.r)
        inv_s = np.linalg.pinv(s)
        dz = z_frame - center[None, :]
        maha = np.einsum("ni,ij,nj->n", dz, inv_s, dz)
        valid_mask = maha <= self.gate_chi2
        max_gate_radius = float(self.cfg.get("max_gate_radius_m", 0.0))
        if max_gate_radius > 0.0:
            euclid = np.linalg.norm(dz, axis=1)
            valid_mask &= euclid <= max_gate_radius
        valid = np.flatnonzero(valid_mask)
        target_in_gate = bool(target_index is not None and int(target_index) in set(valid.tolist()))
        if valid.size == 0:
            return valid, np.array([1.0], dtype=np.float64), target_in_gate
        innovation = z_frame[valid] - center[None, :]
        if self.association_mode == "standard_pda":
            like, beta0 = self._standard_pda_scores(innovation, s)
        else:
            # Kernel-PDA uses unnormalized Gaussian kernels for measurement
            # hypotheses, normalized within the validation gate.
            like = gaussian_kernel_2d(innovation, s)
            gate_volume = math.pi * self.gate_chi2 * math.sqrt(max(float(np.linalg.det(s)), np.finfo(float).tiny))
            beta0 = self.clutter_density * gate_volume * max(1.0 - self.pd * self.pg, 1e-6) / max(self.pd, 1e-6)
        denom = beta0 + float(np.sum(like))
        if denom <= 0.0 or not np.isfinite(denom):
            betas = np.zeros(valid.size + 1, dtype=np.float64)
            betas[0] = 1.0
        else:
            betas = np.concatenate([[beta0 / denom], like / denom])
        return valid, betas, target_in_gate

    def _pda_update_one(
        self,
        x_pred: np.ndarray,
        p_pred: np.ndarray,
        z_valid: np.ndarray,
        betas: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if z_valid.size == 0 or betas.size <= 1 or betas[0] >= 1.0 - 1e-12:
            return x_pred, p_pred
        z_pred = self.h @ x_pred
        s = symmetrize(self.h @ p_pred @ self.h.T + self.r)
        k_gain = np.linalg.solve(s.T, (p_pred @ self.h.T).T).T
        innovations = z_valid - z_pred[None, :]
        beta_meas = betas[1:]
        innov_bar = beta_meas @ innovations
        x_upd = x_pred + k_gain @ innov_bar
        pc = p_pred - k_gain @ s @ k_gain.T
        spread = np.zeros((2, 2), dtype=np.float64)
        for beta, innov in zip(beta_meas, innovations):
            spread += beta * np.outer(innov, innov)
        spread -= np.outer(innov_bar, innov_bar)
        p_upd = betas[0] * p_pred + (1.0 - betas[0]) * pc + k_gain @ spread @ k_gain.T
        return x_upd, symmetrize(p_upd)

    def step(
        self,
        z_frame: np.ndarray,
        target_index: int | None = None,
        gate_center_override: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, PDAStepInfo]:
        z_frame = np.asarray(z_frame, dtype=np.float64)
        x_pred, p_pred, cbar = self._predict_models()
        mu_pred = cbar / np.sum(cbar)
        x_comb_pred = self._combined_from(x_pred, mu_pred)
        p_comb_pred = self._combined_cov_from(x_pred, p_pred, mu_pred)
        imm_center = self.h @ x_comb_pred
        gate_center = imm_center if gate_center_override is None else np.asarray(gate_center_override, dtype=np.float64)
        valid, betas, target_in_gate = self._gate_and_betas(
            z_frame,
            gate_center,
            self.h @ p_comb_pred @ self.h.T,
            target_index,
        )

        x_next = np.zeros_like(x_pred)
        p_next = np.zeros_like(p_pred)
        log_likelihood = np.zeros(self.model_count, dtype=np.float64)
        z_valid = z_frame[valid] if valid.size else np.zeros((0, 2), dtype=np.float64)
        for j in range(self.model_count):
            x_next[:, j], p_next[:, :, j] = self._pda_update_one(x_pred[:, j], p_pred[:, :, j], z_valid, betas)
            if valid.size:
                s_j = symmetrize(self.h @ p_pred[:, :, j] @ self.h.T + self.r)
                z_pred_j = self.h @ x_pred[:, j]
                innovation_j = z_valid - z_pred_j[None, :]
                if self.association_mode == "standard_pda":
                    like_j, beta0_j = self._standard_pda_scores(innovation_j, s_j)
                    assoc_likelihood = beta0_j + float(np.sum(like_j))
                else:
                    like_j = gaussian_kernel_2d(innovation_j, s_j)
                    assoc_likelihood = float(np.sum(like_j)) + betas[0]
                log_likelihood[j] = math.log(max(assoc_likelihood, np.finfo(float).tiny))
            else:
                log_likelihood[j] = 0.0
        log_weight = np.log(np.maximum(cbar, np.finfo(float).tiny)) + log_likelihood
        mu_next = np.exp(log_weight - logsumexp(log_weight))
        mu_next = mu_next / np.sum(mu_next)
        self.x_models = x_next
        self.p_models = p_next
        self.mu = mu_next

        selected_index = -1
        if valid.size and betas.size > 1:
            selected_index = int(valid[int(np.argmax(betas[1:]))])
        estimate = self.combined_state()[:2]
        pred = self.predict_horizon()
        info = PDAStepInfo(
            selected_index=selected_index,
            valid_indices=valid.astype(np.int64),
            gate_center=gate_center.astype(np.float64),
            imm_center=imm_center.astype(np.float64),
            betas=betas.astype(np.float64),
            target_in_gate=target_in_gate,
        )
        return estimate, pred, info

    def predict_horizon(self) -> np.ndarray:
        assert self.x_models is not None and self.p_models is not None and self.mu is not None
        x_models = self.x_models.copy()
        p_models = self.p_models.copy()
        mu = self.mu.copy()
        pred = np.zeros((self.pred_len, 2), dtype=np.float64)
        for k in range(self.pred_len):
            cbar = self.transition.T @ mu
            cbar = np.maximum(cbar, np.finfo(float).tiny)
            x_mixed = np.zeros_like(x_models)
            p_mixed = np.zeros_like(p_models)
            for j in range(self.model_count):
                weights = self.transition[:, j] * mu / cbar[j]
                xj = x_models @ weights
                pj = np.zeros((6, 6), dtype=np.float64)
                for i in range(self.model_count):
                    dx = (x_models[:, i] - xj).reshape(-1, 1)
                    pj += weights[i] * (p_models[:, :, i] + dx @ dx.T)
                x_mixed[:, j] = xj
                p_mixed[:, :, j] = symmetrize(pj)
            for j, (_, f) in enumerate(self.models):
                x_models[:, j] = f @ x_mixed[:, j]
                p_models[:, :, j] = symmetrize(f @ p_mixed[:, :, j] @ f.T + self.q)
            mu = cbar / np.sum(cbar)
            pred[k] = (x_models @ mu)[:2]
        return pred
