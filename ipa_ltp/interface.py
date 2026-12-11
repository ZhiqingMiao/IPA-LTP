import numpy as np
from .pda_core import IMMPDATrack
def select_measurement_or_prediction(z_frame: np.ndarray, info_selected: int, fallback: np.ndarray) -> np.ndarray:
    if info_selected >= 0 and info_selected < z_frame.shape[0]:
        return z_frame[info_selected].astype(np.float64)
    return np.asarray(fallback, dtype=np.float64)

def compute_gate_center(
    config: dict,
    filt: IMMPDATrack,
    prior_next: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine the IMM predicted measurement center with the learned one-step prior."""
    mode = config["imm_pda"].get("gate_center_mode", "imm_predict")
    if mode != "imm_predict":
        raise ValueError("IPA-LTP uses the IMM predicted measurement center")
    alpha_gate = float(config["imm_pda"].get("alpha_gate", 0.5))
    reference, _, innov_cov = filt.peek_measurement_prediction()
    reference = reference.astype(np.float64)
    prior = np.asarray(prior_next, dtype=np.float64)
    gate_center = alpha_gate * reference + (1.0 - alpha_gate) * prior
    return gate_center, reference, innov_cov
def soft_measurement_or_fallback(
    z_frame: np.ndarray,
    info,
    fallback: np.ndarray,
    min_mass: float,
) -> tuple[np.ndarray, float, float]:
    """Return conditional PDA mean over measurement-origin hypotheses.

    Betas include beta0 as the first element. The correct point estimate over
    measurement-origin candidates is therefore sum beta_i z_i / (1 - beta0).
    """
    valid = np.asarray(info.valid_indices, dtype=np.int64)
    betas = np.asarray(info.betas, dtype=np.float64)
    hard = select_measurement_or_prediction(z_frame, int(info.selected_index), fallback)
    if valid.size == 0 or betas.size != valid.size + 1:
        return np.asarray(fallback, dtype=np.float64), 0.0, float(np.linalg.norm(np.asarray(fallback) - hard))
    mass = float(np.sum(betas[1:]))
    if mass <= min_mass or not np.isfinite(mass):
        return np.asarray(fallback, dtype=np.float64), mass, float(np.linalg.norm(np.asarray(fallback) - hard))
    weights = betas[1:] / mass
    soft = weights @ z_frame[valid].astype(np.float64)
    return soft.astype(np.float64), mass, float(np.linalg.norm(soft - hard))
