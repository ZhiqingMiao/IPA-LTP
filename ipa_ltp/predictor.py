from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def find_project_root() -> Path:
    return Path(__file__).resolve().parent / "network"


class InformerPredictor:
    def __init__(self, config: dict, seq_len: int, pred_len: int, position_scale: float):
        self.config = dict(config)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.position_scale = float(position_scale)
        root = find_project_root()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from models.model import Informer  # noqa: WPS433

        use_gpu = bool(self.config.get("use_gpu", True))
        self.device = torch.device("cuda:0" if use_gpu and torch.cuda.is_available() else "cpu")
        self.model = Informer(
            int(self.config.get("enc_in", 2)),
            int(self.config.get("dec_in", 2)),
            int(self.config.get("c_out", 2)),
            self.seq_len,
            self.seq_len,
            self.pred_len,
            int(self.config.get("factor", 5)),
            int(self.config.get("d_model", 512)),
            int(self.config.get("n_heads", 8)),
            int(self.config.get("e_layers", 2)),
            int(self.config.get("d_layers", 1)),
            int(self.config.get("d_ff", 2048)),
            float(self.config.get("dropout", 0.05)),
            str(self.config.get("attn", "prob")),
            str(self.config.get("embed", "timeF")),
            str(self.config.get("freq", "h")),
            str(self.config.get("activation", "gelu")),
            False,
            bool(self.config.get("distil", True)),
            bool(self.config.get("mix", True)),
            self.device,
        ).float().to(self.device)

        checkpoint = Path(self.config["checkpoint_path"])
        if not checkpoint.is_absolute():
            checkpoint = root / checkpoint
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        state = torch.load(str(checkpoint), map_location=self.device, weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {str(k).removeprefix("module."): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.checkpoint = checkpoint

    @torch.no_grad()
    def predict_norm(self, deltas_norm: np.ndarray) -> np.ndarray:
        deltas_norm = np.asarray(deltas_norm, dtype=np.float32)
        if deltas_norm.ndim == 2:
            deltas_norm = deltas_norm[None, :, :]
        if deltas_norm.shape[1:] != (self.seq_len, 2):
            raise ValueError(f"Expected [B,{self.seq_len},2], got {deltas_norm.shape}")
        dec_padding = np.zeros((deltas_norm.shape[0], self.pred_len, 2), dtype=np.float32)
        dec = np.concatenate([deltas_norm, dec_padding], axis=1)
        x = torch.from_numpy(deltas_norm).to(self.device)
        y = torch.from_numpy(dec).to(self.device)
        out = self.model(x, y)
        return out.detach().cpu().numpy().astype(np.float64)

    def decode(self, out_norm: np.ndarray, prev_measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = np.asarray(out_norm, dtype=np.float64)
        if out.ndim == 3:
            if out.shape[0] != 1:
                raise ValueError("decode() expects a single output; use decode_batch() for batches")
            out = out[0]
        out_phys = out * self.position_scale
        current = np.asarray(prev_measurement, dtype=np.float64) + out_phys[self.seq_len - 1, :2]
        future = np.zeros((self.pred_len, 2), dtype=np.float64)
        cursor = current.copy()
        for k in range(self.pred_len):
            cursor = cursor + out_phys[self.seq_len + k, :2]
            future[k] = cursor
        return current, future


def make_args(**kwargs) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)
