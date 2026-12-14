"""Combined Actuarial Neural Network (CANN) with a GLM log-odds offset."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.actuarial.math_router import logit_to_prob, safe_exposure_array
from src.features.lapse_features import FeatureSpec, MODEL_FEATURE_COLUMNS
from src.models.glm_model import DynamicLapseGLM


class _ResidualMLP(nn.Module):
    """Feed-forward network predicting a log-odds residual over a GLM baseline."""

    def __init__(self, in_features: int, hidden_dims: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = in_features
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = dim
        out_layer = nn.Linear(prev_dim, 1)
        nn.init.zeros_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, base_log_odds: torch.Tensor) -> torch.Tensor:
        residual = self.net(x).squeeze(-1)
        return base_log_odds + residual


@dataclass
class DynamicLapseCANN:
    """CANN model combining DynamicLapseGLM log-odds with a residual PyTorch network."""

    glm_model: DynamicLapseGLM
    feature_cols: list[str] = field(default_factory=lambda: list(MODEL_FEATURE_COLUMNS))
    hidden_dims: tuple[int, ...] = (64, 32)
    dropout: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 1024
    max_epochs: int = 50
    patience: int = 8
    random_state: int = 42
    device: str = "cpu"
    network: _ResidualMLP | None = field(default=None, init=False)
    feature_means_: np.ndarray | None = field(default=None, init=False)
    feature_stds_: np.ndarray | None = field(default=None, init=False)

    def _configure_threads(self) -> None:
        """Keep CPU thread count at 1 to prevent OpenMP contention on macOS."""
        if self.device == "cpu":
            torch.set_num_threads(1)

    @classmethod
    def from_feature_spec(
        cls,
        glm_model: DynamicLapseGLM,
        spec: FeatureSpec,
        **kwargs: object,
    ) -> "DynamicLapseCANN":
        """Instantiate CANN using feature columns from a FeatureSpec."""
        return cls(
            glm_model=glm_model,
            feature_cols=list(spec.feature_cols),
            **kwargs,  # type: ignore[arg-type]
        )

    def _extract_raw_features(self, df: pd.DataFrame) -> np.ndarray:
        missing = set(self.feature_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required feature columns for CANN: {sorted(missing)}")
        return df[self.feature_cols].to_numpy(dtype=np.float64)

    def _standardize_features(self, x_raw: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            means = np.nanmean(x_raw, axis=0)
            stds = np.nanstd(x_raw, axis=0)
            stds = np.where(stds < 1e-8, 1.0, stds)
            self.feature_means_ = means
            self.feature_stds_ = stds
        elif self.feature_means_ is None or self.feature_stds_ is None:
            raise RuntimeError("DynamicLapseCANN must be fitted before transforming features.")

        x_clean = np.where(np.isnan(x_raw), self.feature_means_, x_raw)
        scaled = (x_clean - self.feature_means_) / self.feature_stds_
        return np.clip(scaled, -10.0, 10.0).astype(np.float32)

    def _exposure_weighted_bce(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        total_weight = torch.clamp(weights.sum(), min=1e-8)
        return (bce * weights).sum() / total_weight

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "lapse_indicator",
        exposure_col: str = "exposure",
        val_df: pd.DataFrame | None = None,
    ) -> "DynamicLapseCANN":
        """Fit the residual neural network on top of the fitted glm_model."""
        if df.empty:
            raise ValueError("Training DataFrame is empty.")
        if self.glm_model.model is None:
            raise RuntimeError("glm_model must be fitted before fitting DynamicLapseCANN.")
        if target_col not in df.columns or exposure_col not in df.columns:
            raise ValueError(f"DataFrame must contain '{target_col}' and '{exposure_col}'.")

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        x_train = self._standardize_features(self._extract_raw_features(df), fit=True)
        base_train = self.glm_model.predict_log_odds(df).astype(np.float32)
        y_train = np.clip(df[target_col].to_numpy(dtype=np.float32), 0.0, 1.0)
        w_train = safe_exposure_array(df[exposure_col]).astype(np.float32)

        dataset = TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(base_train),
            torch.from_numpy(y_train),
            torch.from_numpy(w_train),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        has_val = val_df is not None and not val_df.empty
        if has_val:
            x_val = torch.from_numpy(
                self._standardize_features(self._extract_raw_features(val_df), fit=False)
            ).to(self.device)
            base_val = torch.from_numpy(
                self.glm_model.predict_log_odds(val_df).astype(np.float32)
            ).to(self.device)
            y_val = torch.from_numpy(
                np.clip(val_df[target_col].to_numpy(dtype=np.float32), 0.0, 1.0)
            ).to(self.device)
            w_val = torch.from_numpy(
                safe_exposure_array(val_df[exposure_col]).astype(np.float32)
            ).to(self.device)

        net = _ResidualMLP(
            in_features=x_train.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            net.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        epochs_no_improve = 0

        for _ in range(self.max_epochs):
            net.train()
            for bx, b_base, by, bw in loader:
                bx = bx.to(self.device)
                b_base = b_base.to(self.device)
                by = by.to(self.device)
                bw = bw.to(self.device)

                optimizer.zero_grad()
                logits = net(bx, b_base)
                loss = self._exposure_weighted_bce(logits, by, bw)
                loss.backward()
                optimizer.step()

            if has_val:
                net.eval()
                with torch.no_grad():
                    val_logits = net(x_val, base_val)
                    val_loss = float(self._exposure_weighted_bce(val_logits, y_val, w_val).item())
                if val_loss < best_loss - 1e-6:
                    best_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= self.patience:
                        break

        if best_state is not None:
            net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        net.eval()
        self.network = net
        return self

    def predict_log_odds(self, df: pd.DataFrame) -> np.ndarray:
        """Predict combined GLM + residual neural log-odds."""
        if self.network is None:
            raise RuntimeError("DynamicLapseCANN must be fitted before calling predict_log_odds.")
        x_scaled = torch.from_numpy(
            self._standardize_features(self._extract_raw_features(df), fit=False)
        ).to(self.device)
        base_odds = torch.from_numpy(
            self.glm_model.predict_log_odds(df).astype(np.float32)
        ).to(self.device)

        self.network.eval()
        with torch.no_grad():
            combined_logits = self.network(x_scaled, base_odds).cpu().numpy()
        return np.asarray(combined_logits, dtype=np.float64)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict dynamic lapse probabilities clipped to a safe actuarial range."""
        probs = logit_to_prob(self.predict_log_odds(df))
        return np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)