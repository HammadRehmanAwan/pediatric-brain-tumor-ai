"""
Survival prediction model for overall survival (OS) and progression-free survival (PFS).

Inputs:
- Radiomic features extracted from segmented tumor regions (PyRadiomics)
- Clinical metadata: age, sex, tumor subtype, treatment type

Outputs:
- Hazard ratios for OS and PFS
- Survival probability curves (Kaplan-Meier style)

Evaluation: time-dependent C-index, calibrated Brier score
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass
class SurvivalConfig:
    radiomic_dim: int = 107        # PyRadiomics default feature count
    clinical_dim: int = 8          # age, sex (1-hot), subtype (1-hot 5), treatment (1-hot)
    hidden_dims: list = field(default_factory=lambda: [256, 128, 64])
    dropout: float = 0.3
    n_time_bins: int = 30          # for discrete-time survival (MTLR / DeepHit style)


class SurvivalMLP(nn.Module):
    """
    DeepSurv-style MLP with a proportional hazards output.
    Outputs a scalar log-hazard for Cox regression.
    """

    def __init__(self, cfg: SurvivalConfig = SurvivalConfig()):
        super().__init__()
        in_dim = cfg.radiomic_dim + cfg.clinical_dim
        layers = []
        prev = in_dim
        for h in cfg.hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(cfg.dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, radiomics: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        x = torch.cat([radiomics, clinical], dim=-1)
        return self.net(x).squeeze(-1)


class DiscreteTimeSurvivalHead(nn.Module):
    """
    MTLR-style discrete time survival — outputs hazard at each time bin.
    Allows Kaplan-Meier style probability curves.
    """

    def __init__(self, cfg: SurvivalConfig = SurvivalConfig()):
        super().__init__()
        in_dim = cfg.radiomic_dim + cfg.clinical_dim
        layers = []
        prev = in_dim
        for h in cfg.hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(cfg.dropout)]
            prev = h
        layers.append(nn.Linear(prev, cfg.n_time_bins))
        self.net = nn.Sequential(*layers)
        self.n_time_bins = cfg.n_time_bins

    def forward(self, radiomics: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        # Returns (B, n_time_bins) log-hazard per bin
        x = torch.cat([radiomics, clinical], dim=-1)
        return self.net(x)

    def survival_probabilities(self, radiomics: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        log_hazards = self.forward(radiomics, clinical)
        hazards = torch.sigmoid(log_hazards)
        # S(t) = prod_{s<=t} (1 - h(s))
        survival = torch.cumprod(1.0 - hazards, dim=-1)
        return survival


def cox_partial_likelihood_loss(log_hazard: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Breslow approximation of Cox partial likelihood loss."""
    # Sort by descending time
    order = torch.argsort(time, descending=True)
    log_hazard = log_hazard[order]
    event = event[order]

    log_cumsum_hazard = torch.logcumsumexp(log_hazard, dim=0)
    loss = -torch.mean((log_hazard - log_cumsum_hazard) * event.float())
    return loss


def extract_radiomics(image_path: str, mask_path: str) -> np.ndarray:
    """Extract PyRadiomics features from a segmented tumor region."""
    try:
        import radiomics
        from radiomics import featureextractor
    except ImportError:
        raise ImportError("pip install pyradiomics")

    extractor = featureextractor.RadiomicsFeatureExtractor()
    extractor.enableAllFeatures()
    result = extractor.execute(image_path, mask_path)
    features = np.array([
        float(v) for k, v in result.items()
        if not k.startswith("diagnostics_")
    ])
    return features
