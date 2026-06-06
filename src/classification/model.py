"""
Hybrid CNN + Vision Transformer classifier for pediatric brain tumor subtyping.

Architecture:
- ResNet50 or EfficientNet-B4 as CNN backbone (ImageNet pre-trained)
- ViT-B/16 as parallel global feature branch
- Patient age fused at penultimate layer
- 4-channel 3D input: T1, T1CE, T2, FLAIR

Output classes: LGG, DMG, MB, EP, ATRT
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import timm


TUMOR_CLASSES = ["LGG", "DMG", "MB", "EP", "ATRT"]
N_CLASSES = len(TUMOR_CLASSES)


@dataclass
class ClassifierConfig:
    cnn_backbone: str = "resnet50"        # or "efficientnet_b4"
    vit_backbone: str = "vit_base_patch16_224"
    pretrained: bool = True
    n_classes: int = N_CLASSES
    in_channels: int = 4                  # T1, T1CE, T2, FLAIR
    dropout: float = 0.3
    age_embedding_dim: int = 32
    fusion_hidden_dim: int = 256


class AgeEmbedding(nn.Module):
    """Encode continuous patient age (years) into a learned embedding."""

    def __init__(self, out_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 16),
            nn.GELU(),
            nn.Linear(16, out_dim),
        )

    def forward(self, age: torch.Tensor) -> torch.Tensor:
        # age: (B,) → (B, out_dim)
        return self.net(age.unsqueeze(-1).float())


class CNNBranch(nn.Module):
    def __init__(self, backbone: str, in_channels: int, pretrained: bool):
        super().__init__()
        self.model = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        # Patch first conv to accept 4-channel input (multiparametric MRI)
        first_conv = self._get_first_conv()
        if first_conv is not None:
            weight = first_conv.weight.data
            new_weight = torch.cat(
                [weight[:, :1, ...]] * in_channels, dim=1
            ) / in_channels
            new_conv = nn.Conv2d(
                in_channels, first_conv.out_channels,
                kernel_size=first_conv.kernel_size,
                stride=first_conv.stride,
                padding=first_conv.padding,
                bias=first_conv.bias is not None,
            )
            new_conv.weight = nn.Parameter(new_weight)
            self._set_first_conv(new_conv)

        self.out_dim = self.model.num_features

    def _get_first_conv(self) -> Optional[nn.Conv2d]:
        for m in self.model.modules():
            if isinstance(m, nn.Conv2d):
                return m
        return None

    def _set_first_conv(self, new_conv: nn.Conv2d):
        for name, m in self.model.named_modules():
            if isinstance(m, nn.Conv2d):
                parent = self.model
                parts = name.split(".")
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                setattr(parent, parts[-1], new_conv)
                break

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 4, H, W) — mid-slice extraction for 2D inference
        return self.model(x)


class ViTBranch(nn.Module):
    def __init__(self, backbone: str, in_channels: int, pretrained: bool):
        super().__init__()
        self.model = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0, in_chans=in_channels
        )
        self.out_dim = self.model.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class PediatricBrainTumorClassifier(nn.Module):
    def __init__(self, cfg: ClassifierConfig = ClassifierConfig()):
        super().__init__()
        self.cfg = cfg

        self.cnn = CNNBranch(cfg.cnn_backbone, cfg.in_channels, cfg.pretrained)
        self.vit = ViTBranch(cfg.vit_backbone, cfg.in_channels, cfg.pretrained)
        self.age_emb = AgeEmbedding(cfg.age_embedding_dim)

        fusion_in = self.cnn.out_dim + self.vit.out_dim + cfg.age_embedding_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, cfg.fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.fusion_hidden_dim, cfg.n_classes),
        )

    def forward(
        self,
        x: torch.Tensor,           # (B, 4, H, W) — representative 2D slice
        age: torch.Tensor,          # (B,) patient age in years
    ) -> torch.Tensor:
        cnn_feat = self.cnn(x)
        vit_feat = self.vit(x)
        age_feat = self.age_emb(age)
        fused = torch.cat([cnn_feat, vit_feat, age_feat], dim=-1)
        return self.fusion(fused)


def build_classifier(backbone: str = "resnet50", pretrained: bool = True) -> PediatricBrainTumorClassifier:
    cfg = ClassifierConfig(cnn_backbone=backbone, pretrained=pretrained)
    return PediatricBrainTumorClassifier(cfg)


if __name__ == "__main__":
    # Smoke test
    model = build_classifier()
    x = torch.randn(2, 4, 224, 224)
    age = torch.tensor([5.0, 12.0])
    logits = model(x, age)
    print(f"Output shape: {logits.shape}")   # (2, 5)
    print(f"Classes: {TUMOR_CLASSES}")
