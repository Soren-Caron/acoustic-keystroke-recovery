"""
Stage D — Model definitions.

BaselineCNN   Small conv-net; fast to iterate on a new dataset.
build_coatnet CoAtNet-0 from timm (as used in the 2023 arXiv paper).
"""

import torch
import torch.nn as nn

try:
    import timm
    _TIMM_AVAILABLE = True
except ImportError:
    _TIMM_AVAILABLE = False


# ── Baseline CNN ──────────────────────────────────────────────────────────────

class BaselineCNN(nn.Module):
    """
    Three-block conv-net for 1×64×64 log-mel spectrograms.
    Gets the full pipeline end-to-end before introducing CoAtNet.
    """

    def __init__(self, num_classes=36):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1 — 64×64 -> 32×32
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            # Block 2 — 32×32 -> 16×16
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            # Block 3 — 16×16 -> 4×4
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ── CoAtNet ───────────────────────────────────────────────────────────────────

class _ResizeWrapper(nn.Module):
    """
    Upsamples input to size×size before forwarding.
    CoAtNet-0 was pretrained on 224×224 and has fixed relative position
    bias tables for that resolution; feeding 64×64 causes a shape mismatch
    in the self-attention layers.  Bilinear upsampling solves it cleanly.
    """
    def __init__(self, model, size=224):
        super().__init__()
        self.model = model
        self.size  = size

    def forward(self, x):
        if x.shape[-1] != self.size or x.shape[-2] != self.size:
            x = torch.nn.functional.interpolate(
                x, size=(self.size, self.size),
                mode='bilinear', align_corners=False,
            )
        return self.model(x)


def build_coatnet(num_classes=36, pretrained=True, model_name='coatnet_0_rw_224'):
    """
    CoAtNet-0 from timm adapted for single-channel mel-spectrogram input.

    The first Conv2d (in_channels=3) is patched to in_channels=1 by averaging
    the three pretrained input-channel weight maps — standard practice when
    fine-tuning a colour model on grayscale-like data.

    Inputs are upsampled 64→224 internally so the pretrained position biases
    remain valid.
    """
    if not _TIMM_AVAILABLE:
        raise ImportError('timm is not installed. Run: pip install timm')

    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    _patch_first_conv(model, in_channels=1, pretrained=pretrained)
    return _ResizeWrapper(model, size=224)


def _patch_first_conv(module, in_channels=1, pretrained=True):
    """
    Recursively find the first Conv2d with in_channels==3 and replace it
    with an equivalent layer that accepts `in_channels` channels.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d) and child.in_channels == 3:
            new_conv = nn.Conv2d(
                in_channels, child.out_channels,
                kernel_size=child.kernel_size,
                stride=child.stride,
                padding=child.padding,
                bias=child.bias is not None,
            )
            if pretrained and child.weight is not None:
                with torch.no_grad():
                    # Average over the three RGB channels -> single channel
                    new_conv.weight.copy_(child.weight.mean(dim=1, keepdim=True))
                    if child.bias is not None:
                        new_conv.bias.copy_(child.bias)
            setattr(module, name, new_conv)
            return True
        if _patch_first_conv(child, in_channels, pretrained):
            return True
    return False


# ── Factory ───────────────────────────────────────────────────────────────────

def build_model(model_type, num_classes=36, pretrained=True):
    if model_type == 'coatnet':
        return build_coatnet(num_classes=num_classes, pretrained=pretrained)
    elif model_type == 'baseline':
        return BaselineCNN(num_classes=num_classes)
    else:
        raise ValueError(f'Unknown model_type: {model_type!r}  (choose baseline or coatnet)')
