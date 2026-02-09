"""Utilities for loading pretrained generator checkpoints.

Handles checkpoint loading with InstanceNorm compatibility patching
for both CycleGAN and pix2pix pretrained models.
"""

import logging
from pathlib import Path

import torch
import torch.nn as nn

from src.models.networks import define_G

logger = logging.getLogger(__name__)


def _patch_instance_norm_state_dict(
    state_dict: dict, module: nn.Module, keys: list[str], i: int = 0
) -> None:
    """Fix InstanceNorm checkpoints incompatibility (prior to PyTorch 0.4).

    Removes running_mean, running_var, and num_batches_tracked keys from
    InstanceNorm layers that don't track running statistics.
    """
    key = keys[i]
    if i + 1 == len(keys):
        if module.__class__.__name__.startswith("InstanceNorm") and key in (
            "running_mean", "running_var",
        ):
            if getattr(module, key) is None:
                state_dict.pop(".".join(keys))
        if module.__class__.__name__.startswith("InstanceNorm") and key == "num_batches_tracked":
            state_dict.pop(".".join(keys))
    else:
        _patch_instance_norm_state_dict(
            state_dict, getattr(module, key), keys, i + 1
        )


def load_pretrained_generator(
    checkpoint_path: str | Path,
    input_nc: int = 3,
    output_nc: int = 3,
    ngf: int = 64,
    netG: str = "resnet_9blocks",
    norm: str = "instance",
    use_dropout: bool = False,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Load a pretrained generator from a checkpoint file.

    Args:
        checkpoint_path: Path to the .pth checkpoint file.
        input_nc: Number of input channels (3 for RGB).
        output_nc: Number of output channels (3 for RGB).
        ngf: Number of generator filters in last conv layer.
        netG: Generator architecture name.
        norm: Normalization layer type.
        use_dropout: Whether the generator uses dropout.
        device: Device to load the model onto.

    Returns:
        Generator network with loaded weights in eval mode.

    Raises:
        FileNotFoundError: If checkpoint_path does not exist.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Download a pretrained model first using:\n"
            "  python scripts/download_model.py --model_type cyclegan --name horse2zebra"
        )

    logger.info("Building generator: %s (ngf=%d, norm=%s)", netG, ngf, norm)
    net = define_G(input_nc, output_nc, ngf, netG, norm, use_dropout)

    logger.info("Loading checkpoint: %s", checkpoint_path)
    state_dict = torch.load(
        checkpoint_path, map_location=str(device), weights_only=True
    )

    if hasattr(state_dict, "_metadata"):
        del state_dict._metadata

    # Patch InstanceNorm state dict for backward compatibility
    for key in list(state_dict.keys()):
        _patch_instance_norm_state_dict(state_dict, net, key.split("."))

    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()

    num_params = sum(p.numel() for p in net.parameters())
    logger.info(
        "Generator loaded: %.3f M parameters, device=%s", num_params / 1e6, device
    )
    return net
