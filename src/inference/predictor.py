"""Inference predictor for running pretrained generators on input images.

Handles batched inference with automatic device management and
post-processing of generated images.
"""

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

logger = logging.getLogger(__name__)


class Predictor:
    """Run inference with a pretrained generator.

    Args:
        generator: Pretrained generator network (already loaded and in eval mode).
        device: Device to run inference on.
    """

    def __init__(self, generator: nn.Module, device: torch.device | str = "cpu"):
        self.generator = generator
        self.device = torch.device(device)
        self.generator.to(self.device)
        self.generator.eval()

    @torch.no_grad()
    def predict(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Run a single forward pass through the generator.

        Args:
            input_tensor: Input image tensor of shape (B, C, H, W),
                          normalized to [-1, 1].

        Returns:
            Output tensor of same shape, in [-1, 1] range.
        """
        input_tensor = input_tensor.to(self.device)
        return self.generator(input_tensor)

    @torch.no_grad()
    def predict_and_save(
        self,
        input_tensor: torch.Tensor,
        output_path: str | Path,
        aspect_ratio: float = 1.0,
    ) -> np.ndarray:
        """Run inference and save the output image to disk.

        Args:
            input_tensor: Input image tensor (B, C, H, W) normalized to [-1, 1].
            output_path: Path to save the generated image.
            aspect_ratio: Aspect ratio adjustment for saved image.

        Returns:
            Output image as numpy array (H, W, 3) in uint8 range.
        """
        output_tensor = self.predict(input_tensor)
        image_numpy = tensor_to_image(output_tensor)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        image_pil = Image.fromarray(image_numpy)
        h, w = image_numpy.shape[:2]
        if aspect_ratio > 1.0:
            image_pil = image_pil.resize((h, int(w * aspect_ratio)), Image.BICUBIC)
        elif aspect_ratio < 1.0:
            image_pil = image_pil.resize((int(h / aspect_ratio), w), Image.BICUBIC)

        image_pil.save(output_path)
        logger.debug("Saved output image: %s", output_path)
        return image_numpy


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert a tensor in [-1, 1] to a uint8 numpy image.

    Args:
        tensor: Image tensor of shape (B, C, H, W) or (C, H, W).

    Returns:
        Numpy array of shape (H, W, 3) with values in [0, 255].
    """
    if tensor.dim() == 4:
        tensor = tensor[0]
    image = tensor.cpu().float().numpy()
    if image.shape[0] == 1:
        image = np.tile(image, (3, 1, 1))
    image = (np.transpose(image, (1, 2, 0)) + 1) / 2.0 * 255.0
    return image.astype(np.uint8)
