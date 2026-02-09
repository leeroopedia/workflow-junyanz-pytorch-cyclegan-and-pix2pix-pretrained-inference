"""Model definitions for CycleGAN and pix2pix generators."""

from src.models.networks import define_G
from src.models.model_loader import load_pretrained_generator

__all__ = ["define_G", "load_pretrained_generator"]
