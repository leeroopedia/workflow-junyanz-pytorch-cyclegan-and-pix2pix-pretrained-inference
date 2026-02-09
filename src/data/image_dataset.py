"""Dataset for loading images from a single directory for inference.

Scans a directory (recursively) for image files and applies the inference
transform pipeline to each image.
"""

import logging
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image

from src.data.transforms import get_inference_transform

logger = logging.getLogger(__name__)

IMG_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".tif", ".tiff", ".webp",
}


class ImageDataset(Dataset):
    """Load images from a single directory for inference.

    Args:
        dataroot: Path to directory containing input images.
        load_size: Scale images to this size.
        crop_size: Crop images to this size.
        preprocess: Preprocessing mode.
        grayscale: Convert images to grayscale.
        max_images: Maximum number of images to load.
    """

    def __init__(
        self,
        dataroot: str | Path,
        load_size: int = 256,
        crop_size: int = 256,
        preprocess: str = "resize_and_crop",
        grayscale: bool = False,
        max_images: int = -1,
    ):
        self.dataroot = Path(dataroot)
        if not self.dataroot.is_dir():
            raise FileNotFoundError(f"Data directory not found: {self.dataroot}")

        self.paths = sorted(
            str(p) for p in self.dataroot.rglob("*")
            if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS
        )

        if max_images > 0:
            self.paths = self.paths[:max_images]

        if len(self.paths) == 0:
            raise RuntimeError(
                f"Found 0 images in: {self.dataroot}\n"
                f"Supported extensions: {', '.join(sorted(IMG_EXTENSIONS))}"
            )

        logger.info("Found %d images in %s", len(self.paths), self.dataroot)

        self.transform = get_inference_transform(
            load_size=load_size,
            crop_size=crop_size,
            preprocess=preprocess,
            grayscale=grayscale,
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        """Return a transformed image and its path.

        Returns:
            Dictionary with keys 'image' (tensor) and 'path' (str).
        """
        path = self.paths[index]
        img = Image.open(path).convert("RGB")
        tensor = self.transform(img)
        return {"image": tensor, "path": path}

    def __len__(self) -> int:
        return len(self.paths)
