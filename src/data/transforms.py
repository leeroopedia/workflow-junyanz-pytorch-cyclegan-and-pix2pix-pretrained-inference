"""Image transforms for inference preprocessing.

Applies the same normalization and resizing used during training to ensure
consistent results at inference time.
"""

import torchvision.transforms as transforms
from PIL import Image


def get_inference_transform(
    load_size: int = 256,
    crop_size: int = 256,
    preprocess: str = "resize_and_crop",
    grayscale: bool = False,
) -> transforms.Compose:
    """Build the image transform pipeline for inference.

    Args:
        load_size: Scale images to this size before cropping.
        crop_size: Crop images to this size.
        preprocess: Preprocessing mode - 'resize_and_crop', 'crop',
                    'scale_width', or 'none'.
        grayscale: If True, convert images to single-channel grayscale.

    Returns:
        Composed transform pipeline.
    """
    transform_list = []

    if grayscale:
        transform_list.append(transforms.Grayscale(1))

    if "resize" in preprocess:
        transform_list.append(
            transforms.Resize(
                [load_size, load_size], transforms.InterpolationMode.BICUBIC
            )
        )
    elif "scale_width" in preprocess:
        transform_list.append(
            transforms.Lambda(
                lambda img: _scale_width(img, load_size, crop_size)
            )
        )

    if "crop" in preprocess:
        transform_list.append(transforms.CenterCrop(crop_size))

    if preprocess == "none":
        transform_list.append(
            transforms.Lambda(lambda img: _make_power_2(img, base=4))
        )

    transform_list += [transforms.ToTensor()]
    if grayscale:
        transform_list += [transforms.Normalize((0.5,), (0.5,))]
    else:
        transform_list += [transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]

    return transforms.Compose(transform_list)


def _scale_width(
    img: Image.Image, target_size: int, crop_size: int
) -> Image.Image:
    """Scale image width to target_size while maintaining aspect ratio."""
    ow, oh = img.size
    if ow == target_size and oh >= crop_size:
        return img
    w = target_size
    h = int(max(target_size * oh / ow, crop_size))
    return img.resize((w, h), Image.BICUBIC)


def _make_power_2(img: Image.Image, base: int = 4) -> Image.Image:
    """Resize image so dimensions are multiples of base."""
    ow, oh = img.size
    h = int(round(oh / base) * base)
    w = int(round(ow / base) * base)
    if h == oh and w == ow:
        return img
    return img.resize((w, h), Image.BICUBIC)
