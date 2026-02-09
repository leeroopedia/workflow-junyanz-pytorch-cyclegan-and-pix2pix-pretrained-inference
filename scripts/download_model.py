#!/usr/bin/env python3
"""Download pretrained CycleGAN or pix2pix generator checkpoints.

Downloads model weights from the Berkeley EECS server and places them
in the checkpoints directory with the expected naming convention.

Usage:
    python scripts/download_model.py --model_type cyclegan --name horse2zebra
    python scripts/download_model.py --model_type pix2pix --name facades_label2photo
    python scripts/download_model.py --list
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

CYCLEGAN_MODELS = [
    "apple2orange", "orange2apple",
    "summer2winter_yosemite", "winter2summer_yosemite",
    "horse2zebra", "zebra2horse",
    "monet2photo", "style_monet", "style_cezanne", "style_ukiyoe", "style_vangogh",
    "sat2map", "map2sat",
    "cityscapes_photo2label", "cityscapes_label2photo",
    "facades_photo2label", "facades_label2photo",
    "iphone2dslr_flower",
]

PIX2PIX_MODELS = [
    "edges2shoes", "sat2map", "map2sat", "facades_label2photo", "day2night",
]

CYCLEGAN_URL = "http://efrosgans.eecs.berkeley.edu/cyclegan/pretrained_models/{name}.pth"
PIX2PIX_URL = "http://efrosgans.eecs.berkeley.edu/pix2pix/models-pytorch/{name}.pth"


def download_model(
    model_type: str, name: str, checkpoints_dir: str = "./checkpoints"
) -> Path:
    """Download a pretrained model checkpoint.

    Args:
        model_type: 'cyclegan' or 'pix2pix'.
        name: Name of the pretrained model.
        checkpoints_dir: Base directory for checkpoints.

    Returns:
        Path to the downloaded checkpoint file.
    """
    if model_type == "cyclegan":
        if name not in CYCLEGAN_MODELS:
            logger.error(
                "Unknown CycleGAN model: %s\nAvailable: %s",
                name, ", ".join(CYCLEGAN_MODELS),
            )
            sys.exit(1)
        url = CYCLEGAN_URL.format(name=name)
    elif model_type == "pix2pix":
        if name not in PIX2PIX_MODELS:
            logger.error(
                "Unknown pix2pix model: %s\nAvailable: %s",
                name, ", ".join(PIX2PIX_MODELS),
            )
            sys.exit(1)
        url = PIX2PIX_URL.format(name=name)
    else:
        logger.error("model_type must be 'cyclegan' or 'pix2pix', got: %s", model_type)
        sys.exit(1)

    save_dir = Path(checkpoints_dir) / f"{name}_pretrained"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "latest_net_G.pth"

    logger.info("Downloading %s model '%s'...", model_type, name)
    logger.info("URL: %s", url)
    logger.info("Destination: %s", save_path)

    try:
        subprocess.run(
            ["wget", "-N", url, "-O", str(save_path)],
            check=True,
        )
    except FileNotFoundError:
        logger.error(
            "wget is not installed. Install it or download manually:\n"
            "  curl -o %s %s", save_path, url,
        )
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        logger.error("Download failed: %s", e)
        sys.exit(1)

    logger.info("Model saved to: %s", save_path)
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_type", type=str, choices=["cyclegan", "pix2pix"],
        help="Type of model to download.",
    )
    parser.add_argument(
        "--name", type=str,
        help="Name of the pretrained model (e.g., horse2zebra, facades_label2photo).",
    )
    parser.add_argument(
        "--checkpoints_dir", type=str, default="./checkpoints",
        help="Directory to save checkpoints.",
    )
    parser.add_argument(
        "--list", action="store_true", dest="list_models",
        help="List all available pretrained models and exit.",
    )

    args = parser.parse_args()

    if args.list_models:
        print("Available CycleGAN models:")
        for m in CYCLEGAN_MODELS:
            print(f"  {m}")
        print("\nAvailable pix2pix models:")
        for m in PIX2PIX_MODELS:
            print(f"  {m}")
        return

    if not args.model_type or not args.name:
        parser.error("--model_type and --name are required (or use --list)")

    download_model(args.model_type, args.name, args.checkpoints_dir)


if __name__ == "__main__":
    main()
