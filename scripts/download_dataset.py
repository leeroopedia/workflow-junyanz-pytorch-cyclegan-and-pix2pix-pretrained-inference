#!/usr/bin/env python3
"""Download CycleGAN or pix2pix test datasets.

Downloads datasets from the Berkeley EECS server for use with pretrained
model inference.

Usage:
    python scripts/download_dataset.py --dataset_type cyclegan --name horse2zebra
    python scripts/download_dataset.py --dataset_type pix2pix --name facades
    python scripts/download_dataset.py --list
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

CYCLEGAN_DATASETS = [
    "apple2orange", "summer2winter_yosemite", "horse2zebra",
    "monet2photo", "cezanne2photo", "ukiyoe2photo", "vangogh2photo",
    "maps", "facades", "iphone2dslr_flower", "ae_photos",
]

PIX2PIX_DATASETS = [
    "night2day", "edges2handbags", "edges2shoes", "facades", "maps",
]

CYCLEGAN_URL = "http://efrosgans.eecs.berkeley.edu/cyclegan/datasets/{name}.zip"
PIX2PIX_URL = "http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/{name}.tar.gz"


def download_dataset(
    dataset_type: str, name: str, datasets_dir: str = "./datasets"
) -> Path:
    """Download a dataset.

    Args:
        dataset_type: 'cyclegan' or 'pix2pix'.
        name: Name of the dataset.
        datasets_dir: Base directory for datasets.

    Returns:
        Path to the downloaded dataset directory.
    """
    datasets_dir = Path(datasets_dir)
    datasets_dir.mkdir(parents=True, exist_ok=True)

    if dataset_type == "cyclegan":
        if name not in CYCLEGAN_DATASETS:
            logger.error(
                "Unknown CycleGAN dataset: %s\nAvailable: %s",
                name, ", ".join(CYCLEGAN_DATASETS),
            )
            sys.exit(1)
        url = CYCLEGAN_URL.format(name=name)
        archive = datasets_dir / f"{name}.zip"
        extract_cmd = ["unzip", str(archive), "-d", str(datasets_dir)]
    elif dataset_type == "pix2pix":
        if name not in PIX2PIX_DATASETS:
            logger.error(
                "Unknown pix2pix dataset: %s\nAvailable: %s",
                name, ", ".join(PIX2PIX_DATASETS),
            )
            sys.exit(1)
        url = PIX2PIX_URL.format(name=name)
        archive = datasets_dir / f"{name}.tar.gz"
        extract_cmd = ["tar", "-zxvf", str(archive), "-C", str(datasets_dir)]
    else:
        logger.error("dataset_type must be 'cyclegan' or 'pix2pix', got: %s", dataset_type)
        sys.exit(1)

    target_dir = datasets_dir / name

    logger.info("Downloading %s dataset '%s'...", dataset_type, name)
    logger.info("URL: %s", url)

    try:
        subprocess.run(["wget", "-N", url, "-O", str(archive)], check=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(extract_cmd, check=True)
        archive.unlink(missing_ok=True)
    except FileNotFoundError:
        logger.error(
            "wget/unzip/tar is not installed. Please install the required tools."
        )
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        logger.error("Download failed: %s", e)
        sys.exit(1)

    logger.info("Dataset saved to: %s", target_dir)
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset_type", type=str, choices=["cyclegan", "pix2pix"],
        help="Type of dataset to download.",
    )
    parser.add_argument(
        "--name", type=str,
        help="Name of the dataset (e.g., horse2zebra, facades).",
    )
    parser.add_argument(
        "--datasets_dir", type=str, default="./datasets",
        help="Directory to save datasets.",
    )
    parser.add_argument(
        "--list", action="store_true", dest="list_datasets",
        help="List all available datasets and exit.",
    )

    args = parser.parse_args()

    if args.list_datasets:
        print("Available CycleGAN datasets:")
        for d in CYCLEGAN_DATASETS:
            print(f"  {d}")
        print("\nAvailable pix2pix datasets:")
        for d in PIX2PIX_DATASETS:
            print(f"  {d}")
        return

    if not args.dataset_type or not args.name:
        parser.error("--dataset_type and --name are required (or use --list)")

    download_dataset(args.dataset_type, args.name, args.datasets_dir)


if __name__ == "__main__":
    main()
