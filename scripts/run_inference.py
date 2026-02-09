#!/usr/bin/env python3
"""Run pretrained CycleGAN or pix2pix inference on a directory of images.

Loads a pretrained generator checkpoint, processes input images, and
produces translated outputs with an HTML gallery for visual comparison.

Usage:
    # CycleGAN: horse-to-zebra translation
    python scripts/run_inference.py \\
        --dataroot ./datasets/horse2zebra/testA \\
        --name horse2zebra_pretrained \\
        --model_type cyclegan

    # CycleGAN: style transfer (Monet)
    python scripts/run_inference.py \\
        --dataroot ./my_photos \\
        --name style_monet_pretrained \\
        --model_type cyclegan

    # pix2pix: facades label-to-photo
    python scripts/run_inference.py \\
        --dataroot ./datasets/facades/test \\
        --name facades_label2photo_pretrained \\
        --model_type pix2pix \\
        --netG unet_256 \\
        --norm batch \\
        --direction BtoA

    # See all options:
    python scripts/run_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.model_loader import load_pretrained_generator
from src.data.image_dataset import ImageDataset
from src.inference.predictor import Predictor, tensor_to_image
from src.inference.html_gallery import HTMLGallery

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required
    parser.add_argument(
        "--dataroot", type=str, required=True,
        help="Path to directory containing input images.",
    )
    parser.add_argument(
        "--name", type=str, required=True,
        help="Experiment name (must match checkpoint directory, "
             "e.g., 'horse2zebra_pretrained').",
    )

    # Model configuration
    parser.add_argument(
        "--model_type", type=str, default="cyclegan",
        choices=["cyclegan", "pix2pix"],
        help="Type of pretrained model.",
    )
    parser.add_argument(
        "--checkpoints_dir", type=str, default="./checkpoints",
        help="Directory containing model checkpoints.",
    )
    parser.add_argument(
        "--epoch", type=str, default="latest",
        help="Which epoch checkpoint to load.",
    )
    parser.add_argument(
        "--netG", type=str, default="resnet_9blocks",
        help="Generator architecture: resnet_9blocks | resnet_6blocks "
             "| unet_256 | unet_128.",
    )
    parser.add_argument(
        "--ngf", type=int, default=64,
        help="Number of generator filters in last conv layer.",
    )
    parser.add_argument(
        "--norm", type=str, default="instance",
        help="Normalization type: instance | batch | none.",
    )
    parser.add_argument(
        "--no_dropout", action="store_true", default=True,
        help="Disable dropout in generator (default for CycleGAN).",
    )
    parser.add_argument(
        "--input_nc", type=int, default=3,
        help="Number of input image channels.",
    )
    parser.add_argument(
        "--output_nc", type=int, default=3,
        help="Number of output image channels.",
    )
    parser.add_argument(
        "--direction", type=str, default="AtoB",
        choices=["AtoB", "BtoA"],
        help="Translation direction.",
    )
    parser.add_argument(
        "--model_suffix", type=str, default="",
        help="Checkpoint suffix (e.g., '_A' loads latest_net_G_A.pth).",
    )

    # Data
    parser.add_argument(
        "--load_size", type=int, default=256,
        help="Scale images to this size.",
    )
    parser.add_argument(
        "--crop_size", type=int, default=256,
        help="Crop images to this size.",
    )
    parser.add_argument(
        "--preprocess", type=str, default="resize_and_crop",
        help="Preprocessing: resize_and_crop | crop | scale_width | none.",
    )
    parser.add_argument(
        "--num_test", type=int, default=50,
        help="Maximum number of images to process.",
    )

    # Output
    parser.add_argument(
        "--results_dir", type=str, default="./results",
        help="Directory to save results.",
    )
    parser.add_argument(
        "--display_winsize", type=int, default=256,
        help="Image display width in HTML gallery.",
    )
    parser.add_argument(
        "--aspect_ratio", type=float, default=1.0,
        help="Aspect ratio of saved images.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Determine device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Resolve checkpoint path
    checkpoint_name = f"{args.epoch}_net_G{args.model_suffix}.pth"
    checkpoint_path = Path(args.checkpoints_dir) / args.name / checkpoint_name

    # Determine dropout setting
    use_dropout = not args.no_dropout

    # For pix2pix, override defaults if not explicitly set
    if args.model_type == "pix2pix":
        # pix2pix typically uses unet_256, batch norm
        logger.info("pix2pix mode: ensure --netG, --norm match training config")

    # Load pretrained generator
    generator = load_pretrained_generator(
        checkpoint_path=checkpoint_path,
        input_nc=args.input_nc,
        output_nc=args.output_nc,
        ngf=args.ngf,
        netG=args.netG,
        norm=args.norm,
        use_dropout=use_dropout,
        device=device,
    )

    # Create predictor
    predictor = Predictor(generator, device=device)

    # Determine grayscale based on direction and channels
    if args.direction == "BtoA":
        grayscale = args.output_nc == 1
    else:
        grayscale = args.input_nc == 1

    # Load dataset
    dataset = ImageDataset(
        dataroot=args.dataroot,
        load_size=args.load_size,
        crop_size=args.crop_size,
        preprocess=args.preprocess,
        grayscale=grayscale,
        max_images=args.num_test,
    )
    logger.info("Loaded %d images from %s", len(dataset), args.dataroot)

    # Setup output directory and HTML gallery
    output_dir = Path(args.results_dir) / args.name / f"test_{args.epoch}"
    gallery = HTMLGallery(
        output_dir=output_dir,
        title=f"Experiment = {args.name}, Epoch = {args.epoch}",
    )

    # Run inference
    logger.info("Starting inference on %d images...", min(len(dataset), args.num_test))

    for i in range(min(len(dataset), args.num_test)):
        data = dataset[i]
        input_tensor = data["image"].unsqueeze(0)
        img_path = data["path"]
        img_name = Path(img_path).stem

        # Run prediction
        output_tensor = predictor.predict(input_tensor)

        # Save input image
        input_numpy = tensor_to_image(input_tensor)
        input_save_name = f"{img_name}_real.png"
        input_save_path = gallery.get_image_dir() / input_save_name
        from PIL import Image
        Image.fromarray(input_numpy).save(input_save_path)

        # Save output image
        output_numpy = tensor_to_image(output_tensor)
        output_save_name = f"{img_name}_fake.png"
        output_save_path = gallery.get_image_dir() / output_save_name
        output_pil = Image.fromarray(output_numpy)
        h, w = output_numpy.shape[:2]
        if args.aspect_ratio > 1.0:
            output_pil = output_pil.resize(
                (h, int(w * args.aspect_ratio)), Image.BICUBIC
            )
        elif args.aspect_ratio < 1.0:
            output_pil = output_pil.resize(
                (int(h / args.aspect_ratio), w), Image.BICUBIC
            )
        output_pil.save(output_save_path)

        # Add to gallery
        gallery.add_header(img_name)
        gallery.add_images(
            image_names=[input_save_name, output_save_name],
            labels=["input", "translated"],
            link_names=[input_save_name, output_save_name],
            width=args.display_winsize,
        )

        if i % 5 == 0:
            logger.info("Processing (%04d)-th image... %s", i, img_path)

    gallery.save()
    logger.info("Results saved to: %s", output_dir)
    logger.info("Open %s/index.html in a browser to view the gallery.", output_dir)


if __name__ == "__main__":
    main()
