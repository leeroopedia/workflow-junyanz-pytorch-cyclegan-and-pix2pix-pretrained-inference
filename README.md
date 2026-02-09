# CycleGAN & pix2pix Pretrained Inference

> Translate images using pretrained CycleGAN and pix2pix models -- no training required.

## Overview

### What is this?

This workflow lets you apply pretrained image-to-image translation models to your own images. It supports both CycleGAN (unpaired translation, e.g., horses to zebras, photos to Monet paintings) and pix2pix (paired translation, e.g., semantic labels to building facades). You provide input images, select a pretrained model, and get translated images plus an HTML gallery.

### Why use this?

Training a GAN from scratch takes hours or days of GPU time and requires a curated dataset. This workflow skips all of that: download a pretrained generator, point it at your images, and get results immediately. It is useful for quick prototyping, evaluating model quality, or applying well-known translation tasks to new data.

### When to use this?

- You want to translate images using an **existing** pretrained model (no training needed)
- You want to quickly evaluate what CycleGAN/pix2pix can do on a given domain pair
- You have a custom-trained model checkpoint and want to run it on new images

**Example use cases:**
- Convert photos of horses into zebras (or vice versa)
- Apply artistic style transfer (Monet, Cezanne, Ukiyo-e, Van Gogh)
- Translate satellite images to maps (or maps to satellite)
- Convert semantic label maps to photorealistic building facades
- Transform day photos to night (or edges to shoes/handbags)

---

## Quick Start

### Prerequisites

- Python 3.10+
- `wget` and `unzip` (for downloading models and datasets)
- GPU is optional -- CPU inference is supported (but slower)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-junyanz-pytorch-cyclegan-and-pix2pix-pretrained-inference.git
cd workflow-junyanz-pytorch-cyclegan-and-pix2pix-pretrained-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# 1. Download a pretrained model (horse2zebra CycleGAN)
python scripts/download_model.py --model_type cyclegan --name horse2zebra

# 2. Download test images
python scripts/download_dataset.py --dataset_type cyclegan --name horse2zebra

# 3. Run inference
python scripts/run_inference.py \
    --dataroot ./datasets/horse2zebra/testA \
    --name horse2zebra_pretrained \
    --model_type cyclegan

# 4. Open results/horse2zebra_pretrained/test_latest/index.html in a browser
```

---

## Project Structure

```
workflow-junyanz-pytorch-cyclegan-and-pix2pix-pretrained-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default inference parameters
├── src/
│   ├── models/
│   │   ├── networks.py         # Generator architectures (ResNet, U-Net)
│   │   └── model_loader.py     # Checkpoint loading with InstanceNorm patching
│   ├── data/
│   │   ├── image_dataset.py    # Single-directory image loader
│   │   └── transforms.py       # Inference preprocessing pipeline
│   ├── inference/
│   │   ├── predictor.py        # Forward pass and tensor-to-image conversion
│   │   └── html_gallery.py     # HTML result gallery generation
│   └── utils/
│       └── __init__.py
└── scripts/
    ├── run_inference.py         # Main entry point
    ├── download_model.py        # Download pretrained checkpoints
    └── download_dataset.py      # Download test datasets
```

**Why this structure?** This is an inference-focused workflow, so the code is organized around the inference pipeline: load model (`src/models/`), load data (`src/data/`), run prediction and generate output (`src/inference/`). The `scripts/` directory provides clear entry points for each step of the workflow. Configuration defaults live in `config/` so they can be inspected and modified without touching code.

---

## Configuration

The default configuration is in `config/default.yaml`. All parameters can be overridden via command-line flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--dataroot` | Path to input images directory | (required) |
| `--name` | Experiment name matching checkpoint dir | (required) |
| `--model_type` | `cyclegan` or `pix2pix` | `cyclegan` |
| `--netG` | Generator architecture | `resnet_9blocks` |
| `--norm` | Normalization type | `instance` |
| `--no_dropout` | Disable dropout (required for CycleGAN) | `True` |
| `--epoch` | Which checkpoint to load | `latest` |
| `--num_test` | Max number of images to process | `50` |
| `--load_size` | Scale images to this size | `256` |
| `--crop_size` | Crop images to this size | `256` |
| `--results_dir` | Output directory | `./results` |
| `--direction` | Translation direction (AtoB or BtoA) | `AtoB` |
| `--model_suffix` | Checkpoint suffix (e.g., `_A`) | `""` |

---

## Detailed Usage

### Step 1: Download a Pretrained Model

```bash
# List all available models
python scripts/download_model.py --list

# Download a CycleGAN model
python scripts/download_model.py --model_type cyclegan --name horse2zebra

# Download a pix2pix model
python scripts/download_model.py --model_type pix2pix --name facades_label2photo
```

Available CycleGAN models: `apple2orange`, `orange2apple`, `summer2winter_yosemite`, `winter2summer_yosemite`, `horse2zebra`, `zebra2horse`, `monet2photo`, `style_monet`, `style_cezanne`, `style_ukiyoe`, `style_vangogh`, `sat2map`, `map2sat`, `cityscapes_photo2label`, `cityscapes_label2photo`, `facades_photo2label`, `facades_label2photo`, `iphone2dslr_flower`.

Available pix2pix models: `edges2shoes`, `sat2map`, `map2sat`, `facades_label2photo`, `day2night`.

### Step 2: Prepare Input Data

Either download a standard test dataset or use your own images:

```bash
# Download test dataset
python scripts/download_dataset.py --dataset_type cyclegan --name horse2zebra

# Or use your own images -- just point --dataroot at any directory of images
python scripts/run_inference.py --dataroot ./my_photos --name style_monet_pretrained
```

### Step 3: Run Inference

```bash
# CycleGAN inference (default settings work for most CycleGAN models)
python scripts/run_inference.py \
    --dataroot ./datasets/horse2zebra/testA \
    --name horse2zebra_pretrained

# pix2pix inference (must match training config)
python scripts/run_inference.py \
    --dataroot ./datasets/facades/test \
    --name facades_label2photo_pretrained \
    --model_type pix2pix \
    --netG unet_256 \
    --norm batch \
    --direction BtoA

# Process more images
python scripts/run_inference.py \
    --dataroot ./datasets/horse2zebra/testA \
    --name horse2zebra_pretrained \
    --num_test 200

# Use a custom checkpoint
python scripts/run_inference.py \
    --dataroot ./my_images \
    --name my_experiment \
    --checkpoints_dir ./my_checkpoints \
    --epoch 100
```

### Step 4: Review Results

Results are saved to `results/{name}/test_{epoch}/`:
- `index.html` -- HTML gallery with side-by-side input/output comparison
- `images/` -- individual input and translated images

Open `index.html` in any web browser to visually inspect the translations.

### Using Custom-Trained Models

If you trained your own CycleGAN or pix2pix model, place the checkpoint at:
```
checkpoints/{name}/latest_net_G.pth
```

Then run inference with the matching architecture flags:
```bash
python scripts/run_inference.py \
    --dataroot ./test_images \
    --name my_custom_model \
    --netG resnet_9blocks \
    --norm instance
```

---

## References

- [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) -- Original implementation by Jun-Yan Zhu et al.
- [Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks](https://arxiv.org/abs/1703.10593) (CycleGAN paper)
- [Image-to-Image Translation with Conditional Adversarial Networks](https://arxiv.org/abs/1611.07004) (pix2pix paper)

---

## License

This project is based on the [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) repository, which is released under the BSD License.
