# Fire_Diffusion

**Layout-conditioned diffusion model for paired RGB–NIR fire image generation, with segmentation masks.**

This repository holds the code for my PhD dissertation, *Generative Framework for Layout-Conditioned RGB and NIR Fire Image Synthesis for Enhanced Fire Detection and Segmentation* (Sejong University, IVPG Lab, advisor Prof. Jae Kyu Suhr). A journal paper is in preparation.

Given a normal (non-fire) RGB image and a layout of boxes, the model inserts fire into those boxes so that it fits the scene, and outputs:

- a generated **RGB** fire image,
- a pixel-aligned generated **NIR** image,
- a binary **segmentation mask** of the fire.

Every generated image therefore comes with box and mask labels, ready to be used as training data for detection and segmentation models.

<p align="center">
  <img src="readme_images/generated_examples.jpg" alt="Generated examples: non-fire input, layout, generated RGB, generated NIR and generated mask" width="90%">
  <br><em>Generated examples: non-fire input, layout, generated RGB, generated NIR and the mask produced by ANFR.</em>
</p>

---

## Motivation

Near-infrared (NIR) cameras help reduce false fire alarms, but only a few hundred paired RGB–NIR fire images are public. Collecting fire data is dangerous, and the irregular shape of flames makes pixel-level labeling expensive. Generated images are only useful for training if they come with labels, so this model produces the labels together with the images.

## Method

<p align="center">
  <img src="readme_images/pipeline.jpg" alt="Inference pipeline of the layout-conditioned RGB-NIR diffusion model with ANFR" width="95%">
  <br><em>Inference pipeline: a non-fire RGB image and a layout go in; pixel-aligned RGB and NIR images and a binary mask come out.</em>
</p>

- **Diffusion U-Net (568.5M parameters), trained from scratch** on 4-channel RGB+NIR data: one A100, 450K iterations, FP16 mixed precision, micro-batching, EMA, classifier-free guidance, 50-step DDIM sampling.
- **RGB condition:** the input image with the box regions masked out is concatenated with the noisy sample, so the background is preserved.
- **Object-aware cross-attention (`ObjectAwareCrossAttention`):** queries, keys and values are built from the layout (box + class embeddings) and from **CLIP image embeddings** of each box region, so inserted objects blend with their surroundings.
- **ANFR (training-free mask module):** the attention maps give a spatial prior, the generated NIR image decides which pixels belong to the fire, and the generated RGB image refines the boundary, giving a segmentation mask for every sample.
- **Heterogeneous training data with box labels only:** RGB-only fire images (NIR excluded from the loss), paired RGB–NIR fire images, and paired RGB–NIR non-fire images (empty layout). The objective is a masked noise-prediction loss; no segmentation masks are used in training.

## Results

Downstream gains when the generated data is added to real training data:

| Training data | YOLOv9 mAP | U-Net mIoU |
|---|---|---|
| Real data only | 58.8 | 75.68 |
| + GAN-based ([IEEE Access 2026](#publications)) | 63.4 | 80.12 |
| **+ Diffusion-based (this repository)** | **64.0** | **80.92** |

- Largest detection and segmentation gains among 7 compared generation methods (+5.2 pts mAP, +5.24 pts mIoU).
- Benchmarked against 5 baselines trained or run under one setup, including LayoutDiffusion, Paint by Example and FLAME Diffuser.
- **RGB FID 66.08; NIR FID 77.63** vs. 85.29 for F-ViTA, a dedicated visible-to-infrared translator.
- Cost: about 168 h of training on one A100 and about 6.2 s per image with 50 sampling steps, a trade-off against the 15.5 ms per image of my earlier GAN.

## Repository structure

```
configs/Fire_256x256/LayoutDiffusion_large.yaml   # model, diffusion, data, train and sample settings
layout_diffusion/
  layout_diffusion_unet.py    # U-Net with object-aware cross-attention
  layout_encoder.py           # layout transformer encoder (boxes, classes, masks, background image)
  gaussian_diffusion.py       # diffusion process and losses
  respace.py, resample.py     # timestep respacing (DDIM) and schedule sampler
  train_util.py               # training loop (FP16, EMA, micro-batching)
  util.py                     # utilities incl. fire-mask refinement
  dataset/fire.py             # RGB / RGB-NIR fire and non-fire dataset
train.py                      # training entry point
test2.py                      # sampling / inference (RGB, NIR and mask)
fid_compute.py                # FID / KID / LPIPS / SSIM evaluation
scripts/                      # sampling, Gradio demo and evaluation helpers
readme_images/                # figures used in this README
```

## Setup

```bash
conda env create -f environment.yml   # Python 3.9, PyTorch 1.13.1 + CUDA 11.6
conda activate torch1.13_env
pip install -e .
```

### Data

The dataset is expected under `./datasets/Fire_nonfire_rgbnir_dataset` (see `data.parameters` in the config):

```
Fire_nonfire_rgbnir_dataset/
  annotations/{train,val}.json    # box annotations (classes: fire, smoke)
  images/train/{rgb,nir}/
  images/val/{rgb,nir}/
```

RGB-only images simply have no NIR counterpart; the NIR channel is then excluded from the loss.

## Usage

Training:

```bash
python train.py --config_file ./configs/Fire_256x256/LayoutDiffusion_large.yaml
```

Logs and checkpoints are written to `train.log_dir` (default `./log/Fire_256x256/LayoutDiffusion_large`). Any config value can be overridden from the command line in OmegaConf dot-list form, e.g. `train.lr=1e-5`.

Sampling (set `sample.pretrained_model_path` to a trained checkpoint):

```bash
python test2.py --config_file ./configs/Fire_256x256/LayoutDiffusion_large.yaml
```

Evaluation:

```bash
python fid_compute.py
```

## Related work by the author

- **GAN-based fire image and mask generation** (IEEE Access 2026): a single-stage GAN combining image-to-image (U-Net, background preserved) and layout-to-image (ISLA-Norm) translation, producing images and masks without mask labels. FID 68.73; 15.5 ms per image (77.0M parameters, RTX 3090).
- **Real-time small-object detection on edge devices** (Electronics 2024): feature super-resolution modules for YOLOv4 (AP50 67.71 → 79.09 with 23% fewer parameters), deployed on a Qualcomm QCS610 DSP with 8-bit quantization at 36 FPS.

## Publications

- X. N. Huynh, J. K. Suhr, "Fire Image Generation Based on Image-to-Image and Layout-to-Image Translations for Detection and Segmentation Tasks," *IEEE Access*, vol. 14, 2026.
- X. N. Huynh, G. B. Jung, J. K. Suhr, "One-Stage Small Object Detection Using Super-Resolved Feature Map for Edge Devices," *Electronics*, vol. 13, no. 2, 409, 2024.
- "Diffusion-based Fire Image Synthesis for Generating Object Detection Datasets," *Proc. 2025 Summer Conference of IEIE*, 2025.
- Diffusion-based layout-conditioned RGB–NIR fire image synthesis, journal paper in preparation (this repository).

## Acknowledgements

- The code base builds on [LayoutDiffusion](https://github.com/ZGCTroy/LayoutDiffusion) (Zheng et al., CVPR 2023), which in turn builds on OpenAI's guided-diffusion.
- This research was supported by government-funded R&D programs (NRF and Seoul RISE).

## Author

**Xuan-Nghia Huynh**, PhD candidate in AI & Robotics, Sejong University (graduating Feb 2027)
Research: generative models (diffusion, GAN), segmentation and detection.

[hxnghia99.github.io](https://hxnghia99.github.io) · [GitHub](https://github.com/hxnghia99) · [LinkedIn](https://linkedin.com/in/x-nghia-huynh)
