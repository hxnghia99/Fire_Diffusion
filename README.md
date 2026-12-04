# Layout-Conditioned Diffusion Model for RGB–NIR Fire Image Generation with Segmentation Masks

Official implementation for the PhD dissertation **"Generative Framework for Layout-Conditioned RGB and NIR Fire Image Synthesis for Enhanced Fire Detection and Segmentation"** (Sejong University, 2027). A journal paper is in preparation.

---

## 📌 Requirements:
- Python: 3.9
- Torch: 1.13.1
- Cuda: 11.6

The full environment is listed in [environment.yml](environment.yml).

## 📌 Summary

Near-infrared (NIR) cameras help reduce false fire alarms, but only a few hundred paired RGB–NIR fire images are public, and fire incidents are rare and dangerous to record. Generated images are only useful for training if they come with labels. This project introduces a **layout-conditioned diffusion model** that inserts fire into a non-fire scene and generates **pixel-aligned RGB and NIR images** together with a **segmentation mask**.

The model is a 568.5M-parameter diffusion U-Net trained from scratch on 4-channel RGB+NIR data. An **object-aware cross-attention** builds its queries, keys and values from the layout boxes and from **CLIP image embeddings** of each box region, so the inserted fire blends with its surroundings. **ANFR**, a training-free module, turns the attention maps and the generated NIR image into a segmentation mask. Training uses three heterogeneous datasets (RGB-only fire, paired RGB–NIR fire, paired RGB–NIR non-fire) with **bounding boxes only**, without any mask labels. The resulting synthetic data improves downstream **object detection** and **semantic segmentation** models.

---

## 🧩 Framework

<div align="center">
  <img src="readme_images/pipeline.jpg" width="800" alt="Framework">
</div>

*Inference pipeline: a non-fire RGB image and a layout go in; pixel-aligned RGB and NIR images and a binary mask come out.*

---

## 🖼️ Generation Results

The proposed model takes a **non-fire RGB image** and a **layout (bounding boxes for fire)** and produces a **generated RGB image**, a pixel-aligned **generated NIR image** and a **binary segmentation mask**.

<div align="center">
  <img src="readme_images/generated_examples.jpg" width="700" alt="Generation Results">
</div>

*Generated examples: non-fire input, layout, generated RGB, generated NIR and the mask produced by ANFR.*

---

## 📊 Benchmarks

### 1. Fréchet Inception Distance (FID)

| Modality | Method | FID Score ↓ |
| :--- | :--- | :---: |
| RGB | **Proposed method** | **66.08** |
| NIR | F-ViTA (visible-to-infrared translation) | 85.29 |
| NIR | **Proposed method** | **77.63** |

---

### 2. Detection and Segmentation Augmentation Performance Improvement

Adding the generated images and masks to real training data gives the largest detection and segmentation gains among the 7 compared generation methods.

| Training Set | YOLOv9 mAP (%) | U-Net mIoU (%) |
| :--- | :---: | :---: |
| Real data only | 58.8 | 75.68 |
| + GAN-based generation (IEEE Access 2026) | 63.4 | 80.12 |
| **+ Proposed method** | **64.0** | **80.92** |

---

### 3. Cost

| Training | Inference |
| :---: | :---: |
| ~168 h on one A100 (450K iterations, FP16) | ~6.2 s per image (50-step DDIM) |

---

## 📖 Citation

The journal paper is in preparation; the citation will be added here once it is published.

## 🙏 Acknowledgements

The code base builds on [LayoutDiffusion](https://github.com/ZGCTroy/LayoutDiffusion). This research was supported by government-funded R&D programs (NRF and Seoul RISE).
