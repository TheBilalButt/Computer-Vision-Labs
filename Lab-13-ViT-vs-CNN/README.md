# Lab 13: Vision Transformer (ViT) vs. CNN — Who Breaks When You Scramble the Image?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TheBilalButt/Computer-Vision-Labs/blob/main/Lab-13-ViT-vs-CNN/Lab13_ViT_vs_CNN.ipynb)

**Author:** Muhammad Bilal Butt  
**Roll Number:** `42` (`d1 = 4`, `d2 = 2`, `random_seed = 42`)

---

## What This Lab Is About

When a **Convolutional Neural Network (CNN)** looks at an image, it scans it through a tiny `3x3` window, step by step, building up from edges to shapes. Because of that, a CNN naturally assumes that nearby pixels belong together and that objects stay in a predictable layout.

A **Vision Transformer (ViT)** works very differently. Instead of sliding a small window, it chops the entire image into square **patches** (like puzzle pieces) and lets every patch talk to every other patch at the same time using **self-attention**.

In this lab, we put both models head-to-head on a 4-class subset of **CIFAR-10** (`Airplane`, `Automobile`, `Bird`, `Cat`) and then **scramble the test images into a `4x4` shuffled grid** to see which architecture handles spatial chaos better.

---

## Files in This Folder

- [`Lab13_ViT_vs_CNN.ipynb`](Lab13_ViT_vs_CNN.ipynb) — Ready-to-run Google Colab notebook.
- [`lab13_vit_vs_cnn.py`](lab13_vit_vs_cnn.py) — Clean PyTorch script that trains both models, runs the patch-shuffling test, and saves all charts.
- [`anime_sample.png`](anime_sample.png) — High-resolution `512x512` anime portrait used to visualize how patches, shuffling, and self-attention work.
- [`visualizations/part1_anime_patch_shuffling_explainer.png`](visualizations/part1_anime_patch_shuffling_explainer.png) — Side-by-side visual guide comparing CNNs and ViTs on a crisp anime image.
- [`visualizations/part1_cifar10_original_vs_shuffled.png`](visualizations/part1_cifar10_original_vs_shuffled.png) — Real CIFAR-10 test samples before and after `4x4` patch shuffling, with model predictions.
- [`visualizations/part1_training_and_accuracy_comparison.png`](visualizations/part1_training_and_accuracy_comparison.png) — Training curves, accuracy comparison, and accuracy drop (`Delta %`) chart.
- [`visualizations/results_summary.json`](visualizations/results_summary.json) — Exact saved metrics from our `seed = 42` run.

---

## Part 1: Visual Walkthrough & Experiment Results

### 1. How CNNs and ViTs See the Same Image

Before looking at tiny `32x32` CIFAR-10 thumbnails, it is much easier to see what is happening on a sharp `512x512` anime portrait:

![Anime Patch Shuffling and Attention Explainer](visualizations/part1_anime_patch_shuffling_explainer.png)

- **Panel 1 (Original Image):** A CNN starts with a tiny local `3x3` receptive field (the green box), only seeing a small piece of the eye at first.
- **Panel 2 (ViT `8x8` Patch Grid):** A Vision Transformer slices the image into `64` non-overlapping patches and turns each patch into a token.
- **Panel 3 (`4x4` Spatial Block Shuffling):** To test spatial robustness, we divide the image into `16` blocks and randomly shuffle them. The local textures inside each block are still intact, but the global face structure is broken.
- **Panel 4 (Mini-ViT `[CLS]` Attention):** Even after resizing to `32x32`, the trained Mini-ViT's `[CLS]` token focuses globally on the most informative regions (around the eyes and hair).

---

### 2. What Happens on CIFAR-10 (Original vs. Patch-Shuffled)

We trained both models from scratch for **10 epochs** on **2,000** unshuffled CIFAR-10 images (`500` per class), and then tested them on **500** original test images and **500** `4x4` patch-shuffled test images.

![CIFAR-10 Original vs Patch-Shuffled Predictions](visualizations/part1_cifar10_original_vs_shuffled.png)

On the clean images (top row), the CNN is slightly sharper at spotting objects. Once the `4x4` blocks are scrambled (bottom row), the CNN's spatial layout is thrown off, while the Mini-ViT can still match patches globally.

---

### 3. Training Curves & Final Benchmark

![Training and Accuracy Comparison Dashboard](visualizations/part1_training_and_accuracy_comparison.png)

| Evaluation Metric | Model A (CNN) | Model B (Mini-ViT) |
| :--- | :---: | :---: |
| **Total Trainable Parameters** | `27,684` | `20,964` |
| **Training Time (10 Epochs, CPU)** | `4.03 s` | `15.19 s` |
| **Accuracy on Original Test Set (%)** | **75.00%** | **66.20%** |
| **Accuracy on Patch-Shuffled Test Set (%)** | **51.40%** | **63.00%** |
| **Accuracy Drop (`Delta %`)** | **23.60%** | **3.20%** |

### What These Numbers Tell Us (In Plain English)

1. **On small datasets, CNNs learn faster and score higher (`75.00%` vs. `66.20%`):** With only `2,000` training images, the CNN has a huge head start because locality and weight-sharing are built right into its convolutions. The Mini-ViT has to learn spatial relationships from scratch.
2. **When you scramble the image, the CNN drops hard (`23.60%` drop) while the ViT barely flinches (`3.20%` drop):** Because the CNN's flattened linear head expects features in fixed spatial positions, shuffling `8x8` blocks breaks it. The Mini-ViT's global self-attention compares all patches with each other regardless of where they sit, so it keeps `63.00%` accuracy.

---

## Part 2: Analytical Trace Reference (`d1 = 4, d2 = 2`)

For the handwritten trace with `x1 = [4, 0]`, `x2 = [0, 2]`, `x3 = [1, 1]`, projection `E = [[1, 1], [2, 0]]`, and `[CLS]` token `z0 = [1, 0]`:

1. **Patch Embeddings & Positional Encoding (`Z0`):**
   - `z1 = x1 E = [4, 4]`
   - `z2 = x2 E = [4, 0]`
   - `z3 = x3 E = [3, 1]`
   - Adding `E_pos = [[0, 0], [1, 0], [0, 1], [1, 1]]` to `[z0; z1; z2; z3]` gives:
     ```text
     Z0 = [[1, 0],
           [5, 4],
           [4, 1],
           [4, 2]]
     ```

2. **Scaled Self-Attention Score Matrix (`S = Q K^T / sqrt(2)`):**
   - With `W_Q = I` and `W_K = [[1, 0], [0, 0]]`:
     ```text
     S = [[0.71,  3.54,  2.83,  2.83],
          [3.54, 17.68, 14.14, 14.14],
          [2.83, 14.14, 11.31, 11.31],
          [2.83, 14.14, 11.31, 11.31]]
     ```

3. **Swapping Positional Embeddings of Patch 1 & Patch 2:**
   - `Z0` becomes `[[1, 0], [4, 5], [5, 0], [4, 2]]`.
   - The `[CLS]` attention row flips from `[0.71, 3.54, 2.83, 2.83]` to `[0.71, 2.83, 3.54, 2.83]`.
   - Swapping the positional embeddings swaps the first coordinates of Patch 1 and Patch 2, which directly flips the `[CLS]` token's attention scores so it now attends more strongly to Patch 2 (`3.54`) than Patch 1 (`2.83`).

---

## Part 3: Conceptual Analysis & Viva Summary

1. **The Inductive Bias Trap:** CNNs rely on local receptive fields and a fixed spatial grid before the linear classifier, so shuffling `8x8` blocks disrupts global object geometry and creates artificial block edges (`23.60%` drop). Mini-ViT uses global self-attention across all `4x4` patches, making it much more resilient to spatial scrambling (`3.20%` drop).
2. **Small-Data Regime Bottleneck:** On `2,000` images, CNNs win (`75.00%` vs. `66.20%`) because they have **locality** (local receptive fields) and **translation equivariance** (weight sharing) built in. ViTs lack these hard-coded priors and need much more data to learn them.
3. **Ablating Positional Embeddings (`E_pos = 0`):** Without positional embeddings, a ViT is **permutation-equivariant** across its patch tokens (and the `[CLS]` classification output is **permutation-invariant**) — it treats the image as an unordered **set** of patches rather than an ordered 2D grid.
4. **Quadratic Memory Scaling (`32x32` → `64x64` with `4x4` patches):**
   - Patch tokens increase from `(32/4)^2 = 64` to `(64/4)^2 = 256` tokens (`4x` more tokens).
   - Because the self-attention matrix `Q K^T` has `N x N` entries, memory scales by `4^2 = 16x` (from `64^2 = 4,096` to `256^2 = 65,536` patch-to-patch entries, or `65^2 = 4,225` to `257^2 = 66,049` with `[CLS]`).
