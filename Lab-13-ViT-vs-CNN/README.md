# Lab 13: Vision Transformer (ViT) vs. CNN — Inductive Bias, Patch Shuffling & Self-Attention Dynamics

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TheBilalButt/Computer-Vision-Labs/blob/main/Lab-13-ViT-vs-CNN/Lab13_ViT_vs_CNN.ipynb)

**Author:** Muhammad Bilal Butt | **Roll Number:** `42` (`d1 = 4`, `d2 = 2`, `random_seed = 42`)

---

## Overview

This laboratory implements, trains, and compares a **Standard Convolutional Neural Network (Model A)** and a **Mini Vision Transformer (Model B)** from scratch on a 4-class subset of **CIFAR-10** (`Airplane`, `Automobile`, `Bird`, `Cat`; `2,000` training images / `500` test images), and evaluates how both architectures behave when spatial structure is disrupted via **4x4 patch shuffling**.

### Files in This Folder

- [`Lab13_ViT_vs_CNN.ipynb`](Lab13_ViT_vs_CNN.ipynb): Ready-to-run Google Colab notebook.
- [`lab13_vit_vs_cnn.py`](lab13_vit_vs_cnn.py): Standalone PyTorch script that runs the 10-epoch benchmark and generates all visualizations.
- [`anime_sample.png`](anime_sample.png): High-resolution `512x512` anime portrait used for visual patch-tokenization, shuffling, and `[CLS]` attention explainers.
- [`visualizations/part1_anime_patch_shuffling_explainer.png`](visualizations/part1_anime_patch_shuffling_explainer.png): Visual comparison of CNN local receptive fields, ViT `8x8` patch tokenization, `4x4` block shuffling, and `[CLS]` self-attention.
- [`visualizations/part1_cifar10_original_vs_shuffled.png`](visualizations/part1_cifar10_original_vs_shuffled.png): Original vs. `4x4` patch-shuffled CIFAR-10 samples with Model A and Model B predictions.
- [`visualizations/part1_training_and_accuracy_comparison.png`](visualizations/part1_training_and_accuracy_comparison.png): 10-epoch training curve, test accuracy comparison, and accuracy drop ($\Delta\%$) dashboard.
- [`visualizations/results_summary.json`](visualizations/results_summary.json): Exact recorded metrics from the `seed=42` run.

---

## Part 1: Coding & Empirical Comparison (PyTorch)

### Experimental Setup
- **Personal Seed:** `random_seed = (4 × 10) + 2 = 42`
- **Dataset:** CIFAR-10 4-class subset (`Airplane`, `Automobile`, `Bird`, `Cat`), `2,000` training images (`500`/class) and `500` test images (`125`/class).
- **Model A (Standard CNN):** 3-layer `Conv2d -> ReLU -> MaxPool2d` (`16 -> 32 -> 64` channels, `3x3` kernels) + `Linear(1024, 4)` head.
- **Model B (Mini-ViT):** `4x4` non-overlapping patches (`8x8 = 64` patch tokens), embedding dimension `D = 32`, `2` Transformer Encoder blocks, `2` Attention Heads, learnable `[CLS]` token and positional embeddings.
- **Training:** `10` epochs on unshuffled training data (`Adam`, batch size `64`).

### Visual Explainers

![Anime Patch Shuffling & Attention Explainer](visualizations/part1_anime_patch_shuffling_explainer.png)

![CIFAR-10 Original vs Patch-Shuffled Predictions](visualizations/part1_cifar10_original_vs_shuffled.png)

![Training & Accuracy Comparison Dashboard](visualizations/part1_training_and_accuracy_comparison.png)

### Required Results Table

| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
| :--- | :---: | :---: |
| **Total Trainable Parameters** | `27,684` | `20,964` |
| **Training Time (10 Epochs, CPU)** | `4.03 s` | `15.19 s` |
| **Accuracy on Original Test Set (%)** | **75.00%** | **66.20%** |
| **Accuracy on Patch-Shuffled Test Set (%)** | **51.40%** | **63.00%** |
| **Accuracy Drop ($\Delta\%$)** | **23.60%** | **3.20%** |

---

## Part 2: Analytical Trace Reference ($d_1 = 4, d_2 = 2$)

Given $x_1 = [4, 0]$, $x_2 = [0, 2]$, $x_3 = [1, 1]$, projection $E = \begin{bmatrix} 1 & 1 \\ 2 & 0 \end{bmatrix}$, and `[CLS]` token $z_0 = [1, 0]$:

1. **Linear Projection & Positional Encoding:**
   - $z_1 = x_1 E = [4, 4]$
   - $z_2 = x_2 E = [4, 0]$
   - $z_3 = x_3 E = [3, 1]$
   - Adding $E_{\text{pos}} = \begin{bmatrix} 0 & 0 \\ 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}$ to $[z_0; z_1; z_2; z_3]$:
     $$Z_0 = \begin{bmatrix} 1 & 0 \\ 5 & 4 \\ 4 & 1 \\ 4 & 2 \end{bmatrix}$$

2. **Scaled Self-Attention Score Matrix ($W_Q = I$, $W_K = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$):**
   - $Q = Z_0$, $K = Z_0 W_K = \begin{bmatrix} 1 & 0 \\ 5 & 0 \\ 4 & 0 \\ 4 & 0 \end{bmatrix}$
   - $S = \frac{Q K^\top}{\sqrt{2}} \approx \begin{bmatrix} 0.71 & 3.54 & 2.83 & 2.83 \\ 3.54 & 17.68 & 14.14 & 14.14 \\ 2.83 & 14.14 & 11.31 & 11.31 \\ 2.83 & 14.14 & 11.31 & 11.31 \end{bmatrix}$

3. **Positional Permutation Analysis (Swapping Row 2 and Row 3 of $E_{\text{pos}}$):**
   - $Z_0^{\text{swapped}} = \begin{bmatrix} 1 & 0 \\ 4 & 5 \\ 5 & 0 \\ 4 & 2 \end{bmatrix}$
   - The `[CLS]` row of $S$ becomes $[0.71,\; 2.83,\; 3.54,\; 2.83]$. Swapping the positional embeddings swaps the first coordinates of Patch 1 and Patch 2, which directly flips the `[CLS]` attention scores between Patch 1 (`3.54 -> 2.83`) and Patch 2 (`2.83 -> 3.54`), causing `[CLS]` to attend more strongly to Patch 2 instead of Patch 1.

---

## Part 3: Conceptual Analysis & Viva Summary

1. **The Inductive Bias Trap:** CNNs rely on local receptive fields and hierarchical spatial pooling, so permuting `8x8` blocks disrupts global object layout and introduces artificial block-boundary edges while the flattened linear head expects fixed spatial coordinates. In contrast, Mini-ViT processes all `4x4` patches via global self-attention, making it far more resilient to block-level shuffling (`3.20%` drop vs. `23.60%` drop for the CNN).
2. **Small-Data Regime Bottleneck:** On only `2,000` images, the CNN (`75.00%`) outperforms Mini-ViT (`66.20%`) because CNNs have **locality** (local receptive fields) and **translation equivariance** (weight sharing across spatial locations) built into their architecture, whereas a ViT must learn spatial relationships purely from data.
3. **Ablating Positional Embeddings ($E_{\text{pos}} = 0$):** Without positional embeddings, a Vision Transformer is **permutation-equivariant** with respect to its patch tokens (and the `[CLS]` output is **permutation-invariant**), treating the image as an unordered **set** of patches rather than an ordered 2D grid.
4. **Quadratic Memory Scaling ($32 \times 32 \to 64 \times 64$ with $4 \times 4$ patches):**
   - Number of patch tokens increases from $(32/4)^2 = 64$ to $(64/4)^2 = \mathbf{256}$ tokens ($4\times$ increase in $N$).
   - Since the self-attention matrix $Q K^\top$ has $N \times N = N^2$ entries, the entry count increases by a factor of $4^2 = \mathbf{16\times}$ (from $64^2 = 4{,}096$ to $256^2 = 65{,}536$, or from $65^2 = 4{,}225$ to $257^2 = 66{,}049$ including `[CLS]`).
