import json
import os
import random
import time
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset
import torchvision
import torchvision.transforms as transforms


D1 = 4
D2 = 2
RANDOM_SEED = (D1 * 10) + D2  # 42

CLASSES = ["Airplane", "Automobile", "Bird", "Cat"]
TARGET_LABELS = [0, 1, 2, 3]
TRAIN_PER_CLASS = 500   # 4 * 500 = 2,000 training images
TEST_PER_CLASS = 125    # 4 * 125 = 500 test images
EPOCHS = 10
BATCH_SIZE = 64


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_cifar10_subset(data_dir: str = "./data"):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    train_full = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    test_full = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)

    rng = np.random.RandomState(RANDOM_SEED)

    def sample_indices(dataset, per_class):
        indices = []
        targets = np.array(dataset.targets)
        for cls_idx in TARGET_LABELS:
            cls_indices = np.where(targets == cls_idx)[0]
            chosen = rng.choice(cls_indices, size=per_class, replace=False)
            indices.extend(chosen.tolist())
        rng.shuffle(indices)
        return indices

    train_subset = Subset(train_full, sample_indices(train_full, TRAIN_PER_CLASS))
    test_subset = Subset(test_full, sample_indices(test_full, TEST_PER_CLASS))

    train_imgs, train_lbls = zip(*[train_subset[i] for i in range(len(train_subset))])
    test_imgs, test_lbls = zip(*[test_subset[i] for i in range(len(test_subset))])

    x_train = torch.stack(train_imgs)
    y_train = torch.tensor(train_lbls, dtype=torch.long)
    x_test = torch.stack(test_imgs)
    y_test = torch.tensor(test_lbls, dtype=torch.long)

    return x_train, y_train, x_test, y_test


def patch_shuffle_images(images: torch.Tensor, grid_size: int = 4, seed: int = RANDOM_SEED) -> torch.Tensor:
    """Partition each (C, H, W) image into a grid_size x grid_size grid and randomly permute blocks."""
    rng = np.random.RandomState(seed)
    n, c, h, w = images.shape
    bh, bw = h // grid_size, w // grid_size
    shuffled = torch.empty_like(images)

    for i in range(n):
        blocks = []
        for r in range(grid_size):
            for col in range(grid_size):
                blocks.append(images[i, :, r * bh:(r + 1) * bh, col * bw:(col + 1) * bw])
        perm = rng.permutation(grid_size * grid_size)
        idx = 0
        for r in range(grid_size):
            for col in range(grid_size):
                shuffled[i, :, r * bh:(r + 1) * bh, col * bw:(col + 1) * bw] = blocks[perm[idx]]
                idx += 1
    return shuffled


class StandardCNN(nn.Module):
    """Model A: 3-layer Conv2D -> ReLU -> MaxPool followed by a linear classification head."""
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Linear(64 * 4 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(start_dim=1)
        return self.classifier(x)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int = 32, num_heads: int = 2, mlp_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(normed, normed, normed, need_weights=return_attn, average_attn_weights=True)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        if return_attn:
            return x, attn_weights
        return x


class MiniViT(nn.Module):
    """Model B: 4x4 patches (64 tokens), D=32, 2 Transformer Encoder blocks, 2 Attention Heads."""
    def __init__(self, img_size: int = 32, patch_size: int = 4, embed_dim: int = 32,
                 num_layers: int = 2, num_heads: int = 2, num_classes: int = 4):
        super().__init__()
        self.patch_size = patch_size
        num_patches = (img_size // patch_size) ** 2  # 64
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, mlp_dim=embed_dim * 2)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        b = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, 64, 32)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        last_attn = None
        for blk in self.blocks:
            if return_attn:
                x, last_attn = blk(x, return_attn=True)
            else:
                x = blk(x)
        x = self.norm(x[:, 0])
        logits = self.head(x)
        if return_attn:
            return logits, last_attn
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(model: nn.Module, train_loader: DataLoader, lr: float, epochs: int, device: torch.device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = {"loss": [], "acc": []}

    model.to(device)
    start_time = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

        epoch_loss = total_loss / total
        epoch_acc = 100.0 * correct / total
        history["loss"].append(epoch_loss)
        history["acc"].append(epoch_acc)
        print(f"  Epoch {epoch + 1:02d}/{epochs} | Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}%")
    elapsed = time.perf_counter() - start_time
    return history, elapsed


@torch.no_grad()
def evaluate_model(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device):
    model.eval()
    xb, yb = x.to(device), y.to(device)
    out = model(xb)
    preds = out.argmax(dim=1).cpu()
    acc = 100.0 * (preds == y).float().mean().item()
    return acc, preds


def denormalize(tensor_img: torch.Tensor) -> np.ndarray:
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2470, 0.2435, 0.2616])
    img = tensor_img.permute(1, 2, 0).numpy()
    img = img * std + mean
    return np.clip(img, 0.0, 1.0)


def generate_anime_explainer(vit_model: MiniViT, device: torch.device, out_dir: str):
    anime_path = "anime_sample.png"
    if not os.path.exists(anime_path):
        print("anime_sample.png not found, skipping anime explainer.")
        return

    pil_img = Image.open(anime_path).convert("RGB").resize((512, 512), Image.LANCZOS)
    img_np = np.array(pil_img, dtype=np.float32) / 255.0

    # 4x4 grid patch-shuffled version on 512x512 anime image
    rng = np.random.RandomState(RANDOM_SEED)
    grid = 4
    b = 512 // grid
    blocks = [img_np[r * b:(r + 1) * b, c * b:(c + 1) * b] for r in range(grid) for c in range(grid)]
    perm = rng.permutation(grid * grid)
    shuffled_np = np.zeros_like(img_np)
    idx = 0
    for r in range(grid):
        for c in range(grid):
            shuffled_np[r * b:(r + 1) * b, c * b:(c + 1) * b] = blocks[perm[idx]]
            idx += 1

    # Pass 32x32 resized anime image through Mini-ViT to extract [CLS] attention map
    tf = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    inp = tf(pil_img).unsqueeze(0).to(device)
    vit_model.eval()
    with torch.no_grad():
        _, attn = vit_model(inp, return_attn=True)
    cls_attn = attn[0, 0, 1:].cpu().numpy().reshape(8, 8)
    cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-8)
    attn_up = np.array(Image.fromarray((cls_attn * 255).astype(np.uint8)).resize((512, 512), Image.BICUBIC)) / 255.0

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), dpi=180)
    fig.patch.set_facecolor("#0f172a")

    titles = [
        "1. Original High-Res Image\n(512x512 Anime Portrait)",
        "2. ViT 8x8 Patch Grid\n(64 Non-Overlapping Tokens)",
        "3. 4x4 Spatial Block Shuffling\n(16 Blocks Randomly Permuted)",
        "4. Mini-ViT [CLS] Attention\n(Global Self-Attention Map)",
    ]

    axes[0].imshow(img_np)
    # Draw small CNN 3x3 receptive field box to contrast local vs global
    rect_cnn = patches.Rectangle((210, 180), 48, 48, linewidth=2.5, edgecolor="#22c55e", facecolor="none")
    axes[0].add_patch(rect_cnn)
    axes[0].text(210, 168, "CNN Local 3x3 RF", color="#22c55e", fontsize=8.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", alpha=0.8, edgecolor="none"))

    axes[1].imshow(img_np)
    for k in range(1, 8):
        axes[1].axhline(k * 64, color="#38bdf8", linewidth=0.9, alpha=0.85)
        axes[1].axvline(k * 64, color="#38bdf8", linewidth=0.9, alpha=0.85)

    axes[2].imshow(shuffled_np)
    for k in range(1, 4):
        axes[2].axhline(k * 128, color="#f43f5e", linewidth=1.4, linestyle="--", alpha=0.9)
        axes[2].axvline(k * 128, color="#f43f5e", linewidth=1.4, linestyle="--", alpha=0.9)

    axes[3].imshow(img_np)
    axes[3].imshow(attn_up, cmap="magma", alpha=0.58)

    for ax, title in zip(axes, titles):
        ax.set_title(title, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
        ax.axis("off")

    fig.suptitle(
        "Lab 13 Visual Explainer: Local CNN Receptive Fields vs. ViT Patch Tokenization & Global Self-Attention",
        color="#e2e8f0", fontsize=13, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(out_dir, "part1_anime_patch_shuffling_explainer.png")
    plt.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_cifar_comparison(x_test, y_test, x_shuf, cnn_orig_preds, cnn_shuf_preds,
                              vit_orig_preds, vit_shuf_preds, out_dir: str):
    # Pick 1 sample per class
    chosen_idx = []
    for cls_id in range(4):
        idx = int(torch.where(y_test == cls_id)[0][0])
        chosen_idx.append(idx)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), dpi=180)
    fig.patch.set_facecolor("#0f172a")

    for col, idx in enumerate(chosen_idx):
        true_name = CLASSES[y_test[idx].item()]

        # Row 0: Original
        axes[0, col].imshow(denormalize(x_test[idx]))
        cnn_p = CLASSES[cnn_orig_preds[idx].item()]
        vit_p = CLASSES[vit_orig_preds[idx].item()]
        cnn_ok = cnn_orig_preds[idx] == y_test[idx]
        vit_ok = vit_orig_preds[idx] == y_test[idx]
        axes[0, col].set_title(
            f"Original: {true_name}\nCNN: {cnn_p} ({'OK' if cnn_ok else 'X'}) | ViT: {vit_p} ({'OK' if vit_ok else 'X'})",
            color="#e2e8f0", fontsize=9.2, fontweight="bold"
        )
        axes[0, col].axis("off")

        # Row 1: Patch-Shuffled
        axes[1, col].imshow(denormalize(x_shuf[idx]))
        for k in range(1, 4):
            axes[1, col].axhline(k * 8 - 0.5, color="#f43f5e", linewidth=0.8, alpha=0.8)
            axes[1, col].axvline(k * 8 - 0.5, color="#f43f5e", linewidth=0.8, alpha=0.8)
        cnn_ps = CLASSES[cnn_shuf_preds[idx].item()]
        vit_ps = CLASSES[vit_shuf_preds[idx].item()]
        cnn_oks = cnn_shuf_preds[idx] == y_test[idx]
        vit_oks = vit_shuf_preds[idx] == y_test[idx]
        axes[1, col].set_title(
            f"4x4 Patch-Shuffled\nCNN: {cnn_ps} ({'OK' if cnn_oks else 'X'}) | ViT: {vit_ps} ({'OK' if vit_oks else 'X'})",
            color="#fda4af", fontsize=9.2, fontweight="bold"
        )
        axes[1, col].axis("off")

    fig.suptitle(
        "CIFAR-10 Test Samples: Original vs. 4x4 Patch-Shuffled Predictions (Model A CNN vs. Model B Mini-ViT)",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(out_dir, "part1_cifar10_original_vs_shuffled.png")
    plt.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_metrics_dashboard(cnn_hist, vit_hist, results, out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    epochs = range(1, EPOCHS + 1)

    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#475569")

    # Panel 1: Training Accuracy
    axes[0].plot(epochs, cnn_hist["acc"], marker="o", color="#38bdf8", linewidth=2.2, label="Model A (CNN)")
    axes[0].plot(epochs, vit_hist["acc"], marker="s", color="#f472b6", linewidth=2.2, label="Model B (Mini-ViT)")
    axes[0].set_title("Training Accuracy (10 Epochs)", color="#f8fafc", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch", color="#cbd5e1")
    axes[0].set_ylabel("Accuracy (%)", color="#cbd5e1")
    axes[0].grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
    axes[0].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

    # Panel 2: Original vs Patch-Shuffled Accuracy
    x = np.arange(2)
    width = 0.34
    orig_vals = [results["cnn"]["orig_acc"], results["vit"]["orig_acc"]]
    shuf_vals = [results["cnn"]["shuf_acc"], results["vit"]["shuf_acc"]]
    b1 = axes[1].bar(x - width / 2, orig_vals, width, label="Original Test Set", color="#22c55e")
    b2 = axes[1].bar(x + width / 2, shuf_vals, width, label="Patch-Shuffled Test Set", color="#f43f5e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Model A (CNN)", "Model B (Mini-ViT)"], color="#f8fafc", fontweight="bold")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Test Accuracy: Original vs. Patch-Shuffled", color="#f8fafc", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Accuracy (%)", color="#cbd5e1")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.25, color="#94a3b8")
    axes[1].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%",
                     ha="center", va="bottom", color="#f8fafc", fontsize=9, fontweight="bold")

    # Panel 3: Accuracy Drop
    drops = [results["cnn"]["drop"], results["vit"]["drop"]]
    b3 = axes[2].bar(["Model A (CNN)", "Model B (Mini-ViT)"], drops, width=0.45, color=["#38bdf8", "#f472b6"])
    axes[2].set_title("Accuracy Drop (Delta %) Under Shuffling", color="#f8fafc", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Accuracy Drop (%)", color="#cbd5e1")
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.25, color="#94a3b8")
    for bar in b3:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:+.1f}%",
                     ha="center", va="bottom", color="#f8fafc", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        f"Lab 13 Empirical Benchmark (Seed={RANDOM_SEED}, Roll=42): Model A (CNN) vs. Model B (Mini-ViT)",
        color="#f8fafc", fontsize=13, fontweight="bold", y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(out_dir, "part1_training_and_accuracy_comparison.png")
    plt.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = "visualizations"
    os.makedirs(out_dir, exist_ok=True)

    print(f"=== Lab 13: ViT vs CNN | Roll No: 42 (d1={D1}, d2={D2}) | Seed: {RANDOM_SEED} | Device: {device} ===")
    x_train, y_train, x_test, y_test = load_cifar10_subset()
    x_test_shuffled = patch_shuffle_images(x_test, grid_size=4, seed=RANDOM_SEED)
    print(f"Dataset loaded: Train={x_train.shape}, Test={x_test.shape}, Shuffled Test={x_test_shuffled.shape}")

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=BATCH_SIZE, shuffle=True)

    # Model A: Standard CNN
    print("\n--- Training Model A (Standard CNN) ---")
    set_seed(RANDOM_SEED)
    cnn = StandardCNN(num_classes=len(CLASSES))
    cnn_params = count_parameters(cnn)
    cnn_hist, cnn_time = train_model(cnn, train_loader, lr=1e-3, epochs=EPOCHS, device=device)

    # Model B: Mini-ViT
    print("\n--- Training Model B (Mini-ViT) ---")
    set_seed(RANDOM_SEED)
    vit = MiniViT(img_size=32, patch_size=4, embed_dim=32, num_layers=2, num_heads=2, num_classes=len(CLASSES))
    vit_params = count_parameters(vit)
    vit_hist, vit_time = train_model(vit, train_loader, lr=2e-3, epochs=EPOCHS, device=device)

    # Evaluate both models
    cnn_orig_acc, cnn_orig_preds = evaluate_model(cnn, x_test, y_test, device)
    cnn_shuf_acc, cnn_shuf_preds = evaluate_model(cnn, x_test_shuffled, y_test, device)
    vit_orig_acc, vit_orig_preds = evaluate_model(vit, x_test, y_test, device)
    vit_shuf_acc, vit_shuf_preds = evaluate_model(vit, x_test_shuffled, y_test, device)

    results = {
        "seed": RANDOM_SEED,
        "d1": D1,
        "d2": D2,
        "cnn": {
            "params": cnn_params,
            "train_time_sec": round(cnn_time, 2),
            "orig_acc": round(cnn_orig_acc, 2),
            "shuf_acc": round(cnn_shuf_acc, 2),
            "drop": round(cnn_orig_acc - cnn_shuf_acc, 2),
        },
        "vit": {
            "params": vit_params,
            "train_time_sec": round(vit_time, 2),
            "orig_acc": round(vit_orig_acc, 2),
            "shuf_acc": round(vit_shuf_acc, 2),
            "drop": round(vit_orig_acc - vit_shuf_acc, 2),
        },
    }

    print("\n=== Required Results Table ===")
    print(f"{'Evaluation Metric':<38} | {'Model A (CNN)':<15} | {'Model B (Mini-ViT)':<18}")
    print("-" * 78)
    print(f"{'Total Trainable Parameters':<38} | {cnn_params:<15,} | {vit_params:<18,}")
    print(f"{'Training Time (10 Epochs)':<38} | {cnn_time:<14.2f}s | {vit_time:<17.2f}s")
    print(f"{'Accuracy on Original Test Set (%)':<38} | {cnn_orig_acc:<14.2f}% | {vit_orig_acc:<17.2f}%")
    print(f"{'Accuracy on Patch-Shuffled Test (%)':<38} | {cnn_shuf_acc:<14.2f}% | {vit_shuf_acc:<17.2f}%")
    print(f"{'Accuracy Drop (Delta %)':<38} | {results['cnn']['drop']:<14.2f}% | {results['vit']['drop']:<17.2f}%")

    with open(os.path.join(out_dir, "results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    generate_anime_explainer(vit, device, out_dir)
    generate_cifar_comparison(x_test, y_test, x_test_shuffled,
                              cnn_orig_preds, cnn_shuf_preds,
                              vit_orig_preds, vit_shuf_preds, out_dir)
    generate_metrics_dashboard(cnn_hist, vit_hist, results, out_dir)


if __name__ == "__main__":
    main()
