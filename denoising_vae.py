import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# Editable defaults for quick experiments.
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 128
DEFAULT_LR = 1e-3
DEFAULT_LATENT_DIM = 32
DEFAULT_BETA = 1.0
DEFAULT_SAMPLE_COUNT = 8
IMAGE_SIZE = 128
IMAGE_VECTOR_SIZE = IMAGE_SIZE * IMAGE_SIZE
TRAIN_DATASET_DIR = Path("dataset/image/train")
TEST_DATASET_DIR = Path("dataset/image/test")
OUTPUT_DIR = Path("output/denoising_vae_images")
MODEL_DIR = Path("output/denoising_vae_models")
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# Two simple controls for corruption behavior.
CORRUPTION_MODE = "crop"  # "noise" or "crop"
CORRUPTION_REGION = "center"  # "center", "left", "right", "top", "bottom", "random"


class LocalImageDataset(Dataset):
    def __init__(self, root_dir: Path, transform: transforms.Compose):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = sorted(
            p for p in root_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.image_paths[idx]
        with Image.open(path) as img:
            img = img.convert("L")
            return self.transform(img)


class Encoder(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Flatten(),
            nn.Linear(IMAGE_VECTOR_SIZE, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(128, latent_dim)
        self.logvar_head = nn.Linear(128, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        mu = self.mu_head(features)
        logvar = self.logvar_head(features)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, IMAGE_VECTOR_SIZE),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).view(-1, 1, IMAGE_SIZE, IMAGE_SIZE)


def get_loaders(batch_size: int):
    if not TRAIN_DATASET_DIR.exists() or not TRAIN_DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Local train dataset folder not found: {TRAIN_DATASET_DIR}")
    if not TEST_DATASET_DIR.exists() or not TEST_DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Local test dataset folder not found: {TEST_DATASET_DIR}")

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    dataset = LocalImageDataset(TRAIN_DATASET_DIR, transform)
    if len(dataset) == 0:
        raise ValueError(f"No valid image files found in {TRAIN_DATASET_DIR}")

    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_dataset = LocalImageDataset(TEST_DATASET_DIR, transform)
    if len(test_dataset) == 0:
        raise ValueError(f"No valid image files found in {TEST_DATASET_DIR}")

    preview_size = min(DEFAULT_SAMPLE_COUNT, len(test_dataset))
    preview_loader = DataLoader(test_dataset, batch_size=preview_size, shuffle=False, num_workers=0)
    sample_images = next(iter(preview_loader))
    return train_loader, sample_images


def save_models(encoder: nn.Module, decoder: nn.Module, latent_dim: int):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": encoder.state_dict(), "latent_dim": latent_dim}, MODEL_DIR / "encoder.pt")
    torch.save(
        {
            "state_dict": decoder.state_dict(),
            "latent_dim": latent_dim,
            "image_size": IMAGE_SIZE,
            "corruption_mode": CORRUPTION_MODE,
            "corruption_region": CORRUPTION_REGION,
        },
        MODEL_DIR / "decoder.pt",
    )


def _choose_region(region: str) -> str:
    if region != "random":
        return region
    options = ["center", "left", "right", "top", "bottom"]
    return options[torch.randint(0, len(options), (1,)).item()]


def _region_mask(batch_size: int, h: int, w: int, region: str, device: torch.device) -> torch.Tensor:
    mask = torch.zeros((batch_size, 1, h, w), device=device)

    for i in range(batch_size):
        current = _choose_region(region)
        if current == "center":
            mask[i, :, h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = 1.0
        elif current == "left":
            mask[i, :, :, : w // 2] = 1.0
        elif current == "right":
            mask[i, :, :, w // 2 :] = 1.0
        elif current == "top":
            mask[i, :, : h // 2, :] = 1.0
        elif current == "bottom":
            mask[i, :, h // 2 :, :] = 1.0
        else:
            raise ValueError(f"Unsupported CORRUPTION_REGION: {current}")

    return mask


def apply_corruption(images: torch.Tensor, mode: str, region: str) -> torch.Tensor:
    if mode not in {"noise", "crop"}:
        raise ValueError("CORRUPTION_MODE must be 'noise' or 'crop'")

    _, _, h, w = images.shape
    mask = _region_mask(images.size(0), h, w, region, images.device)

    if mode == "noise":
        noise = torch.randn_like(images) * 0.2
        corrupted = images + noise * mask
        return torch.clamp(corrupted, 0.0, 1.0)

    # crop mode: zero-out selected region.
    return images * (1.0 - mask)


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


def vae_loss(
    reconstructions: torch.Tensor,
    targets: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
):
    recon_loss = nn.functional.mse_loss(reconstructions, targets, reduction="sum")
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    total = recon_loss + beta * kl_loss
    return total, recon_loss, kl_loss


def save_comparison(
    epoch: int,
    encoder: nn.Module,
    decoder: nn.Module,
    clean_images: torch.Tensor,
    device: torch.device,
    out_dir: Path,
):
    encoder.eval()
    decoder.eval()

    with torch.no_grad():
        x_original = clean_images.to(device)
        x_corrupted = apply_corruption(x_original, CORRUPTION_MODE, CORRUPTION_REGION)
        mu, _ = encoder(x_corrupted)
        y_hat = decoder(mu).cpu()
        x_original = x_original.cpu()
        x_corrupted = x_corrupted.cpu()

    rows = x_original.size(0)
    fig, axes = plt.subplots(rows, 3, figsize=(6, rows * 2))
    if rows == 1:
        axes = [axes]

    for row in range(rows):
        ax_orig, ax_corrupt, ax_recon = axes[row]
        ax_orig.imshow(x_original[row].squeeze(0), cmap="gray")
        ax_orig.set_title("x-original")
        ax_orig.axis("off")

        ax_corrupt.imshow(x_corrupted[row].squeeze(0), cmap="gray")
        ax_corrupt.set_title("x-cropped/noised")
        ax_corrupt.axis("off")

        ax_recon.imshow(y_hat[row].squeeze(0), cmap="gray")
        ax_recon.set_title("y^")
        ax_recon.axis("off")

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f"Epoch {epoch} - {CORRUPTION_MODE} @ {CORRUPTION_REGION}")
    fig.tight_layout()
    fig.savefig(out_dir / f"epoch_{epoch:03d}.png", bbox_inches="tight")
    plt.close(fig)


def train(epochs: int, batch_size: int, lr: float, latent_dim: int, beta: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, sample_images = get_loaders(batch_size)
    encoder = Encoder(latent_dim).to(device)
    decoder = Decoder(latent_dim).to(device)
    params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = optim.Adam(params, lr=lr)
    out_dir = OUTPUT_DIR

    for epoch in range(1, epochs + 1):
        encoder.train()
        decoder.train()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0

        for clean_images in train_loader:
            clean_images = clean_images.to(device)
            x_corrupted = apply_corruption(clean_images, CORRUPTION_MODE, CORRUPTION_REGION)

            optimizer.zero_grad()
            mu, logvar = encoder(x_corrupted)
            z = reparameterize(mu, logvar)
            y_hat = decoder(z)
            loss, recon_loss, kl_loss = vae_loss(y_hat, clean_images, mu, logvar, beta)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()

        dataset_size = len(train_loader.dataset)
        avg_loss = total_loss / dataset_size
        avg_recon = total_recon / dataset_size
        avg_kl = total_kl / dataset_size
        print(
            f"Epoch {epoch:03d}/{epochs} - loss: {avg_loss:.6f} - recon: {avg_recon:.6f} - kl: {avg_kl:.6f}"
        )

        if epoch == 1 or epoch % 10 == 0:
            save_comparison(epoch, encoder, decoder, sample_images, device, out_dir)
            print(f"Saved comparison image to {out_dir / f'epoch_{epoch:03d}.png'}")

        save_models(encoder, decoder, latent_dim)


def parse_args():
    parser = argparse.ArgumentParser(description="Denoising/Inpainting Variational Autoencoder")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--latent-dim", type=int, default=DEFAULT_LATENT_DIM)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    return parser.parse_args()


def main():
    args = parse_args()
    train(args.epochs, args.batch_size, args.lr, args.latent_dim, args.beta)


if __name__ == "__main__":
    main()
