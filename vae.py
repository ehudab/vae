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
OUTPUT_DIR = Path("output/vae_images")
MODEL_DIR = Path("output/vae_models")
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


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
        {"state_dict": decoder.state_dict(), "latent_dim": latent_dim, "image_size": IMAGE_SIZE},
        MODEL_DIR / "decoder.pt",
    )


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


def vae_loss(reconstructions: torch.Tensor, images: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float):
    recon_loss = nn.functional.mse_loss(reconstructions, images, reduction="sum")
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    total = recon_loss + beta * kl_loss
    return total, recon_loss, kl_loss


def save_comparison(epoch: int, encoder: nn.Module, decoder: nn.Module, images: torch.Tensor, device: torch.device, out_dir: Path):
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        originals = images.to(device)
        mu, _ = encoder(originals)
        reconstructions = decoder(mu).cpu()
        originals = originals.cpu()

    rows = originals.size(0)
    fig, axes = plt.subplots(rows, 2, figsize=(4, rows * 2))
    if rows == 1:
        axes = [axes]

    for row in range(rows):
        left_ax, right_ax = axes[row]
        left_ax.imshow(originals[row].squeeze(0), cmap="gray")
        left_ax.set_title("Original")
        left_ax.axis("off")
        right_ax.imshow(reconstructions[row].squeeze(0), cmap="gray")
        right_ax.set_title("Reconstructed")
        right_ax.axis("off")

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f"Epoch {epoch}")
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

        for images in train_loader:
            images = images.to(device)
            optimizer.zero_grad()
            mu, logvar = encoder(images)
            z = reparameterize(mu, logvar)
            reconstructions = decoder(z)
            loss, recon_loss, kl_loss = vae_loss(reconstructions, images, mu, logvar, beta)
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
    parser = argparse.ArgumentParser(description="Simple local-image variational autoencoder")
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