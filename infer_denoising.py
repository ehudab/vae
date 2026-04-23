import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image
import torch
from torchvision import transforms

from denoising_vae import (
    CORRUPTION_MODE,
    CORRUPTION_REGION,
    DEFAULT_LATENT_DIM,
    IMAGE_SIZE,
    MODEL_DIR,
    Decoder,
    Encoder,
    apply_corruption,
)
TEST_DIR = Path("dataset/image/sample_test")
# TEST_DIR = Path("dataset/image/test")
OUTPUT_DIR = Path("output/denoising_inference")
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def load_image(path: Path) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    with Image.open(path) as img:
        img = img.convert("L")
        return transform(img)


def load_models(device: torch.device, latent_dim: int):
    encoder_ckpt = torch.load(MODEL_DIR / "encoder.pt", map_location=device)
    decoder_ckpt = torch.load(MODEL_DIR / "decoder.pt", map_location=device)

    encoder = Encoder(latent_dim).to(device)
    decoder = Decoder(latent_dim).to(device)
    encoder.load_state_dict(encoder_ckpt["state_dict"])
    decoder.load_state_dict(decoder_ckpt["state_dict"])
    encoder.eval()
    decoder.eval()
    return encoder, decoder


def pick_test_image(index: int) -> Path:
    if not TEST_DIR.exists() or not TEST_DIR.is_dir():
        raise FileNotFoundError(f"Test folder not found: {TEST_DIR}")
    paths = sorted(p for p in TEST_DIR.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)
    if not paths:
        raise ValueError(f"No valid test images found in {TEST_DIR}")
    return paths[index % len(paths)]


def save_result(original: torch.Tensor, corrupted: torch.Tensor, reconstructed: torch.Tensor, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    panels = [
        (axes[0], original, "Original"),
        (axes[1], corrupted, "Corrupted"),
        (axes[2], reconstructed, "Reconstructed"),
    ]
    for ax, image, title in panels:
        ax.imshow(image.squeeze(0), cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def infer(index: int, latent_dim: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, decoder = load_models(device, latent_dim)
    image_path = pick_test_image(index)
    original = load_image(image_path)
    corrupted = apply_corruption(original.unsqueeze(0).to(device), CORRUPTION_MODE, CORRUPTION_REGION)
    with torch.no_grad():
        mu, _ = encoder(corrupted)
        reconstructed = decoder(mu).cpu().squeeze(0)
    save_result(original, corrupted.cpu().squeeze(0), reconstructed, OUTPUT_DIR / f"inference_{image_path.stem}.png")
    print(f"Saved inference result for {image_path} to {OUTPUT_DIR}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run denoising VAE inference on a test image")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--latent-dim", type=int, default=DEFAULT_LATENT_DIM)
    return parser.parse_args()


def main():
    args = parse_args()
    infer(args.index, args.latent_dim)


if __name__ == "__main__":
    main()
