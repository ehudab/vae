import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision import transforms

from vae import DEFAULT_LATENT_DIM, IMAGE_SIZE, IMAGE_VECTOR_SIZE, MODEL_DIR, Decoder

OUTPUT_DIR = Path("output/generated_samples")
DEFAULT_NUM_SAMPLES = 16
DEFAULT_SEED = 0


def load_decoder(device: torch.device, latent_dim: int) -> Decoder:
    checkpoint = torch.load(MODEL_DIR / "decoder.pt", map_location=device)
    decoder = Decoder(latent_dim).to(device)
    decoder.load_state_dict(checkpoint["state_dict"])
    decoder.eval()
    return decoder


def save_grid(images: torch.Tensor, out_path: Path):
    count = images.size(0)
    cols = 4
    rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < count:
            ax.imshow(images[i].squeeze(0), cmap="gray")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate(num_samples: int, latent_dim: int, seed: int):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decoder = load_decoder(device, latent_dim)
    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim, device=device)
        generated = decoder(z).cpu()
    save_grid(generated, OUTPUT_DIR / "generated.png")
    print(f"Saved generated samples to {OUTPUT_DIR / 'generated.png'}")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate novel samples from a saved VAE decoder")
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--latent-dim", type=int, default=DEFAULT_LATENT_DIM)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    generate(args.num_samples, args.latent_dim, args.seed)


if __name__ == "__main__":
    main()
