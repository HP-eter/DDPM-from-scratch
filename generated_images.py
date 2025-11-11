from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image

from model import SimpleUnet
from utils import ddpm_sampler


def denorm_mnist(
    x: torch.Tensor, DATASET_MEAN: float = 0.1307, DATASET_STD: float = 0.3081
) -> torch.Tensor:
    # from normalized space back to [0,1]
    return (x * DATASET_STD + DATASET_MEAN).clamp(0.0, 1.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # I/O
    out_dir = Path("out/generated_images")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path("checkpoints/best_model.pt")

    # Sampling config
    T = 1000
    beta_1 = 1e-4
    beta_T = 0.02
    num_images = 64
    nrow = 8
    seed = 42

    torch.manual_seed(seed)

    # Model
    model = SimpleUnet().to(device)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Sample
    with torch.no_grad():
        x_T = torch.randn(num_images, 1, 28, 28, device=device)
        samples = ddpm_sampler(
            model,
            x_T,
            beta_1=beta_1,
            beta_T=beta_T,
            T=T,
        )

    # Denormalize to [0,1] for saving
    samples = denorm_mnist(samples)

    # Save grid
    grid = make_grid(samples, nrow=nrow)
    grid_path = out_dir / "mnist_ddpm_grid.png"
    save_image(grid, grid_path)

    # Save individual images
    for i, img in enumerate(samples, start=1):
        save_image(img, out_dir / f"sample_{i:03d}.png")

    print(f"Saved grid: {grid_path}")
    print(f"Saved {num_images} images to: {out_dir}")


if __name__ == "__main__":
    main()
