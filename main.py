import os

import torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image

from utils import MNISTDataset, forward_process


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = MNISTDataset(root="data/mnist", train=True, download=True)
    train_loader = DataLoader(
        train_dataset, batch_size=128, shuffle=True, num_workers=2, pin_memory=True
    )

    os.makedirs("out", exist_ok=True)

    imgs, _ = next(iter(train_loader))
    imgs = imgs.to(device)

    # Essayez quelques pas de bruit pour inspection visuelle
    T = 1000
    steps = [0, 50, 200, 400, 600, 800, 999]

    with torch.no_grad():
        for s in steps:
            t = torch.full((imgs.size(0),), s, device=device, dtype=torch.long)
            x_t = forward_process(imgs, t, T=T)

            # Sauvegarde une grille des 64 premières images
            grid = make_grid(
                x_t[:64].cpu(), nrow=8, normalize=True
            )  # normalize=True pour visualiser proprement
            save_image(grid, f"out/mnist_forward_t{s}.png")

    print(
        "Grilles sauvegardées dans ./out :",
        ", ".join([f"mnist_forward_t{s}.png" for s in steps]),
    )


if __name__ == "__main__":
    main()
