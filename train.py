import os
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, random_split
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from model import SimpleUnet
from utils import MNISTDataset, ddpm_loss


class EarlyStopping:
    def __init__(self, patience=5, ckpt_path="checkpoints/mnist_model.pt"):
        self.patience = patience
        self.best = float("inf")
        self.count = 0
        self.ckpt_path = ckpt_path
        Path(self.ckpt_path).parent.mkdir(parents=True, exist_ok=True)

    def step(self, val_loss, model):
        improved = val_loss < self.best
        if improved:
            self.best = val_loss
            self.count = 0
            torch.save(model.state_dict(), self.ckpt_path)
        else:
            self.count += 1
        return not improved and self.count >= self.patience


def train(
    model,
    train_loader,
    val_loader,
    device,
    epochs=100,
    lr=1e-4,
    T=1000,
    warmup_ratio=0.1,
    ckpt_path="checkpoints/best_model.pt",
):
    model.to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    total_steps = epochs * len(train_loader)
    warmup_steps = int(warmup_ratio * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    stopper = EarlyStopping(patience=5, ckpt_path=ckpt_path)

    for epoch in range(1, epochs + 1):
        # -------- Train --------
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        running = 0.0
        steps = 0

        for imgs, labels in pbar:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            t = torch.randint(0, T, (imgs.size(0),), device=device, dtype=torch.long)
            loss = ddpm_loss(model, imgs, t, y=labels, T=T, p_uncond=0.1)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

            steps += 1
            running += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{running/steps:.4f}")

        # -------- Val --------
        model.eval()
        val_loss = 0.0
        n = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                t = torch.randint(
                    0, T, (imgs.size(0),), device=device, dtype=torch.long
                )
                # No dropouts in val
                loss = ddpm_loss(model, imgs, t, y=labels, T=T, p_uncond=0.0)
                b = imgs.size(0)
                val_loss += loss.item() * b
                n += b
        val_loss /= max(n, 1)

        stop = stopper.step(val_loss, model)
        print(f"[Epoch {epoch}] val_loss={val_loss:.4f} | best={stopper.best:.4f}")
        model.train()

        if stop:
            print("Early stopping déclenché.")
            break

    print(f"Modèle sauvegardé: {stopper.ckpt_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_train = MNISTDataset(root=Path("data/mnist"), train=True, download=True)
    ds_test = MNISTDataset(root=Path("data/mnist"), train=False, download=True)
    full_ds = ConcatDataset([ds_train, ds_test])

    # split 90/10
    val_ratio = 0.1
    val_len = int(len(full_ds) * val_ratio)
    train_len = len(full_ds) - val_len
    train_ds, val_ds = random_split(full_ds, [train_len, val_len])

    train_loader = DataLoader(
        train_ds,
        batch_size=128,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=256,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    model = SimpleUnet()

    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=100,
        lr=1e-4,
        T=1000,
        warmup_ratio=0.1,
        ckpt_path="checkpoints/mnist_model_cfg.pt",
    )


if __name__ == "__main__":
    main()
