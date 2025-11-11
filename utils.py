from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import Dataset


class MNISTDataset(Dataset):
    def __init__(
        self,
        root: Path = Path("data/mnist"),
        train: bool = True,
        download: bool = True,
        transform: Optional[Callable] = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        ),
    ):
        self.dataset = datasets.MNIST(
            root=root, train=train, download=download, transform=transform
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img, label = self.dataset[index]
        return img, label


@torch.no_grad()
def forward_process(
    x_0: torch.Tensor,
    t: torch.Tensor,
    beta_1: float = 1e-4,
    beta_T: float = 0.02,
    T: int = 1000,
):
    """
    Forward process of the diffusion model.

    Parameters:
        x_0 : Batch of initial images (B, C, H, W)
        t : Tensor of time steps (B,)
        beta_1 : initial beta (float)
        beta_T : final beta (float)
        T : number of time steps (int)

    Returns:
        x_t : Batch of noisy images at time t (B, C, H, W)
    """
    device, dtype = x_0.device, x_0.dtype
    B = x_0.size(0)

    betas = torch.linspace(beta_1, beta_T, T, device=device, dtype=dtype)
    alphas = 1 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)  # (T,)

    t = t.long().clamp_(0, T - 1)
    alpha_bar_t = alpha_bar.gather(0, t).view(B, 1, 1, 1)

    eps_t = torch.randn_like(x_0)
    x_t = (
        torch.sqrt(alpha_bar_t) * x_0
        + torch.sqrt(torch.clamp(1 - alpha_bar_t, min=1e-20)) * eps_t
    )
    return x_t, eps_t


def ddpm_loss(
    model,
    x_0: torch.Tensor,
    t: torch.Tensor,
    y: Optional[torch.Tensor] = None,
    beta_1: float = 1e-4,
    beta_T: float = 0.02,
    T: int = 1000,
    p_uncond: float = 0.1,
):
    x_t, eps_t = forward_process(x_0, t, beta_1=beta_1, beta_T=beta_T, T=T)

    if y is None:
        y_drop = None
    else:
        y = y.to(x_0.device, dtype=torch.long)
        null_id = getattr(
            model,
            "null_label_id",
            None,
        )
        if null_id is None:
            raise ValueError("Model Must define 'null_label_id' for CFG training.")
        # dropout
        keep = torch.rand_like(y.float()) > p_uncond
        y_drop = torch.where(keep, y, torch.full_like(y, null_id))

    eps_theta_t = model(x_t, t, y_drop)  # shape (B,C,H,W)
    return F.mse_loss(eps_theta_t, eps_t, reduction="mean")


@torch.no_grad()
def ddpm_sampler(
    model,
    x_T: torch.Tensor,
    y: Optional[torch.Tensor] = None,
    guidance_scale: float = 0.0,  # 0.0 = unchanged behavior. Random generation
    beta_1: float = 1e-4,
    beta_T: float = 0.02,
    T: int = 1000,
):
    device, dtype = x_T.device, x_T.dtype
    B = x_T.size(0)

    if y is not None:
        y = y.to(device, dtype=torch.long)

    betas = torch.linspace(beta_1, beta_T, T, device=device, dtype=dtype)  # (T,)
    alphas = 1.0 - betas  # (T,)
    alpha_bars = torch.cumprod(alphas, dim=0)  # (T,)

    x_t = x_T  # we start with pure noise

    for t in reversed(range(T)):  # [T-1 .. 0]
        beta_t = betas[t]  # 0-D tensor
        alpha_t = alphas[t]
        alpha_bar_t = alpha_bars[t]
        alpha_bar_tm1 = (
            alpha_bars[t - 1]
            if t > 0
            else torch.tensor(1.0, device=device, dtype=dtype)
        )

        # predicted noise
        t_in = torch.full((B,), t, device=device, dtype=torch.long)

        if (y is None) or (guidance_scale == 0.0):
            # Unconditional or guidance deactivated
            eps_theta = model(x_t, t_in, None)  # (B,C,H,W) ;
        else:
            # Classifier-Free Guidance: double batch uncond/cond
            if not hasattr(model, "null_label_id"):
                raise ValueError("Model must define 'null_label_id' for CFG.")

            y_uncond = torch.full_like(y, model.null_label_id)

            x_input = torch.cat([x_t, x_t], dim=0)
            t_input = torch.cat([t_in, t_in], dim=0)
            y_input = torch.cat([y_uncond, y], dim=0)

            eps_both = model(x_input, t_input, y_input)  # (2B,C,H,W)
            eps_uncond, eps_cond = torch.chunk(eps_both, 2, dim=0)
            eps_theta = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

        mu_t = (1.0 / torch.sqrt(alpha_t)) * (
            x_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * eps_theta
        )

        # Posterior Variance tilde_beta_t
        tilde_beta_t = beta_t * (1.0 - alpha_bar_tm1) / (1.0 - alpha_bar_t)
        if t > 0:
            z = torch.randn_like(x_t)
            x_t = mu_t + torch.sqrt(torch.clamp(tilde_beta_t, min=1e-20)) * z
        else:
            x_t = mu_t  # sigma_0 = 0

    return x_t
