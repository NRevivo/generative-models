"""Your HW2 DDPM (HW2 Part 1.4): the schedule and the model. Copy your HW2 code into the TODOs and keep the
names and the signatures. The unconditional sampler of HW2 is not needed here."""
import torch
import torch.nn.functional as F
from helpers import device
from unet import DenoisingUNet
from diffusion import DiffusionModel


def ddpm_schedule(beta1: float, beta2: float, num_ts: int, device: torch.device = device) -> dict:
    """Constants for DDPM training and sampling.

    Args:
        beta1: float, starting beta value.
        beta2: float, ending beta value.
        num_ts: int, number of timesteps.
        device: device to place the returned tensors on.

    Returns:
        dict of (num_ts,) tensors, where index i holds the value for timestep
        t = i + 1. Keys:
            betas: linear schedule of betas from beta1 to beta2.
            alphas: 1 - betas.
            alpha_bars: cumulative product of alphas.
    """
    assert beta1 < beta2 < 1.0, "Expect beta1 < beta2 < 1.0."
    betas = torch.linspace(beta1, beta2, num_ts, device=device)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return {
        'betas': betas,
        'alphas': alphas,
        'alpha_bars': alpha_bars,
    }


class DDPM(DiffusionModel):
    """DDPM (Algorithms 1 and 2). The schedule tensors are stored as self.betas,
    self.alphas and self.alpha_bars, where index i holds the value for timestep t = i + 1."""

    def __init__(self, unet: DenoisingUNet, schedule: dict):
        """
        Args:
            unet: DenoisingUNet that predicts the noise.
            schedule: dict from ddpm_schedule.
        """
        super().__init__(unet)
        self.num_ts = len(schedule['betas'])
        for name, values in schedule.items():
            self.register_buffer(name, values)  # buffers move to the GPU together with the model

    def sample_timesteps(self, n: int) -> torch.Tensor:
        """
        Returns:
            (n, 1) int64 tensor of timestep indices, uniform in {0, ..., num_ts - 1}
            (index i is timestep t = i + 1).
        """
        return torch.randint(0, self.num_ts, (n, 1), device=self.device, dtype=torch.int64)

    def add_noise(self, x_0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Computes x_t as in Algorithm 1.

        Args:
            x_0: (N, C, H, W) clean images.
            t: (N, 1) int64 timestep indices.
            eps: (N, C, H, W) noise.

        Returns:
            (N, C, H, W) noisy images x_t.
        """
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1, 1)
        return torch.sqrt(alpha_bar_t) * x_0 + torch.sqrt(1.0 - alpha_bar_t) * eps

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predicts the noise. The UNet receives the timestep normalized by num_ts.

        Args:
            x_t: (N, C, H, W) noisy images.
            t: (N, 1) int64 timestep indices.

        Returns:
            (N, C, H, W) predicted noise.
        """
        t_norm = (t + 1).float() / self.num_ts
        return self.unet(x_t, t_norm)

    def calc_loss(self, pred: torch.Tensor, x_0: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (N, C, H, W) predicted noise.
            x_0: (N, C, H, W) clean images.
            eps: (N, C, H, W) true noise.

        Returns:
            (,) MSE loss.
        """
        return F.mse_loss(pred, eps)
