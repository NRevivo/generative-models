"""The abstract base class of the diffusion models of HW2 (HW2 Part 1.4). It was given in HW2, except
training_step: copy your HW2 code into its TODO."""
import torch
import torch.nn as nn


# Diffusion model base class (given)
class DiffusionModel(nn.Module):
    """Abstract base class of all the diffusion models of HW2: DDPM, CFGDDPM
    and FlowMatcher. It is never used directly. Each model subclasses it and implements the
    methods below that raise NotImplementedError, and train_model trains any of them through
    the same interface (on_epoch_start and training_step).

    The condition: forward and training_step accept optional extra inputs, *condition,
    which are passed on to the network unchanged. An unconditional model
    is a conditional model with an empty condition, epsilon_theta(x_t, t, ∅), so:
      * Unconditional models (DDPM, FlowMatcher) are called without a condition: it is empty.
      * The class-conditioned model (CFGDDPM) passes its class vectors and their mask.

    Notation: add_noise and calc_loss take the images and the noise. Each model uses its own
    names: DDPM uses x_0 for the images and eps for the noise, and Flow Matching
    uses x_1 for the images and x_0 for the noise.
    """

    def __init__(self, unet: nn.Module):
        super().__init__()
        self.unet = unet

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def on_epoch_start(self, epoch: int, num_epochs: int):
        """Called by train_model before each epoch (1, ..., num_epochs). Does nothing by
        default. A subclass can override it, e.g. to change its behavior during training."""
        pass

    def sample_timesteps(self, n: int) -> torch.Tensor:
        """Returns (n, 1) random timesteps, one for each image in the batch."""
        raise NotImplementedError

    def add_noise(self, images: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Returns the (N, C, H, W) noisy images x_t, given the clean images (N, C, H, W),
        the timesteps t (N, 1) and the noise (N, C, H, W)."""
        raise NotImplementedError

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, *condition) -> torch.Tensor:
        """Returns the network's (N, C, H, W) prediction for the noisy images x_t at
        timesteps t, given the condition (empty for unconditional models)."""
        raise NotImplementedError

    def calc_loss(self, pred: torch.Tensor, images: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Returns the (,) MSE loss between the prediction and its target."""
        raise NotImplementedError

    def sample(self, *args, **kwargs) -> torch.Tensor:
        """Generates (N, C, H, W) images with values in [0, 1]."""
        raise NotImplementedError

    def training_step(self, images: torch.Tensor, *condition) -> torch.Tensor:
        """One training step (Algorithm 1, without the gradient step), shared by all the
        models. It uses only the methods above, so each model trains with its own noise
        process and loss.

        Args:
            images: (N, C, H, W) clean images, mapped to [-1, 1] by train_model.
            *condition: optional extra inputs for forward. Empty for unconditional models.

        Returns:
            (,) loss.
        """
        t = self.sample_timesteps(images.shape[0])
        noise = torch.randn_like(images)
        x_t = self.add_noise(images, t, noise)
        pred = self(x_t, t, *condition)
        return self.calc_loss(pred, images, noise)
