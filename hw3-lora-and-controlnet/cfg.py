"""Your HW2 class-conditioned DDPM with classifier-free guidance (HW2 Part 2.2). Copy your HW2 code into the
TODOs and keep the names and the signatures."""
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from unet import ConditionalDenoisingUNet
from ddpm import DDPM, ddpm_schedule


class CFGDDPM(DDPM):
    """DDPM with classifier-free guidance (Algorithms 3 and 4). The schedule,
    sample_timesteps, add_noise and calc_loss are inherited from DDPM. Its condition is the
    one-hot class vectors and their mask (see DiffusionModel)."""

    def __init__(self, unet: ConditionalDenoisingUNet, schedule: dict, num_classes: int,
                 finetune_p_uncond: float, finetune_fraction: float):
        """
        Args:
            unet: ConditionalDenoisingUNet that predicts the noise.
            schedule: dict from ddpm_schedule.
            num_classes: int, number of classes.
            finetune_p_uncond: float, probability of dropping a label in Step 2 of the training.
            finetune_fraction: float, last fraction of the epochs used for Step 2.
        """
        super().__init__(unet, schedule)
        self.num_classes = num_classes
        self.finetune_p_uncond = finetune_p_uncond
        self.finetune_fraction = finetune_fraction
        self.p_uncond = 0.0  # current probability of dropping a label, set by on_epoch_start

    def on_epoch_start(self, epoch: int, num_epochs: int):
        """Given. Training has two stages: Step 1 trains the model conditionally,
        and Step 2 (the last finetune_fraction of the epochs) fine-tunes it with the empty
        label finetune_p_uncond of the time."""
        self.p_uncond = self.finetune_p_uncond if epoch > num_epochs * (1 - self.finetune_fraction) else 0.0

    def training_step(self, x_0: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Algorithm 3 (without the gradient step): the training step of DiffusionModel,
        with the class condition. Each label is dropped (replaced by the empty label) with
        probability self.p_uncond.

        Args:
            x_0: (N, C, H, W) clean images, mapped to [-1, 1] by train_model.
            labels: (N,) int64 class labels.

        Returns:
            (,) loss.
        """
        c = F.one_hot(labels, num_classes=self.num_classes).float()
        mask = (torch.rand((x_0.shape[0], 1), device=self.device) >= self.p_uncond).float()
        return super().training_step(x_0, c, mask)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        c: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predicts the noise given the class condition. The UNet receives the timestep
        normalized by num_ts.

        Args:
            x_t: (N, C, H, W) noisy images.
            t: (N, 1) int64 timestep indices.
            c: (N, num_classes) one-hot class vectors. A zero vector is the empty label.
            mask: (N, 1) mask tensor. If not None, the label is dropped where mask == 0.

        Returns:
            (N, C, H, W) predicted noise.
        """
        t_norm = (t + 1).float() / self.num_ts
        return self.unet(x_t, c, t_norm, mask)

    @torch.inference_mode()
    def sample(
        self,
        c: torch.Tensor,
        img_shape: tuple[int, int, int],
        guidance_scale: float,
    ) -> torch.Tensor:
        """Algorithm 4, with sigma_t = sqrt(beta_t).

        Args:
            c: (N,) int64 class labels, one generated image per label.
            img_shape: (C, H, W) shape of the generated images.
            guidance_scale: float, the guidance scale s.

        Returns:
            (N, C, H, W) images with values in [0, 1].
        """
        self.eval()
        batch_size = c.shape[0]
        c_onehot = F.one_hot(c.to(self.device), num_classes=self.num_classes).float()
        c_uncond = torch.zeros_like(c_onehot)
        x = torch.randn((batch_size, *img_shape), device=self.device)
        for idx in reversed(range(self.num_ts)):
            t = torch.full((batch_size, 1), idx, device=self.device, dtype=torch.int64)
            eps_cond = self(x, t, c_onehot)
            eps_uncond = self(x, t, c_uncond)
            eps_hat = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            beta_t = self.betas[idx]
            alpha_t = self.alphas[idx]
            alpha_bar_t = self.alpha_bars[idx]
            z = torch.randn_like(x) if idx > 0 else torch.zeros_like(x)
            x = (1.0 / torch.sqrt(alpha_t)) * (x - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)) * eps_hat) + torch.sqrt(beta_t) * z
        return (x + 1.0) / 2.0


# Builds a class-conditioned DDPM from its hyperparameters (given)
def make_cfg_ddpm(data: SimpleNamespace, hp: dict) -> CFGDDPM:
    """Builds a class-conditioned DDPM for the images and classes of data from hp."""
    num_classes = len(data.class_names)
    unet = ConditionalDenoisingUNet(in_channels=data.img_shape[0], num_classes=num_classes,
                                    num_hiddens=hp['num_hiddens'], img_size=data.img_shape[1])
    return CFGDDPM(unet, ddpm_schedule(*hp['betas'], hp['num_ts']), num_classes=num_classes,
                   finetune_p_uncond=hp['finetune_p_uncond'], finetune_fraction=hp['finetune_fraction'])
