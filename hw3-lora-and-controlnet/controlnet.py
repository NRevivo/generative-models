"""Part II: ControlNet on the class-conditioned DDPM of HW2. Your code goes at the top of the file: the zero
convolution, your ControlNet and the controlled DDPM. The given code is at the bottom, and the training
step and the sampler are given at the end of ControlledDDPM."""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from unet import ConditionalDenoisingUNet, ConvBlock
from cfg import CFGDDPM


# ── 2.2.1 Zero convolution ───────────────────────────────────────────────────

def zero_conv(in_channels: int, out_channels: int) -> nn.Conv2d:
    """A 1x1 convolution whose weight and bias are initialized to 0.

    Args:
        in_channels: int, number of input channels.
        out_channels: int, number of output channels.

    Returns:
        nn.Conv2d with kernel size 1 that outputs zeros at initialization.
    """
    conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


# ── 2.2.2 Your ControlNet ─────────────────────────────────────────────────────

class ControlNet(nn.Module):
    """Your ControlNet for the HW2 UNet, built on a trainable copy of (part of) the encoder of
    the frozen UNet. Every path from it into the base model must pass through a zero convolution."""

    def __init__(self, base_unet: ConditionalDenoisingUNet, num_hiddens: int, cond_channels: int = 1):
        """
        Args:
            base_unet: the (frozen) UNet of the base model.
            num_hiddens: int, its number of hidden channels (D in the notebook).
            cond_channels: int, number of channels of the condition image.
        """
        super().__init__()
        # Trainable copy of the encoder, starting from the weights of the base UNet
        self.conv1 = copy.deepcopy(base_unet.conv1)
        self.down1 = copy.deepcopy(base_unet.down1)
        self.down2 = copy.deepcopy(base_unet.down2)

        # The condition image: a small encoder and a zero convolution
        self.cond_block = ConvBlock(cond_channels, num_hiddens)
        self.zero_in = zero_conv(num_hiddens, num_hiddens)

        # One zero convolution for each skip connection of the UNet
        self.zero_h0 = zero_conv(num_hiddens, num_hiddens)
        self.zero_d1 = zero_conv(num_hiddens, num_hiddens)
        self.zero_d2 = zero_conv(2 * num_hiddens, 2 * num_hiddens)

        # The base may already be frozen, and then the copies are frozen too
        for p in self.parameters():
            p.requires_grad = True

    def forward(self, x_t: torch.Tensor, c_img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs the trainable encoder on the noisy image and the condition image. The time is not
        needed, because the encoder of the HW2 UNet does not use it (only the decoder does).

        Args:
            x_t: (N, 1, 28, 28) noisy images.
            c_img: (N, cond_channels, 28, 28) condition images.

        Returns:
            The residuals of the three skip connections (D = num_hiddens):
            (N, D, 28, 28), (N, D, 14, 14) and (N, 2D, 7, 7).
        """
        h0 = self.conv1(x_t) + self.zero_in(self.cond_block(c_img))
        d1 = self.down1(h0)
        d2 = self.down2(d1)
        return self.zero_h0(h0), self.zero_d1(d1), self.zero_d2(d2)

    def zero_convs(self) -> list[nn.Conv2d]:
        """Every zero convolution (made with zero_conv) on a path from your ControlNet into the base model.
        The ablation of 2.4.5 re-initializes them or removes them."""
        return [self.zero_h0, self.zero_d1, self.zero_d2]


# ── 2.2.2 Your ControlNet: the controlled DDPM ───────────────────────────────

class ControlledDDPM(nn.Module):
    """The frozen CFG DDPM of HW2 with a trainable ControlNet. Only the ControlNet is trained,
    and the base model always stays in eval mode."""

    def __init__(self, base: CFGDDPM, controlnet: ControlNet, p_uncond: float = 0.5):
        """
        Args:
            base: the class-conditioned DDPM (load_cfg_ddpm).
            controlnet: ControlNet built from base.unet.
            p_uncond: float, probability of replacing the class label by the empty label in training.
        """
        super().__init__()
        self.base, self.controlnet, self.p_uncond = base, controlnet, p_uncond
        for p in self.base.parameters():
            p.requires_grad = False
        self.base.eval()

    def train(self, mode: bool = True) -> 'ControlledDDPM':
        """model.train() / model.eval(): sets the mode of the ControlNet only. The base model stays in
        eval mode, so that its BatchNorm layers keep using (and never update) their running statistics."""
        self.training = mode
        self.controlnet.train(mode)
        self.base.eval()
        return self

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor, c_img: torch.Tensor,
                mask: torch.Tensor | None = None, control_scale: float = 1.0) -> torch.Tensor:
        """Predicts the noise epsilon_theta(x_t, t, c_t, c_I) with your ControlNet and the frozen base UNet.
        With control_scale = 0 it must give the prediction of the base model.

        Args:
            x_t: (N, 1, 28, 28) noisy images.
            t: (N, 1) int64 timestep indices (normalize them by self.base.num_ts, like CFGDDPM.forward).
            c: (N, num_classes) one-hot class vectors (a zero vector is the empty label).
            c_img: (N, cond_channels, 28, 28) condition images.
            mask: (N, 1) mask tensor. If not None, the label is dropped where mask == 0.
            control_scale: float, the control scale gamma.

        Returns:
            (N, 1, 28, 28) predicted noise.
        """
        unet = self.base.unet
        t_norm = (t + 1).float() / self.base.num_ts     # same normalization as CFGDDPM.forward
        if mask is not None:
            c = c * mask

        # The residuals of the ControlNet, scaled by gamma
        r_h0, r_d1, r_d2 = self.controlnet(x_t, c_img)
        r_h0 = control_scale * r_h0
        r_d1 = control_scale * r_d1
        r_d2 = control_scale * r_d2

        # Encoder of the frozen UNet (as in HW2)
        h0 = unet.conv1(x_t)
        d1 = unet.down1(h0)
        d2 = unet.down2(d1)

        # Time and class embeddings (as in HW2)
        t1 = unet.fc1(t_norm)[:, :, None, None]
        t2 = unet.fc2(t_norm)[:, :, None, None]
        c1 = unet.fc1_c(c)[:, :, None, None]
        c2 = unet.fc2_c(c)[:, :, None, None]

        # Decoder of the frozen UNet: each skip connection gets its residual
        unflatten = c1 * unet.unflatten(unet.flatten(d2)) + t1
        up1 = c2 * unet.up1(torch.cat([unflatten, d2 + r_d2], dim=1)) + t2
        up2 = unet.up2(torch.cat([up1, d1 + r_d1], dim=1))
        out = unet.conv2(torch.cat([up2, h0 + r_h0], dim=1))
        return unet.output(out)

    # Given methods: device, training step and sampler
    @property
    def device(self) -> torch.device:
        return self.base.device

    def training_step(self, x_0: torch.Tensor, labels: torch.Tensor, c_img: torch.Tensor) -> torch.Tensor:
        """L_simple = ||eps - eps_theta(x_t, t, c_t, c_I)||^2, with the class label replaced by the
        empty label with probability p_uncond (the ControlNet paper drops 50% of the text prompts,
        so that the ControlNet learns to read the content from the condition image).

        Args:
            x_0: (N, 1, 28, 28) clean images in [-1, 1].
            labels: (N,) int64 class labels.
            c_img: (N, cond_channels, 28, 28) condition images.

        Returns:
            (,) loss.
        """
        t = self.base.sample_timesteps(x_0.shape[0])
        eps = torch.randn_like(x_0)
        x_t = self.base.add_noise(x_0, t, eps)
        c = F.one_hot(labels, num_classes=self.base.num_classes).float()
        mask = (torch.rand(labels.shape[0], 1, device=x_0.device) >= self.p_uncond).float()
        return F.mse_loss(self(x_t, t, c, c_img, mask), eps)

    @torch.inference_mode()
    def sample(self, c_img: torch.Tensor, labels: torch.Tensor | None = None, guidance_scale: float = 1.0,
               control_scale: float = 1.0, seed: int | None = None) -> torch.Tensor:
        """The CFG sampler of HW2 (Algorithm 4) with the control. Both the conditional and the
        unconditional noise predictions get the control image.

        Args:
            c_img: (N, cond_channels, 28, 28) condition images, one sample per image.
            labels: (N,) int64 class labels, or None for the empty label (then guidance_scale is unused).
            guidance_scale: float, the CFG guidance scale s.
            control_scale: float, the control scale gamma (0 = the base model).
            seed: int or None, seed of the noise (same seed -> same noise).

        Returns:
            (N, 1, 28, 28) images with values in [0, 1].
        """
        was_training = self.training
        self.eval()
        base, n = self.base, c_img.shape[0]
        c_img = c_img.to(self.device)
        gen = torch.Generator(self.device).manual_seed(seed) if seed is not None else None
        c_empty = torch.zeros(n, base.num_classes, device=self.device)
        c_cond = None if labels is None else F.one_hot(labels.to(self.device), base.num_classes).float()
        x_t = torch.randn(n, *base.img_shape, device=self.device, generator=gen)
        for i in reversed(range(base.num_ts)):  # index i is timestep t = i + 1
            z = torch.randn(x_t.shape, device=self.device, generator=gen) if i > 0 else torch.zeros_like(x_t)
            t = torch.full((n, 1), i, device=self.device)
            with autocast(self.device):  # float16 on the GPU: about 2x faster
                eps_hat = self(x_t, t, c_empty, c_img, control_scale=control_scale).float()
                if c_cond is not None:
                    eps_cond = self(x_t, t, c_cond, c_img, control_scale=control_scale).float()
                    eps_hat = eps_hat + guidance_scale * (eps_cond - eps_hat)
            x_t = (x_t - (1 - base.alphas[i]) / torch.sqrt(1 - base.alpha_bars[i]) * eps_hat) / torch.sqrt(base.alphas[i]) \
                + torch.sqrt(base.betas[i]) * z
        self.train(was_training)
        return (x_t + 1) / 2  # back to [0, 1]


# ══ Given code (below) ═══════════════════════════════════════════════════════
# Everything below is given.

# Mixed precision (given)
def autocast(device: torch.device):
    """Mixed precision (float16) on the GPU, nothing on the CPU."""
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda')
