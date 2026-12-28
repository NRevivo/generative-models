"""Parts 1-3: attention, LoRA and the Vision Transformer. Implement the TODOs in Parts 1 and 2
(the top of the file). The given code is at the bottom: the ViT blocks of 1.3 and small LoRA helpers."""
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 1.1 Attention ────────────────────────────────────────────────────────────

def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V, for every batch element and head.

    Args:
        q, k, v: (N, H, T, d_k) queries, keys and values of T tokens in H heads.

    Returns:
        out: (N, H, T, d_k) attended values.
        attn: (N, H, T, T) attention weights. attn[n, h, i] is the distribution of query i
            over the T keys (each row sums to 1).
    """
    d_k = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)   # (N, H, T, T)
    attn = torch.softmax(scores, dim=-1)                # each row sums to 1
    out = attn @ v                                      # (N, H, T, d_k)
    return out, attn


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention: project the tokens to queries, keys and values, split them
    into n_heads heads of size d_k = d_model / n_heads, attend in each head, merge the heads
    and project the result.

    The attention weights of the latest forward pass are kept in self.last_attn (detached),
    for the attention maps of 1.3.7.
    """

    def __init__(self, d_model: int, n_heads: int):
        """
        Args:
            d_model: int, token embedding size.
            n_heads: int, number of heads (must divide d_model).
        """
        super().__init__()
        assert d_model % n_heads == 0, 'n_heads must divide d_model'
        self.d_model, self.n_heads, self.d_k = d_model, n_heads, d_model // n_heads
        self.last_attn = None
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        """(N, T, d_model) -> (N, n_heads, T, d_k)."""
        N, T, _ = x.shape
        x = x.reshape(N, T, self.n_heads, self.d_k)
        return x.transpose(1, 2)

    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        """(N, n_heads, T, d_k) -> (N, T, d_model), the inverse of _split."""
        N, _, T, _ = x.shape
        x = x.transpose(1, 2)                           # (N, T, n_heads, d_k)
        return x.reshape(N, T, self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, T, d_model) token embeddings.

        Returns:
            (N, T, d_model) output embeddings.
        """
        q = self._split(self.w_q(x))
        k = self._split(self.w_k(x))
        v = self._split(self.w_v(x))
        out, attn = scaled_dot_product_attention(q, k, v)
        self.last_attn = attn.detach()
        return self.w_o(self._merge(out))


# ── 1.2 LoRA ─────────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    """LoRA around a frozen nn.Linear with weight W0 of shape (d, k) (d outputs, k inputs):

        y = W0 x + b + (alpha / r) * A B x,    A: (d, r),  B: (r, k)

    A starts as N(0, init_std^2) noise and B as zeros, so A B = 0 and the layer starts exactly
    as the base layer. The update is added only while self.enabled is True and the layer is not
    merged (merge folds it into W0).
    """

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0, init_std: float = 0.01):
        """
        Args:
            base: nn.Linear to adapt. Kept as self.base and frozen.
            r: int, the rank.
            alpha: float, the scaling gain. The update is scaled by alpha / r.
            init_std: float, standard deviation of the initial A.
        """
        super().__init__()
        self.base, self.r, self.alpha = base, r, alpha
        self.scaling = alpha / r
        self.enabled, self.merged = True, False
        d, k = base.weight.shape
        # The pretrained layer stays frozen
        for p in self.base.parameters():
            p.requires_grad = False

        # Only A and B are trained. B = 0, so the update A B starts at 0
        device = base.weight.device
        self.A = nn.Parameter(torch.randn(d, r, device=device) * init_std)
        self.B = nn.Parameter(torch.zeros(r, k, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., k) inputs.

        Returns:
            (..., d) the base output, plus the scaled low-rank update if enabled and not merged.
        """
        out = self.base(x)
        if self.enabled and not self.merged:
            Bx = x @ self.B.T                           # (..., r)
            ABx = Bx @ self.A.T                         # (..., d)
            out = out + self.scaling * ABx
        return out

    @torch.no_grad()
    def merge(self):
        """Folds the update into the base weight (W0 <- W0 + (alpha / r) A B), so inference costs
        nothing extra. Does nothing if already merged."""
        if not self.merged:
            self.base.weight += self.scaling * (self.A @ self.B)
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        """Undoes merge. Does nothing if not merged."""
        if self.merged:
            self.base.weight -= self.scaling * (self.A @ self.B)
            self.merged = False


def inject_lora(backbone: nn.Module, r: int = 4, alpha: float = 8.0,
                targets: tuple[str, ...] = ('w_q', 'w_v')) -> list[nn.Parameter]:
    """Freezes the backbone and wraps the target projections of every MultiHeadSelfAttention in
    a LoRALinear (modifies the backbone in place).

    Args:
        backbone: the module to adapt (e.g. a ViTBackbone).
        r, alpha: the rank and the scaling gain of every LoRALinear.
        targets: names of the nn.Linear attributes to wrap.

    Returns:
        list of the new LoRA parameters (the A and B of every wrapper).
    """
    # Freeze the whole backbone
    for p in backbone.parameters():
        p.requires_grad = False

    lora_params = []
    for module in list(backbone.modules()):
        if not isinstance(module, MultiHeadSelfAttention):
            continue
        for name in targets:
            layer = getattr(module, name)
            if isinstance(layer, LoRALinear):           # already adapted: take the original layer
                layer = layer.base
            lora_layer = LoRALinear(layer, r=r, alpha=alpha)
            setattr(module, name, lora_layer)
            lora_params += [lora_layer.A, lora_layer.B]
    return lora_params


# ══ Given code (below) ═══════════════════════════════════════════════════════
# Everything below is given.

# ── 1.3 Vision Transformer (given) ──────────────────────────────────────────

@dataclass
class ViTConfig:
    d_model: int = 96       # token embedding size
    n_heads: int = 4        # attention heads
    d_ff: int = 192         # hidden size of the feed-forward block
    n_layers: int = 3       # encoder layers
    patch: int = 7          # patch size: a 28x28 image is a 4x4 grid of 16 patches
    img_size: int = 28


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PatchEmbed(nn.Module):
    """Splits the image into non-overlapping patch x patch patches and embeds each one linearly
    (a Conv2d with kernel size = stride = patch)."""

    def __init__(self, d_model: int, patch: int, img_size: int, in_channels: int = 1):
        super().__init__()
        assert img_size % patch == 0
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=patch, stride=patch)
        self.n_patches = (img_size // patch) ** 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(N, C, H, W) -> (N, n_patches, d_model)."""
        return self.proj(x).flatten(2).transpose(1, 2)


class EncoderLayer(nn.Module):
    """Self-attention and a feed-forward block, each with a residual connection and LayerNorm."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.attn(x))
        return self.norm2(x + self.ff(x))


class ViTBackbone(nn.Module):
    """The shared feature extractor that LoRA adapts: patchify, prepend a learnable [CLS] token,
    add positional embeddings, run the encoder layers and return the final [CLS] embedding.
    It takes images with values in [0, 1] and normalizes them itself."""

    MEAN, STD = 0.1307, 0.3081  # MNIST pixel statistics

    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg.d_model, cfg.patch, cfg.img_size)
        self.cls = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, self.patch_embed.n_patches + 1, cfg.d_model) * 0.02)
        self.layers = nn.ModuleList([EncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """(N, 1, 28, 28) images in [0, 1] -> (N, d_model) [CLS] embeddings."""
        x = self.patch_embed((images - self.MEAN) / self.STD)    # (N, P, d)
        cls = self.cls.expand(x.shape[0], -1, -1)                # (N, 1, d)
        x = torch.cat([cls, x], dim=1) + self.pos                # (N, P + 1, d)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)[:, 0]


class ViTClassifier(nn.Module):
    """A backbone and a linear classification head on its [CLS] embedding. Each task has its own
    head (the label sets differ), while the backbone is shared."""

    def __init__(self, cfg: ViTConfig, n_classes: int, backbone: ViTBackbone | None = None):
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone if backbone is not None else ViTBackbone(cfg)
        self.head = nn.Linear(cfg.d_model, n_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """(N, 1, 28, 28) images in [0, 1] -> (N, n_classes) logits."""
        return self.head(self.backbone(images))


# LoRA helpers (given)
def lora_modules(model: nn.Module) -> list[LoRALinear]:
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def set_lora_enabled(model: nn.Module, enabled: bool):
    """Turns every LoRA adapter of model on or off (the evaluator of 1.3.8 turns them off for digits)."""
    for m in lora_modules(model):
        m.enabled = enabled


def count_params(params) -> int:
    return sum(p.numel() for p in params)
