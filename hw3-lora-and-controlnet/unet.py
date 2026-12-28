"""Your HW2 UNet (HW2 Parts 1.1-1.3 and 2.1). Copy your HW2 code into the TODOs.

Keep the class names and the signatures. In DenoisingUNet and ConditionalDenoisingUNet, also keep the attribute
names listed in their __init__: the ControlNet uses the blocks of your UNet by these names. Inside the small
blocks (Conv to FCBlock) the names are up to you."""
import torch
import torch.nn as nn


class Conv(nn.Module):
    """
    A convolutional layer that doesn't change the image resolution, only the
    channel dimension. The layer consists of Conv2D(3, 1, 1) followed by BN and GELU.
    """
    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels (int): The number of input channels
            out_channels (int): The number of output channels
        """
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_channels, H, W) input tensor.

        Returns:
            (N, out_channels, H, W) output tensor.
        """
        return self.layer(x)


class DownConv(nn.Module):
    """
    A convolutional layer that downsamples the tensor by 2.
    The layer consists of Conv2D(3, 2, 1) followed by BN and GELU.
    """
    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels (int): The number of input channels
            out_channels (int): The number of output channels
        """
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_channels, H, W) input tensor.

        Returns:
            (N, out_channels, H/2, W/2) output tensor.
        """
        return self.layer(x)


class UpConv(nn.Module):
    """
    A convolutional layer that upsamples the tensor by 2.
    The layer consists of ConvTranspose2D(4, 2, 1) followed by BN and GELU.
    """
    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels (int): The number of input channels
            out_channels (int): The number of output channels
        """
        super().__init__()
        self.layer = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_channels, H, W) input tensor.

        Returns:
            (N, out_channels, H*2, W*2) output tensor.
        """
        return self.layer(x)


class Flatten(nn.Module):
    """
    Average pooling layer that flattens a size x size tensor into a 1x1 tensor.
    The layer consists of AvgPool(size) followed by GELU.
    """
    def __init__(self, size: int):
        """
        Args:
            size (int): The height and width of the input tensor
        """
        super().__init__()
        self.layer = nn.Sequential(
            nn.AvgPool2d(kernel_size=size),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, size, size) input tensor.

        Returns:
            (N, C, 1, 1) output tensor.
        """
        return self.layer(x)


class Unflatten(nn.Module):
    """
    Convolutional layer that unflattens/upsamples a 1x1 tensor into a size x size tensor.
    The layer consists of ConvTranspose2D(size, size, 0) followed by BN and GELU.
    """
    def __init__(self, in_channels: int, size: int):
        """
        Args:
            in_channels (int): The number of input channels
            size (int): The height and width of the output tensor
        """
        super().__init__()
        self.layer = nn.Sequential(
            nn.ConvTranspose2d(in_channels, in_channels, kernel_size=size, stride=size, padding=0),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_channels, 1, 1) input tensor.

        Returns:
            (N, in_channels, size, size) output tensor.
        """
        return self.layer(x)


class FC(nn.Module):
    """
    Fully-connected layer, consisting of Linear followed by GELU.
    """
    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels (int): The number of input channels
            out_channels (int): The number of output channels
        """
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_channels) input tensor.

        Returns:
            (N, out_channels) output tensor.
        """
        return self.layer(x)


class ConvBlock(nn.Module):
    """
    Two consecutive Conv ops. Note that it has the same input and output shape as Conv.
    """
    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels (int): The number of input channels
            out_channels (int): The number of output channels
        """
        super().__init__()
        self.block = nn.Sequential(
            Conv(in_channels, out_channels),
            Conv(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_channels, H, W) input tensor.

        Returns:
            (N, out_channels, H, W) output tensor.
        """
        return self.block(x)


class DownBlock(nn.Module):
    """
    DownConv followed by ConvBlock. Note that it has the same input and output
    shape as DownConv.
    """
    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels (int): The number of input channels
            out_channels (int): The number of output channels
        """
        super().__init__()
        self.block = nn.Sequential(
            DownConv(in_channels, out_channels),
            ConvBlock(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_channels, H, W) input tensor.

        Returns:
            (N, out_channels, H/2, W/2) output tensor.
        """
        return self.block(x)


class UpBlock(nn.Module):
    """
    UpConv followed by ConvBlock. Note that it has the same input and output
    shape as UpConv.
    """
    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels (int): The number of input channels
            out_channels (int): The number of output channels
        """
        super().__init__()
        self.block = nn.Sequential(
            UpConv(in_channels, out_channels),
            ConvBlock(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_channels, H, W) input tensor.

        Returns:
            (N, out_channels, H*2, W*2) output tensor.
        """
        return self.block(x)


class FCBlock(nn.Module):
    """
    Fully-connected block, consisting of FC followed by Linear. Note that it has
    the same input and output shape as FC.
    """
    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels (int): The number of input channels
            out_channels (int): The number of output channels
        """
        super().__init__()
        self.block = nn.Sequential(
            FC(in_channels, out_channels),
            nn.Linear(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_channels) input tensor.

        Returns:
            (N, out_channels) output tensor.
        """
        return self.block(x)


class DenoisingUNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_hiddens: int,
        img_size: int,
    ):
        """
        Args:
            in_channels (int): The number of image channels (1 for MNIST)
            num_hiddens (int): The number of hidden channels
            img_size (int): The image height and width (28 for MNIST)
        """
        super().__init__()
        self.img_size = img_size
        self.num_hiddens = num_hiddens
        bottleneck_size = img_size // 4

        self.conv1 = ConvBlock(in_channels, num_hiddens)
        self.down1 = DownBlock(num_hiddens, num_hiddens)
        self.down2 = DownBlock(num_hiddens, 2 * num_hiddens)
        self.flatten = Flatten(bottleneck_size)
        self.unflatten = Unflatten(2 * num_hiddens, bottleneck_size)

        self.fc1 = FCBlock(1, 2 * num_hiddens)
        self.fc2 = FCBlock(1, num_hiddens)

        self.up1 = UpBlock(4 * num_hiddens, num_hiddens)
        self.up2 = UpBlock(2 * num_hiddens, num_hiddens)
        self.conv2 = ConvBlock(2 * num_hiddens, num_hiddens)
        self.output = nn.Conv2d(num_hiddens, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (N, C, H, W) input tensor.
            t: (N, 1) normalized time tensor.

        Returns:
            (N, C, H, W) output tensor.
        """
        assert x.shape[-2:] == (self.img_size, self.img_size), f"Expect input shape to be ({self.img_size}, {self.img_size})."
        return self._denoise(x, t)

    def _denoise(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c1: torch.Tensor | None = None,
        c2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The whole UNet pass, shared with ConditionalDenoisingUNet. Without c1 and c2 it is the
        unconditional UNet. With them it is the class-conditioned UNet of HW2 Part 2.1:
        unflatten = c1 * unflatten + t1 and up1 = c2 * up1 + t2.

        Args:
            x: (N, C, H, W) input tensor.
            t: (N, 1) normalized time tensor.
            c1: optional (N, 2 * num_hiddens, 1, 1) scale for the unflatten output.
            c2: optional (N, num_hiddens, 1, 1) scale for the up1 output.

        Returns:
            (N, C, H, W) output tensor.
        """
        h0 = self.conv1(x)
        d1 = self.down1(h0)
        d2 = self.down2(d1)
        unflatten = self.unflatten(self.flatten(d2))

        # Class scales are optional: without them this is the unconditional UNet
        if c1 is not None:
            unflatten = c1 * unflatten
        unflatten = unflatten + self.fc1(t)[:, :, None, None]

        up1 = self.up1(torch.cat([unflatten, d2], dim=1))
        if c2 is not None:
            up1 = c2 * up1
        up1 = up1 + self.fc2(t)[:, :, None, None]

        up2 = self.up2(torch.cat([up1, d1], dim=1))
        out = self.conv2(torch.cat([up2, h0], dim=1))
        return self.output(out)


class ConditionalDenoisingUNet(DenoisingUNet):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_hiddens: int,
        img_size: int,
    ):
        super().__init__(in_channels, num_hiddens, img_size)
        self.fc1_c = FCBlock(num_classes, 2 * num_hiddens)
        self.fc2_c = FCBlock(num_classes, num_hiddens)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (N, C, H, W) input tensor.
            c: (N, num_classes) float condition tensor.
            t: (N, 1) normalized time tensor.
            mask: (N, 1) mask tensor. If not None, mask out condition when mask == 0.

        Returns:
            (N, C, H, W) output tensor.
        """
        assert x.shape[-2:] == (self.img_size, self.img_size), f"Expect input shape to be ({self.img_size}, {self.img_size})."
        if mask is not None:
            c = c * mask.to(c.dtype)
        c1 = self.fc1_c(c)[:, :, None, None]
        c2 = self.fc2_c(c)[:, :, None, None]
        return self._denoise(x, t, c1, c2)
