"""Setup, data and plotting helpers shared by both HW3 notebooks. Given."""
import os
from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


device = torch.device(os.environ.get('HW3_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))

# SMOKE=1 runs every loop for a few steps only, to check that the whole notebook runs (results are meaningless).
SMOKE = os.environ.get('SMOKE', '0') not in ('', '0')

# Folder that torchvision downloads MNIST to.
DATA_ROOT = os.environ.get('HW3_DATA_ROOT', './data')


def seed_all(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def find_file(path: str) -> str:
    """Returns path if it exists, else ../path (the course files live one folder up when you run
    the solved and student notebooks side by side). Returns path unchanged if neither exists."""
    for candidate in (path, os.path.join('..', path)):
        if os.path.exists(candidate):
            return candidate
    return path


# Plotting (given)
def show_images(images: torch.Tensor, title: str, titles: list[str] | None = None,
                row_labels: list[str] | None = None, ncols: int = 10):
    """Shows (N, C, H, W) images with values in [0, 1] in a grid, with optional
    titles per image and labels per row."""
    images = images.detach().float().cpu().clamp(0, 1)
    nrows = (len(images) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.2 * ncols, 1.3 * nrows + 0.5), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines[:].set_visible(False)
        if i < len(images):
            ax.imshow(images[i].permute(1, 2, 0).squeeze(-1).numpy(), cmap='gray', vmin=0, vmax=1)
            if titles is not None:
                ax.set_title(titles[i], fontsize=8)
        if row_labels is not None and i % ncols == 0:
            ax.set_ylabel(row_labels[i // ncols])
    fig.suptitle(title)
    plt.tight_layout(); plt.show()


def show_examples(data: SimpleNamespace, per_class: int = 2, max_classes: int = 26):
    """Shows per_class training images of each class of data (from load_mnist or load_emnist_letters)."""
    labels = torch.as_tensor(data.train_data.targets)
    classes = list(range(min(len(data.class_names), max_classes)))
    idx = [torch.nonzero(labels == k).flatten()[j].item() for j in range(per_class) for k in classes]
    show_images(torch.stack([data.train_data[i][0] for i in idx]), f'{data.name} training images {data.img_shape}',
                titles=[data.class_names[k] for k in classes] + [''] * (len(idx) - len(classes)), ncols=len(classes))


# Data (given)
class ImageDataset(torch.utils.data.Dataset):
    """(N, H, W) uint8 images and (N,) int64 labels as a dataset of ((1, H, W) float images
    in [0, 1], int label) pairs, like torchvision's MNIST with ToTensor. The raw tensors
    are .data and .targets, and the class names .classes."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, classes: list[str]):
        self.data, self.targets, self.classes = images, labels, classes

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, i: int):
        return self.data[i].unsqueeze(0).float() / 255, int(self.targets[i])


def load_mnist() -> SimpleNamespace:
    """Loads MNIST (downloading it to DATA_ROOT if needed).

    Returns:
        SimpleNamespace with name, train_data, test_data (ImageDataset), img_shape (1, 28, 28)
        and class_names ('0'..'9').
    """
    splits = []
    for is_train in (True, False):
        ds = MNIST(root=DATA_ROOT, train=is_train, download=True)
        splits.append(ImageDataset(ds.data, ds.targets.long(), [str(k) for k in range(10)]))
    train, test = splits
    return SimpleNamespace(name='MNIST', train_data=train, test_data=test, img_shape=(1, 28, 28),
                           class_names=train.classes)


EMNIST_LETTERS_PATH = 'data/emnist_letters.pt'


def load_emnist_letters(path: str = EMNIST_LETTERS_PATH) -> SimpleNamespace:
    """Loads EMNIST letters (26 classes 'a'..'z', upper and lower case merged).

    Uses the course file at path (or ../path) if it exists: a class-balanced subset with
    1000 training and 300 test images per letter. Otherwise downloads the full EMNIST with
    torchvision to DATA_ROOT (about 0.5 GB) and fixes its orientation (the raw images are
    transposed) and labels (1..26 -> 0..25).

    Returns:
        SimpleNamespace with name, train_data, test_data (ImageDataset), img_shape (1, 28, 28)
        and class_names.
    """
    classes = [chr(ord('a') + k) for k in range(26)]
    found = find_file(path)
    if os.path.exists(found):
        d = torch.load(found)
        train = ImageDataset(d['train_images'], d['train_labels'], d['classes'])
        test = ImageDataset(d['test_images'], d['test_labels'], d['classes'])
        print(f'EMNIST letters: loaded {found} ({len(train)} train / {len(test)} test images)')
    else:
        from torchvision.datasets import EMNIST
        print(f'EMNIST letters: {path} not found, downloading EMNIST with torchvision to {DATA_ROOT} ...')
        splits = []
        for is_train in (True, False):
            ds = EMNIST(root=DATA_ROOT, split='letters', train=is_train, download=True)
            splits.append(ImageDataset(ds.data.transpose(-1, -2).contiguous(), ds.targets.long() - 1, classes))
        train, test = splits
        print(f'EMNIST letters: downloaded ({len(train)} train / {len(test)} test images)')
    return SimpleNamespace(name='EMNIST letters', train_data=train, test_data=test,
                           img_shape=(1, 28, 28), class_names=train.classes)


# Letter / digit evaluator: saved by Notebook 1 (1.3.8), loaded by Notebook 2 (given).
# HW3_EVALUATOR_PATH can point it elsewhere (used by the course's test runs).
LETTER_EVALUATOR_PATH = os.environ.get('HW3_EVALUATOR_PATH', 'checkpoints/vit_letters_lora.pt')


class LetterEvaluator(nn.Module):
    """The ViT of Notebook 1 with its LoRA adapter and two heads: adapter on + letter head
    classifies letters, adapter off + MNIST head classifies digits (hot-swapping)."""

    def __init__(self, backbone: nn.Module, letter_head: nn.Linear, mnist_head: nn.Linear,
                 letter_names: list[str], digit_names: list[str]):
        super().__init__()
        self.backbone, self.letter_head, self.mnist_head = backbone, letter_head, mnist_head
        self.letter_names, self.digit_names = letter_names, digit_names

    @torch.no_grad()
    def letters(self, images: torch.Tensor) -> torch.Tensor:
        """(N, 1, 28, 28) images in [0, 1] -> (N, 26) letter logits (adapter on)."""
        from attention_lora import set_lora_enabled
        set_lora_enabled(self.backbone, True)
        return self.letter_head(self.backbone(images))

    @torch.no_grad()
    def digits(self, images: torch.Tensor) -> torch.Tensor:
        """(N, 1, 28, 28) images in [0, 1] -> (N, 10) digit logits (adapter off: the MNIST model)."""
        from attention_lora import set_lora_enabled
        set_lora_enabled(self.backbone, False)
        logits = self.mnist_head(self.backbone(images))
        set_lora_enabled(self.backbone, True)
        return logits


def load_letter_evaluator(path: str = LETTER_EVALUATOR_PATH, map_location: torch.device = device) -> LetterEvaluator:
    """Loads the evaluator that Notebook 1 saved (1.3.8), with your attention_lora.py. Returns it in eval mode."""
    from attention_lora import ViTConfig, ViTBackbone, inject_lora  # imported here: Notebook 1 code
    ckpt = torch.load(find_file(path), map_location=map_location)
    cfg = ViTConfig(**ckpt['vit_config'])
    backbone = ViTBackbone(cfg)
    inject_lora(backbone, r=ckpt['lora_rank'], alpha=ckpt['lora_alpha'])
    backbone.load_state_dict(ckpt['backbone'])
    heads = []
    for key, names in (('letter_head', 'letter_names'), ('mnist_head', 'digit_names')):
        head = nn.Linear(cfg.d_model, len(ckpt[names]))
        head.load_state_dict(ckpt[key])
        heads.append(head)
    evaluator = LetterEvaluator(backbone, *heads, ckpt['letter_names'], ckpt['digit_names'])
    return evaluator.to(map_location).eval()


# Your HW2 model (given)
# HW3_CFG_DDPM_PATH can point it elsewhere (used by the course's test runs).
CFG_DDPM_PATH = os.environ.get('HW3_CFG_DDPM_PATH', 'checkpoints/mnist_cfg_ddpm.pt')


def load_cfg_ddpm(path: str = CFG_DDPM_PATH, map_location: torch.device = device):
    """Loads your class-conditioned DDPM of HW2, saved by save_cfg_ddpm (hw2_training.py) in the format
    {'state_dict', 'hparams', 'img_shape', 'class_names'}. The model is built with make_cfg_ddpm from your
    cfg.py.

    Args:
        path: path of the checkpoint (../path is tried too).
        map_location: device to load the model on.

    Returns:
        CFGDDPM in eval mode, with its hyperparameters as .hparams, its image shape as
        .img_shape and its class names as .class_names.
    """
    from cfg import make_cfg_ddpm  # imported here: cfg.py imports this module
    ckpt = torch.load(find_file(path), map_location=map_location)
    data = SimpleNamespace(img_shape=tuple(ckpt['img_shape']), class_names=list(ckpt['class_names']))
    model = make_cfg_ddpm(data, ckpt['hparams'])
    model.load_state_dict(ckpt['state_dict'])
    model.to(map_location).eval()
    model.hparams, model.img_shape, model.class_names = ckpt['hparams'], data.img_shape, data.class_names
    return model
