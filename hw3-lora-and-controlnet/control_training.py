"""Control images, training, evaluation and plotting for the ControlNet notebook. Given."""
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from helpers import device, SMOKE, seed_all
from controlnet import ControlNet, ControlledDDPM, autocast


# ── Control images (given) ────────────────────────────────────────────────────

def skeletons(images: torch.Tensor, threshold: int = 100) -> torch.Tensor:
    """1-pixel-wide skeletons of the strokes (the base of the scribbles).

    Args:
        images: (N, 28, 28) uint8 images.

    Returns:
        (N, 1, 28, 28) float maps in {0, 1}.
    """
    sk = [skeletonize(im > threshold) for im in images.cpu().numpy()]
    return torch.from_numpy(np.stack(sk)).float().unsqueeze(1)


# Hand-drawn scribbles: strokes as lists of (x, y) points on the 28x28 grid.
SCRIBBLE_STROKES = {
    'star':   [[(14, 4), (17, 12), (25, 12), (19, 17), (21, 25), (14, 20), (7, 25), (9, 17), (3, 12), (11, 12), (14, 4)]],
    'heart':  [[(14, 23), (5, 14), (5, 9), (8, 6), (11, 6), (14, 10), (17, 6), (20, 6), (23, 9), (23, 14), (14, 23)]],
    'house':  [[(7, 24), (7, 13), (14, 5), (21, 13), (21, 24), (7, 24)], [(12, 24), (12, 18), (16, 18), (16, 24)]],
    'spiral': [[(14, 14), (16, 14), (16, 17), (12, 17), (11, 12), (17, 10), (20, 15), (18, 21), (10, 21), (7, 14),
                (10, 7), (18, 6), (23, 11), (23, 19)]],
    'smile':  [[(8, 17), (10, 20), (14, 22), (18, 20), (20, 17)], [(10, 9), (10, 11)], [(18, 9), (18, 11)]],
    'arrow':  [[(5, 14), (23, 14)], [(17, 8), (23, 14), (17, 20)]],
    'H':      [[(8, 5), (8, 23)], [(20, 5), (20, 23)], [(8, 14), (20, 14)]],
    'Z':      [[(7, 6), (21, 6), (7, 22), (21, 22)]],
}


def draw_scribbles(strokes: dict = SCRIBBLE_STROKES, thickness: int = 1) -> tuple[torch.Tensor, list[str]]:
    """Renders strokes (name -> list of polylines) as (N, 1, 28, 28) float images in {0, 1}.
    Returns the images and their names. Add your own drawings to a copy of SCRIBBLE_STROKES."""
    images = []
    for lines in strokes.values():
        canvas = np.zeros((28, 28), np.uint8)
        for line in lines:
            cv2.polylines(canvas, [np.array(line, np.int32)], isClosed=False, color=255, thickness=thickness)
        images.append(canvas)
    return torch.from_numpy(np.stack(images)).float().div(255).unsqueeze(1), list(strokes)


def load_scribble(path: str) -> torch.Tensor:
    """Loads your own drawing (any image file, dark strokes on a light background or the opposite)
    as a (1, 1, 28, 28) scribble in {0, 1}, thinned to 1 pixel."""
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im.mean() > 127:
        im = 255 - im                                        # white strokes on black, like MNIST
    im = cv2.resize(im, (28, 28), interpolation=cv2.INTER_AREA)
    return skeletons(torch.from_numpy(im)[None], threshold=60)


# ── Training data ─────────────────────────────────────────────────────────────

class ControlTask:
    """Training images in [-1, 1], their labels and their cached skeletons, on the GPU. The condition of a
    training image is its skeleton, the same kind of scribble as at test time."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor):
        """
        Args:
            images: (N, 28, 28) uint8 images.
            labels: (N,) int64 labels.
        """
        t0 = time.time()
        self.cond = skeletons(images).to(device)
        self.x = images.unsqueeze(1).float().div(255).mul(2).sub(1).to(device)
        self.y = torch.as_tensor(labels).long().to(device)
        print(f'ControlTask: {len(self.y)} images, skeletons computed in {time.time() - t0:.1f}s')

    def __len__(self) -> int:
        return len(self.y)

    def condition(self, idx: torch.Tensor) -> torch.Tensor:
        """The (len(idx), 1, 28, 28) scribbles of the images idx."""
        return self.cond[idx]

    def batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, len(self.y), (batch_size,), device=device)
        return self.x[idx], self.y[idx], self.condition(idx)


def condition_images(images: torch.Tensor) -> torch.Tensor:
    """The test-time scribbles of (N, 28, 28) uint8 images, on the device: their clean skeletons, as if the
    strokes were traced by hand."""
    return skeletons(images).to(device)


def eval_subset(data, per_class: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    """The first per_class test images of every class of data (from load_emnist_letters or load_mnist),
    sorted by class. Returns (N, 28, 28) uint8 images and (N,) labels."""
    y = torch.as_tensor(data.test_data.targets)
    idx = torch.cat([torch.nonzero(y == k).flatten()[:per_class] for k in range(len(data.class_names))])
    return data.test_data.data[idx], y[idx]


def train_controlnet(model: ControlledDDPM, task: ControlTask, steps: int, lr: float = 1e-4,
                     batch_size: int = 64, log_every: int | None = None, callback=None,
                     callback_steps: list[int] = ()) -> list[float]:
    """Trains the ControlNet of model (only its parameters) with Adam on random minibatches of task,
    in mixed precision on the GPU. Calls callback(model, step) at each step in callback_steps (step 0 =
    before training). With SMOKE=1 it runs 5 steps. Returns the losses."""
    steps = 5 if SMOKE else steps
    opt = torch.optim.Adam(model.controlnet.parameters(), lr=lr)
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')
    losses, t0 = [], time.time()
    if callback is not None and 0 in callback_steps:
        callback(model, 0)
    model.train()
    for step in range(1, steps + 1):
        x, y, c_img = task.batch(batch_size)
        with autocast(device):
            loss = model.training_step(x, y, c_img)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        losses.append(loss.item())
        if log_every and (step % log_every == 0 or step == steps):
            print(f'step {step:5d} | loss {np.mean(losses[-log_every:]):.4f} | {time.time() - t0:.0f}s')
        if callback is not None and step in callback_steps:
            callback(model, step)
            model.train()
    model.eval()
    return losses


class ProbeLogger:
    """A callback for train_controlnet: generates samples for the fixed scribbles c_img (with the same
    noise every time) and records them."""

    def __init__(self, c_img: torch.Tensor, seed: int = 0):
        self.c_img, self.seed = c_img.to(device), seed
        self.steps, self.samples = [], []

    def __call__(self, model: ControlledDDPM, step: int):
        self.steps.append(step)
        self.samples.append(model.sample(self.c_img, seed=self.seed).cpu())

    def show(self, steps: list[int] | None = None, n: int = 10, title: str = 'Probe samples during training'):
        steps = [s for s in (steps or self.steps) if s in self.steps]
        rows = [self.c_img[:n]] + [self.samples[self.steps.index(s)][:n] for s in steps]
        show_rows(rows, ['scribble'] + [f'step {s}' for s in steps], title)


def set_connection_init(controlnet: ControlNet, mode: str):
    """For the ablation, on the zero convolutions of controlnet.zero_convs(): 'zero' keeps them, 'random'
    re-initializes them like a standard convolution (PyTorch's default random init), and 'none' removes them.
    A removed convolution is replaced by the identity, so its input goes into the base model directly. A zero
    convolution that changes the number of channels cannot be removed, so 'none' gives it the random init."""
    assert mode in ('zero', 'random', 'none')
    if mode == 'zero':
        return
    parents = {id(child): (parent, name) for parent in controlnet.modules() for name, child in parent.named_children()}
    for conv in controlnet.zero_convs():
        if mode == 'none' and conv.in_channels == conv.out_channels:
            parent, name = parents[id(conv)]
            setattr(parent, name, nn.Identity())
        else:
            conv.reset_parameters()


# ── Metrics (given) ───────────────────────────────────────────────────────────

def to_uint8(images: torch.Tensor) -> torch.Tensor:
    """(N, 1, 28, 28) images in [0, 1] -> (N, 28, 28) uint8."""
    return images.detach().clamp(0, 1).mul(255).round().byte().squeeze(1).cpu()


def edge_f1(pred: torch.Tensor, target: torch.Tensor, tol: int = 1) -> torch.Tensor:
    """F1 score of two binary edge maps with a tolerance: a predicted edge pixel counts as correct
    if a target edge pixel is within tol pixels (and vice versa for the recall).

    Args:
        pred, target: (N, 1, H, W) maps in {0, 1}.
        tol: int, tolerance in pixels.

    Returns:
        (N,) F1 scores (0 when either map is empty).
    """
    pred, target = pred.float(), target.float().to(pred.device)
    k = 2 * tol + 1
    near_target = F.max_pool2d(target, k, stride=1, padding=tol)
    near_pred = F.max_pool2d(pred, k, stride=1, padding=tol)
    precision = (pred * near_target).sum((1, 2, 3)) / pred.sum((1, 2, 3)).clamp(min=1)
    recall = (target * near_pred).sum((1, 2, 3)) / target.sum((1, 2, 3)).clamp(min=1)
    return 2 * precision * recall / (precision + recall).clamp(min=1e-8)


def alignment(samples: torch.Tensor, c_img: torch.Tensor) -> torch.Tensor:
    """How well (N, 1, 28, 28) samples in [0, 1] follow their scribbles: the F1 score, with a tolerance of
    1 pixel, between the scribble and the skeleton of the sample. Returns (N,) scores."""
    return edge_f1(skeletons(to_uint8(samples)), c_img, tol=1)


def diversity(samples: torch.Tensor) -> float:
    """samples: (S, N, 1, 28, 28), S seeds for each of N conditions. Returns the pixel standard
    deviation across the seeds, averaged over the pixels and the conditions."""
    return samples.std(0).mean().item()


@torch.no_grad()
def evaluate_control(model: ControlledDDPM, evaluator, images: torch.Tensor, labels: torch.Tensor,
                     n_seeds: int = 4, n_div: int = 26, seed: int = 1) -> tuple[dict, torch.Tensor]:
    """Generates one sample (empty label) from the scribble of each of the (N, 28, 28) uint8 letter images
    and evaluates them. Returns the samples and a dict with:
        letter accuracy: accuracy of evaluator.letters on the samples (the labels are the letters),
        alignment: mean alignment with the scribbles,
        diversity: diversity of n_seeds samples for each of n_div of the scribbles."""
    c_img = condition_images(images)
    samples = model.sample(c_img, seed=seed)
    sub = torch.linspace(0, len(images) - 1, n_div).long()
    repeated = model.sample(c_img[sub].repeat(n_seeds, 1, 1, 1), seed=seed + 1)
    results = {
        'letter accuracy': (evaluator.letters(samples).argmax(-1).cpu() == labels).float().mean().item(),
        'alignment': alignment(samples, c_img).mean().item(),
        'diversity': diversity(repeated.view(n_seeds, n_div, *c_img.shape[1:])),
    }
    return results, samples


# ── Experiments of Parts 2 to 4 (given) ───────────────────────────────────────

def new_controlled_ddpm(base, p_uncond: float = 0.5, connection: str = 'zero') -> ControlledDDPM:
    """A ControlledDDPM with a new ControlNet built from base.unet. connection is the init of the output
    connections (see set_connection_init): 'zero' (the ControlNet default), 'random' or 'none'."""
    controlnet = ControlNet(base.unet, base.hparams['num_hiddens'])
    if connection != 'zero':
        set_connection_init(controlnet, connection)
    return ControlledDDPM(base, controlnet, p_uncond=p_uncond).to(device)


def show_condition_examples(digits: torch.Tensor, letters: torch.Tensor):
    """Shows (N, 28, 28) uint8 digits and letters with their skeletons."""
    for name, imgs in (('MNIST', digits), ('EMNIST letters', letters)):
        show_rows([imgs.unsqueeze(1).float() / 255, skeletons(imgs)], ['image', 'skeleton'], f'{name}: skeletons')


def print_results(results: dict):
    for k, v in results.items():
        print(f'{k:<22s} {v:.3f}')


def show_samples(model: ControlledDDPM, images: torch.Tensor, title: str, n_seeds: int = 3):
    """Shows (N, 28, 28) uint8 letters, their scribbles and samples from n_seeds seeds."""
    cond = condition_images(images)
    show_rows([images.unsqueeze(1).float() / 255, cond] + [model.sample(cond, seed=s) for s in range(n_seeds)],
              ['real letter', 'scribble'] + [f'seed {s}' for s in range(n_seeds)], title)


def show_drawn_samples(model: ControlledDDPM, scribbles: torch.Tensor, names: list[str], n_seeds: int = 3):
    """Shows (N, 1, 28, 28) scribbles and samples from n_seeds seeds."""
    show_rows([scribbles] + [model.sample(scribbles, seed=s) for s in range(n_seeds)],
              ['scribble'] + [f'seed {s}' for s in range(n_seeds)], 'Hand-drawn scribbles',
              col_titles=names)


def connection_ablation(base, task: ControlTask, zero_losses: list[float], steps: int, lr: float, batch_size: int,
                        p_uncond: float) -> dict:
    """Trains a ControlNet for steps steps with each of the 'random' and 'none' connections (seed 0), and plots
    their losses with the first steps of the zero-convolution run (zero_losses). Returns name -> losses."""
    losses = {'zero': zero_losses[:steps]}
    for mode in ('random', 'none'):
        seed_all(0)
        m = new_controlled_ddpm(base, p_uncond, connection=mode)
        losses[mode] = train_controlnet(m, task, steps, lr=lr, batch_size=batch_size)
    plot_losses(losses, title='Training loss: zero convolutions vs. standard initialization vs. none')
    return losses


# ── Plotting (given) ──────────────────────────────────────────────────────────

def show_rows(rows: list[torch.Tensor], row_labels: list[str], title: str, col_titles: list[str] | None = None):
    """Shows rows of (N, 1, 28, 28) images in [0, 1], one row per tensor."""
    ncols, nrows = len(rows[0]), len(rows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.1 * ncols + 0.8, 1.15 * nrows + 0.5), squeeze=False)
    for r, (row, label) in enumerate(zip(rows, row_labels)):
        for i in range(ncols):
            ax = axes[r, i]
            ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
            if i < len(row):
                ax.imshow(row[i, 0].detach().float().cpu().clamp(0, 1), cmap='gray', vmin=0, vmax=1)
            if r == 0 and col_titles is not None:
                ax.set_title(col_titles[i], fontsize=8)
        axes[r, 0].set_ylabel(label, fontsize=8, rotation=0, ha='right', va='center')
    fig.suptitle(title)
    plt.tight_layout(); plt.show()


def plot_losses(losses: dict, smooth: int = 50, title: str = 'Training loss'):
    """losses: name -> list of losses per step. Plotted as a moving average over smooth steps."""
    plt.figure(figsize=(6.5, 3.8))
    for name, l in losses.items():
        l = np.asarray(l)
        if len(l) >= smooth:
            plt.plot(np.arange(smooth, len(l) + 1), np.convolve(l, np.ones(smooth) / smooth, mode='valid'), label=name)
    plt.yscale('log'); plt.xlabel('training step'); plt.ylabel(f'loss ({smooth}-step average)')
    plt.title(title); plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout(); plt.show()
