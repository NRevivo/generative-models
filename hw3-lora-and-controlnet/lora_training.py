"""Training, evaluation and plotting for Notebook 1. Given."""
import copy
import os
import math
import time
from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from helpers import device, SMOKE, show_images, seed_all
from attention_lora import ViTConfig, ViTClassifier, inject_lora, count_params


class Task:
    """A dataset from helpers (load_mnist / load_emnist_letters) as float tensors on the GPU,
    for fast random minibatches. Images are (N, 1, 28, 28) in [0, 1]."""

    def __init__(self, data: SimpleNamespace):
        self.name, self.class_names = data.name, data.class_names
        self.n_classes = len(data.class_names)
        self.x_train = data.train_data.data.unsqueeze(1).float().div(255).to(device)
        self.y_train = torch.as_tensor(data.train_data.targets).long().to(device)
        self.x_test = data.test_data.data.unsqueeze(1).float().div(255).to(device)
        self.y_test = torch.as_tensor(data.test_data.targets).long().to(device)

    def batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, len(self.y_train), (batch_size,), device=device)
        return self.x_train[idx], self.y_train[idx]


@torch.no_grad()
def accuracy(model: nn.Module, task: Task, batch_size: int = 1000) -> float:
    """Accuracy of model on the whole test set of task."""
    was_training = model.training
    model.eval()
    correct = sum((model(task.x_test[i:i + batch_size]).argmax(-1) == task.y_test[i:i + batch_size]).sum().item()
                  for i in range(0, len(task.y_test), batch_size))
    model.train(was_training)
    return correct / len(task.y_test)


def train(model: nn.Module, task: Task, steps: int, lr: float = 3e-3, batch_size: int = 256,
          params=None, log_every: int | None = None) -> list[float]:
    """Trains params (default: all the parameters of model) with Adam and the cross-entropy loss
    on random minibatches of task. Logs the loss and the test accuracy every log_every steps.
    With SMOKE=1 it runs 5 steps. Returns the losses."""
    steps = 5 if SMOKE else steps
    params = [p for p in (model.parameters() if params is None else params)]
    opt = torch.optim.Adam(params, lr=lr)
    model.train()
    losses, t0 = [], time.time()
    for step in range(1, steps + 1):
        x, y = task.batch(batch_size)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        if log_every and (step % log_every == 0 or step == steps):
            print(f'[{task.name}] step {step:5d} | loss {loss.item():.4f} | test acc {accuracy(model, task):.3f} | {time.time() - t0:.0f}s')
    return losses


def new_classifier(pretrained: ViTClassifier, n_classes: int) -> ViTClassifier:
    """A classifier on a deep copy of pretrained's backbone, with a fresh head for n_classes classes."""
    return ViTClassifier(pretrained.cfg, n_classes, backbone=copy.deepcopy(pretrained.backbone)).to(device)


# ── 1.3 experiments (given) ───────────────────────────────────────────────────

def adapt(pretrained: ViTClassifier, task: Task, method: str, steps: int, lr: float, batch_size: int,
          rank: int = 8, alpha: float = 16.0, log_every: int | None = None) -> tuple[ViTClassifier, list]:
    """Adapts a copy of the pretrained classifier to task, with a new head.

    method: 'frozen' trains only the head. 'lora' adds LoRA (rank, alpha) to the frozen backbone and trains
    the LoRA parameters and the head. 'full' trains every parameter.
    Returns the classifier and its LoRA parameters (an empty list unless method is 'lora')."""
    clf = new_classifier(pretrained, task.n_classes)
    lora_params, params = [], None
    if method == 'frozen':
        for p in clf.backbone.parameters():
            p.requires_grad_(False)
        params = list(clf.head.parameters())
    elif method == 'lora':
        lora_params = inject_lora(clf.backbone, r=rank, alpha=alpha)
        params = lora_params + list(clf.head.parameters())
    else:
        assert method == 'full', method
    train(clf, task, steps, lr=lr, batch_size=batch_size, params=params, log_every=log_every)
    return clf, lora_params


def plot_comparison(rows: list[tuple[str, float, int]]):
    """rows: (method, accuracy, number of trained parameters). Prints a table and plots the accuracies."""
    print(f"{'Method':<22s}{'Accuracy':>10s}{'Trained params':>17s}")
    for name, acc, n in rows:
        print(f'{name:<22s}{acc:>10.4f}{n:>17,d}')
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=['tab:gray', 'tab:blue', 'tab:red'])
    for i, (_, acc, n) in enumerate(rows[::-1]):
        ax.text(acc + 0.005, i, f'{acc:.3f} ({n:,} params)', va='center', fontsize=8)
    ax.set_xlim(0, 1.15); ax.set_xlabel('Letters test accuracy'); ax.set_title('Adapting the MNIST ViT to letters')
    plt.tight_layout(); plt.show()


def rank_sweep(pretrained: ViTClassifier, task: Task, ranks: list[int], steps: int, lr: float,
               batch_size: int) -> list[tuple[int, int, float]]:
    """LoRA adaptation for every rank r (alpha = 2r), each from seed 0.
    Returns (r, number of LoRA parameters, accuracy) per rank."""
    results = []
    for r in ranks:
        seed_all(0)
        clf, params = adapt(pretrained, task, 'lora', steps, lr, batch_size, rank=r, alpha=2 * r)
        results.append((r, count_params(params), accuracy(clf, task)))
        print(f'r = {r:2d} | LoRA parameters = {results[-1][1]:6,d} | {task.name} accuracy = {results[-1][2]:.4f}')
    return results


# Plotting (given)
@torch.no_grad()
def show_cls_attention(clf: ViTClassifier, task: Task, n: int = 6, seed: int = 0):
    """Shows n test images of task and, for each, the attention of the [CLS] token to the patches
    in the last encoder layer (averaged over the heads)."""
    clf.eval()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(task.y_test), generator=g)[:n].to(device)
    x, y = task.x_test[idx], task.y_test[idx]
    pred = clf(x).argmax(-1)
    attn = clf.backbone.layers[-1].attn.last_attn            # (n, H, T, T)
    cls_to_patches = attn[:, :, 0, 1:].mean(1)               # (n, P)
    grid = int(math.sqrt(cls_to_patches.shape[-1]))
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.4))
    for i in range(n):
        axes[0, i].imshow(x[i, 0].cpu(), cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f'{task.class_names[y[i]]} (pred {task.class_names[pred[i]]})', fontsize=8)
        axes[1, i].imshow(cls_to_patches[i].reshape(grid, grid).cpu(), cmap='viridis')
        for ax in axes[:, i]:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel('image'); axes[1, 0].set_ylabel('[CLS] attention')
    fig.suptitle(f'{task.name}: [CLS] attention to the {grid}x{grid} patches (last layer)')
    plt.tight_layout(); plt.show()


def plot_rank_sweep(results: list[tuple[int, int, float]], frozen_acc: float, full_acc: float, task_name: str):
    """results: (rank, number of LoRA parameters, accuracy) per rank."""
    ranks, _, accs = zip(*results)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(ranks, accs, 'o-', linewidth=2, label='LoRA')
    ax.axhline(full_acc, ls='--', c='gray', label='full fine-tune')
    ax.axhline(frozen_acc, ls=':', c='red', label='frozen (head only)')
    ax.set_xscale('log', base=2)
    ax.set_xlabel('LoRA rank r'); ax.set_ylabel(f'{task_name} test accuracy'); ax.grid(True, alpha=0.3)
    ax.set_title('Accuracy vs. rank'); ax.legend()
    plt.tight_layout(); plt.show()


# Evaluator checkpoint for Notebook 2 (given)
def save_letter_evaluator(path: str, letters_clf: ViTClassifier, mnist_head: nn.Linear, lora_rank: int,
                          lora_alpha: float, letter_names: list[str], digit_names: list[str]):
    """Saves the LoRA-adapted backbone with its letter head and the original MNIST head, for
    helpers.load_letter_evaluator. Creates the folder of path if needed."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save({'backbone': letters_clf.backbone.state_dict(), 'letter_head': letters_clf.head.state_dict(),
                'mnist_head': mnist_head.state_dict(), 'vit_config': vars(letters_clf.cfg),
                'lora_rank': lora_rank, 'lora_alpha': lora_alpha,
                'letter_names': letter_names, 'digit_names': digit_names}, path)
