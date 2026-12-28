"""The HW2 training loop of the class-conditioned DDPM, and saving it for load_cfg_ddpm. Given."""
import os
import time
from types import SimpleNamespace
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
from helpers import device, SMOKE, show_images
from cfg import CFGDDPM


def train_model(model: CFGDDPM, data: SimpleNamespace, hparams: dict):
    """The HW2 training loop: trains the class-conditioned DDPM on data with Adam and exponential
    learning-rate decay, shows samples after each epoch in eval_epochs, and plots the losses. Uses
    batch_size, num_epochs, lr, lr_decay, eval_epochs, eval_batch_size and eval_guidance_scale of
    hparams. With SMOKE=1 it runs 5 batches."""
    num_epochs = 1 if SMOKE else hparams['num_epochs']
    train_loader = DataLoader(data.train_data, batch_size=hparams['batch_size'], shuffle=True)
    test_labels = torch.as_tensor(data.test_data.targets)
    optimizer = torch.optim.Adam(model.parameters(), lr=hparams['lr'])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=hparams['lr_decay'] ** (1.0 / num_epochs))
    batch_losses, epoch_losses = [], []
    print(f'Training the class-conditioned DDPM on {data.name}...')
    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        model.train()
        model.on_epoch_start(epoch, num_epochs)
        for step, (images, labels) in enumerate(tqdm(train_loader, desc=f'Epoch {epoch}/{num_epochs}', leave=False)):
            if SMOKE and step == 5:
                break
            optimizer.zero_grad()
            images = images.to(device) * 2 - 1           # [0, 1] -> [-1, 1]
            loss = model.training_step(images, labels.to(device))
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        scheduler.step()
        epoch_losses.append(np.mean(batch_losses[-len(train_loader):]))
        if epoch in hparams['eval_epochs'] or epoch == num_epochs:
            print(f'Epoch {epoch:2d}/{num_epochs} | loss={epoch_losses[-1]:.5f} | '
                  f'lr={scheduler.get_last_lr()[0]:.2e} | {time.time() - t0:.0f}s')
            model.eval()                                  # changes the behavior of the BatchNorm layers
            labels = test_labels[torch.randperm(len(test_labels))[:hparams['eval_batch_size']]]
            samples = model.sample(c=labels.to(device), img_shape=data.img_shape,
                                   guidance_scale=hparams['eval_guidance_scale'])
            show_images(samples, f"Samples after epoch {epoch} (guidance scale {hparams['eval_guidance_scale']})",
                        titles=[data.class_names[k] for k in labels.tolist()])
    model.eval()
    print(f'Training done in {time.time() - t0:.1f}s')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].plot(batch_losses, linewidth=1)
    axes[0].set_xlabel('Training step (batch)'); axes[0].set_ylabel('MSE loss'); axes[0].set_title('Batch loss')
    axes[1].plot(range(1, num_epochs + 1), epoch_losses, 'o-', linewidth=2)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Average MSE loss'); axes[1].set_title('Epoch loss')
    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.show()


def save_cfg_ddpm(model: CFGDDPM, hparams: dict, data: SimpleNamespace, path: str):
    """Saves the model in the format of load_cfg_ddpm. Creates the folder of path if needed."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'hparams': hparams, 'img_shape': tuple(data.img_shape),
                'class_names': list(data.class_names)}, path)
