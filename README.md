# Generative Models — Implementations from Scratch

Coursework from a graduate course on **Generative Models** (M.Sc., 2026). Each assignment builds a family of generative models in PyTorch from basic building blocks, trains it on a single GPU (Google Colab T4), and evaluates the results.

| # | Project | Models & techniques | Highlights |
|---|---------|---------------------|------------|
| 1 | [Neural Painting & CycleGAN](hw1-neural-painting-and-cyclegan/) | Differentiable neural renderer, gradient-based stroke optimization, LSGAN, CycleGAN (ResNet generator + PatchGAN) | Recreates a photo with 500 learned brush strokes at **29.9 dB PSNR**; unpaired 3 → 8 digit translation that keeps the writer's style |
| 2 | [Diffusion Models from Scratch](hw2-diffusion-from-scratch/) | UNet, DDPM, classifier-free guidance (CFG), Flow Matching, FID | Flow Matching reaches **FID 11.6** on MNIST with 3× fewer sampling steps than DDPM |

<p align="center">
  <img src="hw1-neural-painting-and-cyclegan/assets/strokes_vs_triangles.png" width="90%"><br>
  <em>HW1: a target photo painted with 500 optimized triangles and brush strokes.</em>
</p>

<p align="center">
  <img src="hw2-diffusion-from-scratch/assets/cifar10_guidance_scales.png" width="75%"><br>
  <em>HW2: class-conditioned diffusion on CIFAR-10 at different classifier-free guidance scales.</em>
</p>

## Repository structure

```
.
├── hw1-neural-painting-and-cyclegan/
│   ├── stroke_based_rendering.ipynb       # Part I: neural renderer + triangle / brush-stroke painting
│   ├── cycle_gan.ipynb                    # Part II: classic GAN + CycleGAN (3 ↔ 8)
│   ├── target.png                         # target image for the painting
│   └── assets/                            # result figures used in the README
├── hw2-diffusion-from-scratch/
│   ├── diffusion_models_from_scratch.ipynb  # UNet, DDPM, CFG, Flow Matching, FID
│   └── assets/
└── requirements.txt
```

All notebooks are committed **fully executed**, so every plot, loss curve and metric can be viewed directly on GitHub without re-running anything.

## Running the notebooks

The notebooks were written for Google Colab with a free T4 GPU — open one in Colab, choose a GPU runtime, and run all cells. To run locally:

```bash
pip install -r requirements.txt
jupyter notebook
```

Approximate training times on a T4: the neural renderer ~5 min, CycleGAN ~2 min, and each diffusion model ~35 min (20 epochs).

## Tech stack

Python · PyTorch · torchvision · NumPy · Matplotlib · Pillow

## Note on AI usage

The course allowed and encouraged the use of AI assistants. Each notebook opens with an **AI Usage Statement** describing which tools were used and for what, as required by the course.
