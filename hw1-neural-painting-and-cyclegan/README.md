# HW1 — Neural Painting & CycleGAN

Two independent projects:

1. **[Stroke-Based Image Rendering](stroke_based_rendering.ipynb)** — train a neural network to act as a *differentiable* renderer of shapes, then use it to paint a photograph with hundreds of shapes by gradient descent (a simplified version of [Stylized Neural Painting, Zou et al.](https://arxiv.org/abs/2011.08114)).
2. **[Classic GAN & CycleGAN](cycle_gan.ipynb)** — an LSGAN that generates MNIST digits from noise, and a CycleGAN that translates handwritten 3s into 8s **without paired data** ([Zhu et al.](https://arxiv.org/abs/1703.10593)).

---

## Part I — Stroke-Based Image Rendering

### Idea
A real rasterizer (drawing a triangle with PIL) is not differentiable, so we cannot optimize shape parameters through it. Instead we:

1. **Train a neural renderer** that maps a parameter vector to an RGBA image, using an endless stream of randomly generated shapes rendered by the hard rasterizer as ground truth.
2. **Freeze the renderer** and optimize *N* parameter vectors directly. Gradients flow
   `MSE(canvas, target) → alpha compositor → frozen renderer → shape parameters`.

### Neural renderer
```
params (9,) = [x0,y0, x1,y1, x2,y2, R,G,B]
 → MLP: Linear(9→512) + GELU, ×3 layers
 → Linear → reshape to (32, 4, 4)
 → 4 × [ConvTranspose2d (stride 2) + BatchNorm + GELU]   4×4 → 64×64
 → Conv2d 1×1 + Sigmoid                                   → RGBA (4, 64, 64)
```
- ~0.93M parameters, trained for 100 epochs with Adam + cosine LR schedule (~4 min on a T4).
- **Loss:** color MSE masked by the ground-truth alpha (normalized by triangle area, so small triangles count as much as large ones) + a weighted alpha-coverage MSE.

<p align="center"><img src="assets/renderer_quality.png" width="80%"><br><em>Hard rasterizer (ground truth) vs. the learned renderer on unseen triangles.</em></p>

### Painting with 500 triangles
- Triangle colors are initialized from the target image; vertices at random.
- Differentiable back-to-front alpha compositing on a white canvas.
- Parameters are clamped to [0, 1] inside `torch.no_grad()` before each forward pass.
- 300 Adam steps, ~46 s on a T4.

<p align="center"><img src="assets/triangle_optimization_progress.png" width="95%"></p>
<p align="center"><img src="assets/triangle_result.png" width="85%"><br><em>Final result: PSNR 28.7 dB, MSE 0.00136.</em></p>

**Ablation — number of triangles (1000 steps):**

| Triangles | 5 | 10 | 25 | 50 | 100 |
|-----------|---|----|----|----|-----|
| MSE | 0.0065 | 0.0052 | 0.0032 | 0.0023 | 0.0017 |

<p align="center"><img src="assets/triangle_count_ablation.png" width="95%"></p>

### Bonus — brush strokes instead of triangles
The same pipeline works for any shape that has a rasterizer. Each primitive becomes a **brush stroke**: a quadratic Bézier curve whose width changes linearly along its length (11 parameters: 3 control points, 2 widths, RGB). A second renderer was trained on random strokes, and 500 strokes were optimized on the same target.

| Method | PSNR |
|--------|------|
| 500 triangles (neural renderer) | 28.7 dB |
| **500 brush strokes (neural renderer)** | **29.9 dB** |
| Same strokes drawn by the hard rasterizer | 20.8 dB |

<p align="center"><img src="assets/strokes_vs_triangles.png" width="100%"></p>

The gap between the neural and the hard-rasterized strokes shows that the optimizer partly exploits the renderer's soft, approximate output — a known limitation of learned renderers that motivates tighter renderer training.

---

## Part II — Classic GAN & CycleGAN

### Classic GAN (LSGAN on MNIST)
- **Generator:** `z (100) → Linear → (128, 7, 7) → ConvTranspose2d + BN + ReLU → ConvTranspose2d + Tanh → (1, 28, 28)`
- **Discriminator:** strided `Conv2d` + `LeakyReLU` → `Linear` → raw score (no sigmoid).
- **Least-squares loss:** $\mathcal{L}_D = \tfrac12[(D(x)-1)^2 + D(G(z))^2]$, $\mathcal{L}_G = (D(G(z))-1)^2$.

<p align="center"><img src="assets/classic_gan_samples.png" width="90%"><br><em>Samples after 5 epochs.</em></p>

### CycleGAN: 3 ↔ 8
Translate handwritten **3s into 8s** while keeping the writer's style (slant, stroke thickness), using unpaired data — every 3 is matched with a random 8.

- **Generators** $G_{AB}, G_{BA}$: Conv → strided Conv (downsample to 64×14×14) → ResNet blocks → ConvTranspose2d → Conv + Tanh. InstanceNorm throughout.
- **Discriminators** $D_A, D_B$: fully convolutional **PatchGAN** that outputs a 7×7 grid of scores, each judging one patch of the image.
- **Objective:** $\mathcal{L}_G = \mathcal{L}_{adv} + 10\,\mathcal{L}_{cyc} + 5\,\mathcal{L}_{id}$ with L1 cycle-consistency and identity losses; discriminators trained on detached fakes.
- 15 epochs, Adam (lr 2e-4, β = (0.5, 0.9)), ~2 min on a T4.

<p align="center"><img src="assets/cyclegan_3_to_8.png" width="85%"><br><em>Real 3 → generated 8 → reconstructed 3. The 8s keep the slant and thickness of the input 3.</em></p>

<p align="center"><img src="assets/cyclegan_losses.png" width="95%"></p>
