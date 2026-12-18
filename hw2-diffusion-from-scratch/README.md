# HW2 — Diffusion Models from Scratch

A UNet denoiser built from basic PyTorch blocks, trained as three generative models on **MNIST** and **CIFAR-10**, and evaluated with a from-scratch **FID** implementation.

📓 **Notebook:** [diffusion_models_from_scratch.ipynb](diffusion_models_from_scratch.ipynb)

| Part | Model | Reference |
|------|-------|-----------|
| I | Unconditional **DDPM** | [Ho et al., 2020](https://arxiv.org/abs/2006.11239) |
| II | Class-conditioned DDPM with **classifier-free guidance** | [Ho & Salimans, 2022](https://arxiv.org/abs/2207.12598) |
| III | **Flow Matching** | [Lipman et al., 2023](https://arxiv.org/abs/2210.02747) |
| IV | **FID** evaluation | [Heusel et al., 2017](https://arxiv.org/abs/1706.08500) |
| V | MNIST vs. CIFAR-10 comparison | — |

## Results

FID with 2,000 samples against 2,000 training images (lower is better):

| Model | Sampling steps | MNIST | CIFAR-10 |
|-------|---------------:|------:|---------:|
| DDPM | 300 | 16.67 | 83.66 |
| **Flow Matching** | **100** (Euler) | **11.63** | **66.84** |

Flow Matching beats DDPM on both datasets while using 3× fewer sampling steps. (FID with 2k samples is biased upward, so these numbers compare models with each other, not with values reported in papers.)

<p align="center"><img src="assets/mnist_samples.png" width="90%"></p>
<p align="center"><img src="assets/cifar10_samples.png" width="90%"></p>

### Classifier-free guidance
One sample per class at guidance scales $s \in \{0, 1, 5, 7, 10, 15\}$:

<p align="center"><img src="assets/mnist_guidance_scales.png" width="80%"></p>
<p align="center"><img src="assets/cifar10_guidance_scales.png" width="80%"></p>

- **s = 0** ignores the label (unconditional samples); **s = 1** follows $p(x\mid c)$ but class adherence is weak.
- **s ≈ 5–7** gives the best balance: clear, recognizable classes with variety.
- **s ≥ 10** sharpens $p(x)\,p(c\mid x)^s$ too much: less diversity, thick or clipped MNIST strokes, oversaturated and high-contrast CIFAR-10 images.

## Implementation

### Denoising UNet
```
x_t (C, H, W) ─ ConvBlock ─ DownBlock ─ DownBlock ─ Flatten (AvgPool → 1×1)
                   │           │           │            │
                   │           │           │         Unflatten (+ time / class embedding)
                   │           │           └─ concat ─ UpBlock (+ time / class embedding)
                   │           └────────────── concat ─ UpBlock
                   └────────────────────────── concat ─ ConvBlock ─ Conv2d → ε̂ (or velocity)
```
- Built from basic ops (`Conv`, `DownConv`, `UpConv`, `Flatten`, `Unflatten`, `FC`) and blocks (`ConvBlock`, `DownBlock`, `UpBlock`, `FCBlock`).
- The normalized timestep is embedded by `FCBlock`s and added to the decoder features.
- **Class conditioning:** one-hot labels go through two extra `FCBlock`s and modulate the decoder: `h = c · h + t`. A per-sample mask replaces the one-hot vector with zeros (∅) for unconditional predictions.
- The same network (`num_hiddens = 128`) is used for 1×28×28 MNIST and 3×32×32 CIFAR-10.

### DDPM
- Linear β schedule from 1e-4 to 0.02 with **T = 300** steps; precomputed $\alpha_t$ and $\bar\alpha_t$.
- Training (Algorithm 1): $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$, MSE between $\epsilon$ and $\epsilon_\theta(x_t, t)$.
- Sampling (Algorithm 2): ancestral sampling with $\sigma_t = \sqrt{\beta_t}$.

### Classifier-free guidance
- Two-stage training: purely conditional for the first half of the epochs, then fine-tuning with the label dropped with probability $p_{uncond} = 0.2$.
- Guided noise estimate: $\hat\epsilon = \epsilon_\theta(x_t, t, \emptyset) + s\,(\epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \emptyset))$.

### Flow Matching
- Linear path between noise $x_0$ and image $x_1$: $x_t = (1-t)\,x_0 + t\,x_1$, with continuous $t \sim U[0, 1]$.
- The UNet regresses the velocity: loss $\lVert v_\theta(x_t, t) - (x_1 - x_0) \rVert^2$.
- Sampling integrates the learned ODE from noise to data with 100 Euler steps.

### FID
- Inception-v3 pool features (2048-d) of real and generated images.
- Mean and unbiased covariance of each set, then
  $\text{FID} = \lVert\mu_X-\mu_Y\rVert^2 + \text{Tr}(\Sigma_X+\Sigma_Y-2\sqrt{\Sigma_X\Sigma_Y})$,
  where $\text{Tr}\sqrt{\Sigma_X\Sigma_Y}$ is computed from the eigenvalues of $\Sigma_X\Sigma_Y$ in float64.

## Training setup
All models share one set of hyperparameters on both datasets: 20 epochs, batch size 64, Adam with lr 1e-3 decaying exponentially to 1e-4. Each run took ~35 minutes on a Colab T4 GPU (6 runs in total).

<p align="center"><img src="assets/mnist_ddpm_epoch20.png" width="90%"><br><em>Unconditional DDPM on MNIST after 20 epochs.</em></p>

## Why is CIFAR-10 so much harder?
- **Higher dimension:** 3×32×32 = 3,072 correlated RGB values vs. 784 grayscale pixels.
- **Richer data:** natural photos with varied backgrounds, lighting, poses and large within-class variation, vs. centered strokes on a black background.
- **Same small budget:** a 2-level UNet without attention trained for 20 epochs is enough for MNIST but underfits CIFAR-10.

FID values from different datasets **should not be compared directly**: each dataset has its own reference distribution in Inception feature space, and grayscale MNIST is far from the ImageNet images Inception was trained on.
