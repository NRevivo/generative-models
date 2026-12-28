# HW3 — Attention, LoRA & ControlNet

Two ways to extend a **frozen** pretrained model by training only a small add-on:

1. **[Attention & LoRA](attention_and_lora.ipynb)** — multi-head self-attention and LoRA written from scratch. A small Vision Transformer trained on digits is adapted to handwritten letters ([Hu et al.](https://arxiv.org/abs/2106.09685)).
2. **[ControlNet](controlnet.ipynb)** — a ControlNet for the class-conditioned diffusion model of [HW2](../hw2-diffusion-from-scratch/). It is trained on digits only, then draws letters from scribbles ([Zhang et al.](https://arxiv.org/abs/2302.05543)).

Both parts also include a **bonus experiment on Fashion-MNIST**.

---

## Part I — Attention & LoRA

### Implementation
- **Attention:** scaled dot-product attention and multi-head self-attention, checked against PyTorch's `F.scaled_dot_product_attention`.
- **LoRA layer:** a frozen linear layer plus a trainable low-rank update, $y = W_0x + b + \frac{\alpha}{r}A(Bx)$. $B$ starts at zero, so the adapted model starts out identical to the pretrained one. The update can be merged into $W_0$ and removed again.
- **Injection:** the ViT is frozen, and its query and value projections are wrapped with LoRA.

### Adapting a digit model to letters
The ViT (232K parameters, 7×7 patches, 3 layers) reaches 97.8% on MNIST. It is then adapted to the 26 EMNIST letter classes in three ways:

| Method | Trained parameters | Letters accuracy |
|--------|-------------------:|-----------------:|
| Frozen backbone, new head | 2,522 | 70.1% |
| **LoRA (r = 8) + head** | **11,738** | **82.5%** |
| Full fine-tuning | 233,594 | 88.2% |

LoRA closes about two thirds of the gap to full fine-tuning while training **5% of the parameters**. The original weights never change, so switching the adapter off gives back the digit classifier.

<p align="center"><img src="assets/lora_rank_sweep.png" width="55%"><br><em>Even rank 1 beats the frozen backbone (75.0%). The gains shrink as the rank grows, up to 84.2% at rank 32.</em></p>

<p align="center"><img src="assets/cls_attention_letters.png" width="80%"><br><em>Where the [CLS] token looks in the last layer, for the LoRA model on letters.</em></p>

---

## Part II — ControlNet

### Architecture
```
condition image ─ ConvBlock ─ zero conv ─┐
x_t ─ trainable copy of conv1 ───────────(+)─ copy of down1 ─ copy of down2
                                          │         │              │
                                      zero conv  zero conv     zero conv
                                          │         │              │      × control scale γ
frozen HW2 UNet:                     skip 28×28  skip 14×14     skip 7×7
```
- The encoder copy starts from the weights of the frozen UNet. Its outputs are added to the three skip connections.
- All connections are **zero convolutions** (1×1, initialized to 0), so before training the controlled model gives the same output as the base model.
- The base model stays frozen and in eval mode, including its BatchNorm statistics.

### Letters from scribbles
The ControlNet was trained for 4,000 steps (~3.5 min) on the 1-pixel skeletons of MNIST digits. **Neither model saw a letter in training.**

<p align="center"><img src="assets/letters_from_scribbles.png" width="80%"></p>

| Metric (260 test letters) | Value |
|---------------------------|------:|
| Alignment with the scribble (F1, 1-pixel tolerance) | 0.972 |
| Letter accuracy of generated images, judged by the LoRA classifier | 68.8% |
| Letter accuracy of the same classifier on the real letters | 85.0% |

It also follows hand-drawn shapes that are neither digits nor letters:

<p align="center"><img src="assets/hand_drawn_scribbles.png" width="80%"></p>

### Sudden convergence
At step 0 the samples ignore the scribbles. Within the first few hundred steps they start to follow them, as the ControlNet paper describes.

<p align="center"><img src="assets/sudden_convergence.png" width="70%"></p>

### Do zero convolutions matter?
<p align="center"><img src="assets/zero_conv_ablation.png" width="55%"></p>

Removing the connection layers (`none`) disturbs the base model from the first step, and the loss starts much higher. Randomly initialized convolutions (`random`) start only slightly worse than zero convolutions here, and catch up within a few hundred steps.

---

## Bonus — generating clothes with a digit model

**Question:** can clothes be generated from their outlines when the base model was trained only on digits?

- **Condition:** Canny edges instead of skeletons, because a skeleton loses the width of a filled shape.
- **Two frozen bases:** the MNIST model from HW2, and the same DDPM trained on Fashion-MNIST. One ControlNet was trained for each, on the edges of clothes.
- **Judge:** the ViT adapted to Fashion-MNIST with LoRA (85.5% test accuracy with 10,186 trained parameters, vs. 87.5% for full fine-tuning).

| 200 test images | Accuracy | Edge alignment |
|-----------------|---------:|---------------:|
| Real images | 87.0% | 1.000 |
| MNIST base, no label | 81.0% | 0.971 |
| Fashion base, no label | 82.0% | 0.958 |
| Fashion base, with label | 88.0% | 0.956 |
| Fashion base, no control | 14.0% | 0.595 |

<p align="center"><img src="assets/fashion_from_edges.png" width="85%"></p>

- **The control does most of the work:** accuracy goes from 14% to 82% once the edges are used.
- **The digit base was almost as good as the clothes base:** 81% vs. 82%, a difference of two images. A likely reason is that the ControlNet itself learned what clothes look like; this was not tested directly.
- **Edges carry shape, not brightness or texture:** dark coats come out lighter, and printed text turns into gray marks.

**Limitations:** 200 images, one training run and one sampling seed per setting, so differences of a few images are not conclusive. The label was always dropped for the MNIST base and dropped half the time for the Fashion base, so that comparison is not only about the base model.

---

## Files

| File | Content |
|------|---------|
| `attention_lora.py` | Attention and LoRA (implemented); ViT (provided) |
| `controlnet.py` | ControlNet and the controlled DDPM (implemented); training step and sampler (provided) |
| `unet.py`, `ddpm.py`, `cfg.py`, `diffusion.py` | The diffusion model from HW2 |
| `helpers.py`, `lora_training.py`, `control_training.py`, `hw2_training.py` | Data, training loops, metrics and plots, provided by the course staff |

## Running
Run `attention_and_lora.ipynb` first: it saves the classifiers that `controlnet.ipynb` uses. The setup cells mount Google Drive, so change the path to your own folder, or remove those two lines to run locally.

Model checkpoints are not in the repository. If they are missing, the ControlNet notebook trains the HW2 model and the Fashion-MNIST model first (~35 min each on a T4). The course's EMNIST subset is not included either. Without it, the code downloads the full EMNIST letters set (~0.5 GB), so the numbers will differ slightly.
