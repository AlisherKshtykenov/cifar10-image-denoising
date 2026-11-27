<div align="center">

# CIFAR-10 Image Denoising

**From a 20.3 dB noisy input to 28.4 dB: classical filters, PCA from scratch, four autoencoders, U-Net and DnCNN under one protocol, with ablations that show which idea matters.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Apple MPS](https://img.shields.io/badge/Apple_Silicon-MPS-000000?logo=apple&logoColor=white)
![Test PSNR](https://img.shields.io/badge/test_PSNR-28.45_dB-d97742)
![SSIM](https://img.shields.io/badge/SSIM-0.911-7a3b16)

English · [Русский](README.ru.md)

</div>

---

## Why this project

Autoencoders are often presented as denoisers. This project checks how well that holds on natural images. CIFAR-10 images are corrupted with additive white Gaussian noise (σ = 0.1, about 25/255). Every method is then evaluated on **the same fixed noisy test set**: no-learning baselines, a PCA denoiser written from scratch, dense, convolutional and variational autoencoders, a U-Net and DnCNN. Hyper-parameters and the best epoch are chosen on a 5k validation split, and the test set is used once.

<p align="center"><img src="results/figures/08_visual_comparison.png" width="90%" alt="The same test images restored by every method"></p>

## Results

Test set, σ = 0.1, 10 000 images. The standard error of mean PSNR is about 0.01–0.02 dB.

| Method | Params | PSNR, dB | SSIM |
|---|---:|---:|---:|
| noisy input | — | 20.33 | 0.654 |
| median 3×3 | — | 23.45 | 0.758 |
| Gaussian blur (σ tuned on val) | — | 25.07 | 0.820 |
| PCA from scratch (k = 512, tuned on val) | — | 25.95 | 0.846 |
| dense denoising autoencoder | 6.8 M | 20.96 | 0.606 |
| convolutional VAE | 0.19 M | 18.76 | 0.419 |
| convolutional autoencoder | 0.22 M | 27.17 | 0.885 |
| DnCNN (17 layers, residual) | 0.56 M | 28.04 | **0.911** |
| U-Net | 1.93 M | 28.39 | 0.910 |
| **U-Net + residual output** | 1.93 M | **28.45** | 0.911 |

**Key findings**

- **Skip connections are U-Net's key idea: −2.78 dB without them.** Without skips, fine detail has to pass through a 4×4 bottleneck. The resulting deep autoencoder scores below the shallow one.
- **U-Net beats DnCNN on 93 % of test images** (paired ΔPSNR 0.34 dB, 95 % CI [0.336, 0.348]) and trains 3.7× faster, because pooling gives it global context cheaply.
- **Dense autoencoders and VAEs are poor at restoration.** The dense AE stays 4.3 dB below PCA even with the same 512-d code, so the problem is optimisation of a fully connected net, not capacity. With β = 1, the VAE's KL term causes posterior collapse, and its output is worse than the noisy input.
- **Residual learning did not help DnCNN here** (−0.36 dB vs direct output, unlike the original paper). With 20 epochs and one seed, this is reported as a non-replication, not a conclusion.
- **Non-blind models are tied to their training noise level.** At σ = 0.02 U-Net *degrades* the image (29.7 dB vs 34.1 dB input). A **blind DnCNN** trained on σ ~ U[0, 0.3] wins at every other tested level; at σ = 0.1 itself U-Net stays ahead (28.39 vs 28.21 dB).

<p align="center">
  <img src="results/figures/10_robustness.png" width="47%" alt="PSNR vs noise level">
  <img src="results/figures/11_diagnostics.png" width="47%" alt="Detail vs restoration quality and per-class PSNR">
</p>

**Error analysis.** Restoration quality is set by image detail: the correlation between gradient magnitude and PSNR is r = −0.77. Airplanes and ships with flat sky or sea backgrounds reach 29+ dB. Frogs, cars and trucks with rich texture stay near 27.7 dB. Above spatial frequency ≈ 13/16, noise power exceeds image power, so fine texture and noise cannot be separated at this resolution.

**Human review.** For 20 random test images, each method's output is saved ×8 upscaled together with a review sheet (`results/review/visual_review.csv`, created by the notebook). The sheet asks whether the noise is removed, edges stay sharp, texture is kept and artefacts appear.

## What's inside

```text
src/
  data.py          parquet loading, stratified 45k/5k/10k split, on-the-fly and fixed Gaussian noise
  metrics.py       MSE, PSNR and SSIM (own implementation, Wang et al. 2004)
  classical.py     Gaussian blur, median filter, PCA denoiser from scratch
  models.py        dense AE, conv AE, conv VAE, U-Net (skip / residual flags), DnCNN (residual flag)
  train.py         training loop (AdamW + cosine, best epoch on val), weight and log cache
  experiments.py   all 10 training configs: 5 main, 4 ablations, 1 blind
notebooks/
  cifar10_denoising_study.ipynb   EDA → baselines → training → evaluation → ablation → robustness → diagnostics
results/figures, results/tables   every plot and table used above
REPORT.ru.md                      the full write-up (in Russian)
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the Hugging Face parquet mirror [`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10) into `data/raw/hf_cifar10/{train,test}.parquet`.

```bash
python -u -m src.experiments          # trains all 10 models (~5 h on an Apple M4 via MPS)
cd notebooks && jupyter nbconvert --to notebook --execute --inplace cifar10_denoising_study.ipynb
```

The notebook reuses weights from `weights/` when they exist (about 4.5 minutes), and otherwise trains the models. Its cells are generated by `notebooks/_build_notebook.py`, and the interpretation texts live in `notebooks/_texts.json`.

## Limitations

One seed per model. 20 epochs (U-Net and DnCNN were still improving). Synthetic Gaussian noise, not real camera noise. 32×32 images give very little context.

## Related

- [cifar-cnn-ablation](https://github.com/AlisherKshtykenov/cifar-cnn-ablation): the same data and protocol for classification, from an MLP to ResNet-9.

## License

[MIT](LICENSE)
