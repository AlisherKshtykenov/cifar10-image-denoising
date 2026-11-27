<div align="center">

# Денойзинг изображений CIFAR-10

**От 20.3 дБ на зашумлённом входе до 28.4 дБ: классические фильтры, своя PCA, четыре автоэнкодера, U-Net и DnCNN в одинаковых условиях, плюс ablation, который показывает, какая идея важна.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Apple MPS](https://img.shields.io/badge/Apple_Silicon-MPS-000000?logo=apple&logoColor=white)
![Test PSNR](https://img.shields.io/badge/test_PSNR-28.45_dB-d97742)

[English](README.md) · Русский

</div>

---

На картинки CIFAR-10 накладывается гауссов шум σ = 0.1 (≈ 25/255). Все методы проверяются на одном и том же зафиксированном зашумлённом тесте. Гиперпараметры и лучшая эпоха выбираются по валидации из 5 000 картинок, тест считается один раз.

| Метод | PSNR, дБ | SSIM |
|---|---:|---:|
| Вход без обработки | 20.33 | 0.654 |
| Гауссово размытие / своя PCA | 25.07 / 25.95 | 0.820 / 0.846 |
| Dense AE / свёрточный VAE | 20.96 / 18.76 | 0.606 / 0.419 |
| Свёрточный AE | 27.17 | 0.885 |
| DnCNN | 28.04 | 0.911 |
| U-Net | 28.39 | 0.910 |
| **U-Net + residual-выход** | **28.45** | 0.911 |

Главные выводы:
- skip connections в U-Net дают +2.78 дБ, это самый большой эффект в ablation;
- U-Net лучше DnCNN на 93% картинок и обучается в 3.7 раза быстрее;
- Dense AE и VAE для восстановления не подходят: у VAE KL-штраф приводит к posterior collapse;
- слепой DnCNN, обученный на σ от 0 до 0.3, лучший на всех проверенных уровнях шума, кроме σ = 0.1: там впереди U-Net (28.39 против 28.21 дБ).

Подробный отчёт: [REPORT.ru.md](REPORT.ru.md). Код и запуск описаны в [README.md](README.md).
