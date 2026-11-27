"""Классические baseline без нейросетей: гауссово размытие, медианный фильтр и PCA, написанный с нуля через SVD."""
import numpy as np
import torch
import torch.nn.functional as F


def gaussian_blur(x, sigma):
    """Свёртка с гауссовым ядром: усредняет соседние пиксели, шум падает, но размываются и края."""
    if sigma <= 0:
        return x
    r = max(1, int(round(3 * sigma)))
    coords = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    c = x.shape[1]
    kx = g.view(1, 1, 1, -1).expand(c, 1, 1, 2 * r + 1)   # разделимое ядро: сначала по x,
    ky = g.view(1, 1, -1, 1).expand(c, 1, 2 * r + 1, 1)   # потом по y
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kx, groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), ky, groups=c)


def median_filter(x, k=3):
    """Медиана в окне k×k по каждому каналу: устойчива к выбросам, лучше сохраняет края, чем среднее."""
    p = k // 2
    xp = F.pad(x, (p, p, p, p), mode="reflect")
    patches = xp.unfold(2, k, 1).unfold(3, k, 1)          # (B,C,H,W,k,k)
    return patches.reshape(*patches.shape[:4], -1).median(-1).values


class PCADenoiser:
    """PCA с нуля: центрирование, SVD, проекция на первые k главных компонент и обратно.

    Линейный автоэнкодер с MSE-лоссом находит то же подпространство, что и PCA (Baldi & Hornik, 1989),
    поэтому это «линейная версия» автоэнкодера. Шум белый и размазан по всем 3072 направлениям
    поровну, а сигнал сосредоточен в первых компонентах: отбрасывая хвост, мы отбрасываем в основном шум.
    """

    def fit(self, x_clean):
        X = x_clean.reshape(len(x_clean), -1).cpu().double()      # (N, 3072), обучаем на ЧИСТОМ train
        self.mean = X.mean(0)
        Xc = X - self.mean
        # Главные компоненты = собственные векторы ковариационной матрицы C = XcᵀXc / N
        # (то же самое, что правые сингулярные векторы SVD матрицы Xc, но 3072×3072 считается быстрее, чем SVD 45000×3072)
        cov = Xc.T @ Xc / len(Xc)
        eigval, eigvec = torch.linalg.eigh(cov)                    # eigh: по возрастанию
        order = eigval.argsort(descending=True)
        self.components = eigvec[:, order].T                       # (3072, 3072), строки = компоненты
        ev = eigval[order].clamp_min(0)
        self.explained = ev / ev.sum()                             # доля дисперсии каждой компоненты
        return self

    def transform(self, x, k):
        shape, device = x.shape, x.device
        X = x.reshape(len(x), -1).cpu().double() - self.mean
        v = self.components[:k]                                    # (k, 3072)
        rec = (X @ v.T) @ v + self.mean                            # кодер: X·Vᵀ, декодер: ·V
        return rec.float().reshape(shape).to(device)


def to_numpy_img(x):
    """(C,H,W) тензор -> (H,W,C) numpy в [0, 1] для imshow."""
    return np.clip(x.detach().cpu().permute(1, 2, 0).numpy(), 0, 1)
