"""Метрики качества восстановления: MSE, PSNR и SSIM (своя реализация на torch, по формуле Wang et al., 2004)."""
import torch
import torch.nn.functional as F


def mse_per_image(x, y):
    """Средний квадрат ошибки по каждой картинке: (N,)."""
    return ((x - y) ** 2).flatten(1).mean(1)


def psnr_per_image(x, ref, data_range=1.0):
    """PSNR = 10·log10(MAX² / MSE) в дБ, по каждой картинке. Выход обрезаем до [0, 1], как при сохранении в PNG."""
    mse = mse_per_image(x.clamp(0, 1), ref).clamp_min(1e-10)
    return 10 * torch.log10(data_range ** 2 / mse)


def _gaussian_window(size=11, sigma=1.5, channels=3, device="cpu"):
    """Гауссово окно 11×11, σ = 1.5 (как в оригинальной статье SSIM), отдельное для каждого канала."""
    coords = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :])[None, None]          # (1,1,11,11)
    return w.expand(channels, 1, size, size).contiguous()


def ssim_per_image(x, ref, data_range=1.0, size=11, sigma=1.5):
    """SSIM = l·c·s: сравнение яркости (средних), контраста (std) и структуры (корреляции) в локальном окне.

    SSIM(x, y) = (2μxμy + C1)(2σxy + C2) / ((μx² + μy² + C1)(σx² + σy² + C2)),
    C1 = (0.01·L)², C2 = (0.03·L)². Окна без паддинга (valid), среднее по окнам и каналам.
    """
    x = x.clamp(0, 1)
    c = x.shape[1]
    w = _gaussian_window(size, sigma, c, x.device)
    conv = lambda t: F.conv2d(t, w, groups=c)           # локальное среднее по гауссову окну
    mu_x, mu_y = conv(x), conv(ref)
    sxx = conv(x * x) - mu_x ** 2                       # локальная дисперсия
    syy = conv(ref * ref) - mu_y ** 2
    sxy = conv(x * ref) - mu_x * mu_y                   # локальная ковариация
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return ssim_map.flatten(1).mean(1)


@torch.no_grad()
def evaluate_images(pred, ref, batch=2000):
    """Возвращает словарь тензоров (N,) на CPU: mse, psnr, ssim."""
    out = {"mse": [], "psnr": [], "ssim": []}
    for i in range(0, len(pred), batch):
        p, r = pred[i:i + batch], ref[i:i + batch]
        out["mse"].append(mse_per_image(p.clamp(0, 1), r).cpu())
        out["psnr"].append(psnr_per_image(p, r).cpu())
        out["ssim"].append(ssim_per_image(p, r).cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def summarize(m):
    """Средние метрики и стандартная ошибка среднего PSNR."""
    n = len(m["psnr"])
    return {"psnr": m["psnr"].mean().item(), "psnr_se": (m["psnr"].std() / n ** 0.5).item(),
            "ssim": m["ssim"].mean().item(), "mse": m["mse"].mean().item()}
