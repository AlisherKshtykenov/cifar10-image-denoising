"""Модели восстановления картинок 3×32×32 -> 3×32×32.

dense_ae  — полносвязный денойзинг-автоэнкодер (DAE), бутылочное горлышко 256.
conv_ae   — свёрточный автоэнкодер (CAE): 32→16→8, горлышко 8×8×64.
conv_vae  — вариационный автоэнкодер (VAE) той же формы, латент 8×8×16 с репараметризацией.
unet      — U-Net: энкодер-декодер со skip connections (пробросами) на каждом уровне.
dncnn     — DnCNN (Zhang et al., 2017): 17 свёрток 3×3 без даунсэмплинга, BatchNorm, residual learning (предсказывает шум).
"""
import torch
from torch import nn


class DenseAE(nn.Module):
    def __init__(self, hidden=1024, bottleneck=256, linear_code=False):
        super().__init__()
        d = 3 * 32 * 32
        # linear_code=True: код без ReLU (ReLU в горлышке обнуляет часть кода и «убивает» нейроны)
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(d, hidden), nn.ReLU(),
                                     nn.Linear(hidden, bottleneck), *([] if linear_code else [nn.ReLU()]))
        self.decoder = nn.Sequential(nn.Linear(bottleneck, hidden), nn.ReLU(),
                                     nn.Linear(hidden, d), nn.Sigmoid())   # выход в [0, 1]

    def forward(self, x):
        return self.decoder(self.encoder(x)).view(-1, 3, 32, 32)


def conv_block(cin, cout):
    """Две свёртки 3×3 + BatchNorm + ReLU: базовый блок CAE и U-Net."""
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ConvAE(nn.Module):
    """Энкодер сжимает 3×32×32 = 3072 чисел до 64×8×8 = 4096 карт признаков, но с потерей пространственного разрешения в 4 раза."""

    def __init__(self, ch=(32, 64), latent=64):
        super().__init__()
        c1, c2 = ch
        self.encoder = nn.Sequential(conv_block(3, c1), nn.MaxPool2d(2),       # 32 -> 16
                                     conv_block(c1, c2), nn.MaxPool2d(2),      # 16 -> 8
                                     nn.Conv2d(c2, latent, 3, padding=1), nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(nn.ConvTranspose2d(latent, c2, 2, stride=2), conv_block(c2, c2),   # 8 -> 16
                                     nn.ConvTranspose2d(c2, c1, 2, stride=2), conv_block(c1, c1),        # 16 -> 32
                                     nn.Conv2d(c1, 3, 1), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


class ConvVAE(nn.Module):
    """VAE: энкодер выдаёт не точку, а распределение N(μ, σ²) в латенте; декодер учится по сэмплу z = μ + σ·ε.

    Лосс = MSE реконструкции + β·KL(q(z|x) || N(0, I)). KL тянет латент к стандартному нормальному,
    это нужно для генерации, но для восстановления это дополнительное ограничение -> картинки мутнее.
    """

    def __init__(self, ch=(32, 64), latent=16):
        super().__init__()
        c1, c2 = ch
        self.encoder = nn.Sequential(conv_block(3, c1), nn.MaxPool2d(2), conv_block(c1, c2), nn.MaxPool2d(2))
        self.mu = nn.Conv2d(c2, latent, 1)
        self.logvar = nn.Conv2d(c2, latent, 1)
        self.decoder = nn.Sequential(nn.Conv2d(latent, c2, 3, padding=1), nn.ReLU(inplace=True),
                                     nn.ConvTranspose2d(c2, c2, 2, stride=2), conv_block(c2, c2),
                                     nn.ConvTranspose2d(c2, c1, 2, stride=2), conv_block(c1, c1),
                                     nn.Conv2d(c1, 3, 1), nn.Sigmoid())
        self.kl = torch.zeros(())

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.mu(h), self.logvar(h).clamp(-10, 10)
        if self.training:
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)          # трюк репараметризации
        else:
            z = mu                                                           # при оценке берём среднее
        # KL между N(μ, σ²) и N(0, 1) в замкнутом виде, сумма по латенту, среднее по батчу
        self.kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).flatten(1).sum(1).mean()
        return self.decoder(z)


class UNet(nn.Module):
    """U-Net (Ronneberger et al., 2015). Skip connections передают декодеру мелкие детали прямо из энкодера,
    поэтому горлышку не нужно «помнить» каждый пиксель: оно отвечает за контекст, пробросы за детали.
    skip=False превращает U-Net в обычный глубокий свёрточный автоэнкодер (ablation)."""

    def __init__(self, ch=(32, 64, 128, 256), skip=True, residual=False):
        super().__init__()
        self.skip, self.residual = skip, residual
        c1, c2, c3, c4 = ch
        self.e1, self.e2, self.e3 = conv_block(3, c1), conv_block(c1, c2), conv_block(c2, c3)
        self.pool = nn.MaxPool2d(2)
        self.mid = conv_block(c3, c4)                                     # 4×4
        self.u3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.d3 = conv_block(c3 * (2 if skip else 1), c3)
        self.u2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.d2 = conv_block(c2 * (2 if skip else 1), c2)
        self.u1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.d1 = conv_block(c1 * (2 if skip else 1), c1)
        self.out = nn.Conv2d(c1, 3, 1)

    def _cat(self, up, enc):
        return torch.cat([up, enc], 1) if self.skip else up

    def forward(self, x):
        e1 = self.e1(x)                     # 32×32
        e2 = self.e2(self.pool(e1))         # 16×16
        e3 = self.e3(self.pool(e2))         # 8×8
        m = self.mid(self.pool(e3))         # 4×4
        d3 = self.d3(self._cat(self.u3(m), e3))
        d2 = self.d2(self._cat(self.u2(d3), e2))
        d1 = self.d1(self._cat(self.u1(d2), e1))
        y = self.out(d1)
        return x - y if self.residual else y   # residual: сеть предсказывает шум


class DnCNN(nn.Module):
    """DnCNN: Conv+ReLU, (depth-2)×(Conv+BN+ReLU), Conv. Разрешение не меняется, рецептивное поле (2·depth+1)² = 35×35.

    residual=True: сеть предсказывает шум n̂ = R(y), ответ x̂ = y - n̂. Шум проще чистой картинки
    (близок к N(0, σ²), без структуры), поэтому его легче выучить, а тождественное отображение получается «бесплатно».
    """

    def __init__(self, depth=17, width=64, residual=True):
        super().__init__()
        self.residual = residual
        layers = [nn.Conv2d(3, width, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(width, 3, 3, padding=1))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        r = self.body(x)
        return x - r if self.residual else r


ARCHS = {"dense_ae": DenseAE, "conv_ae": ConvAE, "conv_vae": ConvVAE, "unet": UNet, "dncnn": DnCNN}


def build_model(arch, **kwargs):
    return ARCHS[arch](**kwargs)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
