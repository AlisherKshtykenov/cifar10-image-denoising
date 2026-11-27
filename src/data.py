"""Загрузка CIFAR-10 из parquet, разбиение train/val/test и модель порчи картинок (гауссов шум)."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]

SIGMA = 0.1          # основной уровень шума: std 0.1 в шкале [0, 1] (≈ 25/255)
EVAL_SEED = 1234     # фиксированный шум для val/test: все модели видят одинаковые испорченные картинки


def _decode(df):
    """PNG-байты из parquet -> массив uint8 (N, 32, 32, 3) и метки int64."""
    x = np.stack([np.array(Image.open(io.BytesIO(r["bytes"])).convert("RGB")) for r in df["img"]])
    return x, df["label"].to_numpy(dtype=np.int64)


def load_cifar10():
    """(x_train, y_train, x_test, y_test) в uint8. Сырые parquet не меняются, кэш в data/processed/."""
    cache = DATA_PROCESSED / "cifar10.npz"
    if cache.exists():
        d = np.load(cache)
        return d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    folder = DATA_RAW / "hf_cifar10"
    x_train, y_train = _decode(pd.read_parquet(folder / "train.parquet"))
    x_test, y_test = _decode(pd.read_parquet(folder / "test.parquet"))
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    return x_train, y_train, x_test, y_test


def split_train_val(x, y, val_size=5000, seed=42):
    """Стратифицированно отделяет валидацию от train: тест не участвует в выборе модели и эпохи."""
    return train_test_split(x, y, test_size=val_size, stratify=y, random_state=seed)


def to_tensor(x_uint8, device="cpu"):
    """uint8 (N,H,W,C) -> float (N,C,H,W) в [0, 1].

    Нормализацию mean/std не делаем: выход сети это картинка, удобнее, чтобы вход и выход жили в одной шкале [0, 1].
    """
    return torch.from_numpy(x_uint8).to(device).permute(0, 3, 1, 2).float().div_(255)


def add_noise(x, sigma, generator=None):
    """Аддитивный белый гауссов шум (AWGN): y = x + n, n ~ N(0, sigma^2), независимо по пикселям и каналам.

    Без обрезки до [0, 1], как в классической постановке задачи денойзинга (DnCNN, BM3D).
    sigma может быть числом или тензором (B,1,1,1) для «слепого» обучения с разным шумом.
    """
    noise = torch.randn(x.shape, generator=generator, device="cpu").to(x.device) if generator is not None \
        else torch.randn_like(x)
    return x + sigma * noise


def fixed_noisy(x, sigma, seed=EVAL_SEED):
    """Детерминированный шум для оценки: один и тот же для всех моделей и запусков."""
    g = torch.Generator().manual_seed(seed)
    return add_noise(x, sigma, generator=g)


def prepare_data(device, seed=42):
    """Разбиение 45k/5k/10k, тензоры [0, 1] на устройстве (~0.7 ГБ) и фиксированные шумные val/test."""
    x_tr, y_tr, x_te, y_te = load_cifar10()
    x_tr, x_va, y_tr, y_va = split_train_val(x_tr, y_tr, seed=seed)
    d = {"x_train": to_tensor(x_tr, device), "x_val": to_tensor(x_va, device), "x_test": to_tensor(x_te, device),
         "y_train": y_tr, "y_val": y_va, "y_test": y_te}
    d["x_val_noisy"] = fixed_noisy(d["x_val"], SIGMA, seed=EVAL_SEED)
    d["x_test_noisy"] = fixed_noisy(d["x_test"], SIGMA, seed=EVAL_SEED + 1)
    return d
