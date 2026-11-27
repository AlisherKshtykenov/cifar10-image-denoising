"""Список всех экспериментов. Запуск обучения всех моделей: python3 -u -m src.experiments"""
import sys

from .data import SIGMA
from .train import get_device, prepare_data, run_experiment

EPOCHS = 20

# Основные модели: все на одном шуме σ = 0.1, один и тот же оптимизатор, эпохи и аугментация.
MAIN = [
    {"name": "m1_dense_ae", "arch": "dense_ae", "epochs": EPOCHS},
    {"name": "m2_conv_ae", "arch": "conv_ae", "epochs": EPOCHS},
    {"name": "m3_conv_vae", "arch": "conv_vae", "epochs": EPOCHS, "beta": 1.0},
    {"name": "m4_unet", "arch": "unet", "epochs": EPOCHS},
    {"name": "m5_dncnn", "arch": "dncnn", "epochs": EPOCHS},
]

# Ablation: у лучших архитектур отключаем по одной идее.
ABLATION = [
    {"name": "a1_unet_noskip", "arch": "unet", "epochs": EPOCHS, "model_kwargs": {"skip": False}},
    {"name": "a2_dncnn_noresidual", "arch": "dncnn", "epochs": EPOCHS, "model_kwargs": {"residual": False}},
    {"name": "a4_dense_ae_tuned", "arch": "dense_ae", "epochs": 60,
     "model_kwargs": {"bottleneck": 512, "linear_code": True}},   # дать Dense AE шанс: шире код, без ReLU, в 3 раза дольше
    {"name": "a3_unet_residual", "arch": "unet", "epochs": EPOCHS, "model_kwargs": {"residual": True}},
]

# Слепой денойзер: один и тот же DnCNN, но обучен на σ ~ U[0, 0.3] (уровень шума заранее неизвестен).
BLIND = [
    {"name": "b1_dncnn_blind", "arch": "dncnn", "epochs": EPOCHS, "sigma_range": [0.0, 0.3]},
]

ALL = MAIN + ABLATION + BLIND
BY_NAME = {c["name"]: c for c in ALL}

if __name__ == "__main__":
    names = sys.argv[1:] or [c["name"] for c in ALL]
    data = prepare_data(get_device())
    print(f"sigma={SIGMA}, train {tuple(data['x_train'].shape)}, device {data['x_train'].device}", flush=True)
    for name in names:
        _, _, s = run_experiment(BY_NAME[name], data)
        print("DONE", s, flush=True)
