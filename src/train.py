"""Обучение моделей денойзинга на GPU (Apple MPS / CUDA / CPU) с кэшем весов и логов.

run_experiment(cfg) обучает модель один раз, сохраняет веса в weights/ и историю в results/logs/.
Повторный вызов с тем же именем читает кэш, поэтому ноутбук перезапускается за минуты.
"""
import json
import time

import torch
import torch.nn.functional as F

from .data import ROOT, SIGMA, add_noise, prepare_data
from .metrics import evaluate_images, psnr_per_image, summarize
from .models import ConvVAE, build_model, count_params

WEIGHTS = ROOT / "weights"
LOGS = ROOT / "results" / "logs"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, x, batch_size=1000):
    """Восстановление в режиме eval (BatchNorm берёт накопленную статистику, VAE берёт μ вместо сэмпла)."""
    model.eval()
    return torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])


def sample_sigma(cfg, b, device):
    """Фиксированный σ или случайный σ ~ U[lo, hi] для каждой картинки («слепой» денойзер)."""
    if "sigma_range" in cfg:
        lo, hi = cfg["sigma_range"]
        return torch.empty(b, 1, 1, 1, device=device).uniform_(lo, hi)
    return cfg.get("sigma", SIGMA)


def train(cfg, data, verbose=True):
    """Mini-batch обучение. Чистая картинка -> шум на лету (новый каждый батч) -> модель -> лосс с чистой картинкой.

    Лучшая эпоха выбирается по PSNR на валидации, тест считается один раз в конце.
    """
    torch.manual_seed(cfg.get("seed", 42))
    device = data["x_train"].device
    model = build_model(cfg["arch"], **cfg.get("model_kwargs", {})).to(device)
    is_vae = isinstance(model, ConvVAE)
    beta = cfg.get("beta", 1.0)
    loss_fn = F.l1_loss if cfg.get("loss") == "l1" else F.mse_loss
    bs, n, epochs = cfg.get("batch_size", 128), len(data["x_train"]), cfg["epochs"]
    steps = (n + bs - 1) // bs
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)   # lr плавно падает до 0

    history, best_psnr, best_state, best_epoch = [], -1.0, None, 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        order = torch.randperm(n, device=device)
        run_loss = torch.zeros((), device=device)
        for i in range(steps):
            clean = data["x_train"][order[i * bs:(i + 1) * bs]]
            flip = torch.rand(len(clean), 1, 1, 1, device=device) < 0.5
            clean = torch.where(flip, clean.flip(3), clean)                  # аугментация: отражение по горизонтали
            noisy = add_noise(clean, sample_sigma(cfg, len(clean), device))  # новый шум каждый раз: нельзя запомнить
            out = model(noisy)                                               # прямой проход
            loss = loss_fn(out, clean)                                       # сравниваем с ЧИСТОЙ картинкой
            if is_vae:
                loss = loss + beta * model.kl / clean[0].numel()             # KL на пиксель, в одной шкале с MSE
            opt.zero_grad(set_to_none=True)                                  # обнулить старые градиенты
            loss.backward()                                                  # backpropagation
            opt.step()                                                       # шаг AdamW
            sched.step()                                                     # cosine lr каждый батч
            run_loss += loss.detach() * len(clean)
        train_loss = run_loss.item() / n
        val_pred = predict(model, data["x_val_noisy"])
        val_mse = F.mse_loss(val_pred.clamp(0, 1), data["x_val"]).item()
        val_psnr = psnr_per_image(val_pred, data["x_val"]).mean().item()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_mse": val_mse, "val_psnr": val_psnr,
                        "sec": time.perf_counter() - t0})
        if val_psnr > best_psnr:
            best_psnr, best_epoch = val_psnr, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"[{cfg['name']}] ep {epoch:3d} train {train_loss:.5f} val mse {val_mse:.5f} "
                  f"psnr {val_psnr:.2f} {history[-1]['sec']:.1f}s", flush=True)

    model.load_state_dict(best_state)                                        # лучшая по val эпоха
    val_m = summarize(evaluate_images(predict(model, data["x_val_noisy"]), data["x_val"]))
    test_m = summarize(evaluate_images(predict(model, data["x_test_noisy"]), data["x_test"]))
    summary = {"name": cfg["name"], "arch": cfg["arch"], "params": count_params(model), "best_epoch": best_epoch,
               "val_psnr": val_m["psnr"], "val_ssim": val_m["ssim"],
               "test_psnr": test_m["psnr"], "test_psnr_se": test_m["psnr_se"], "test_ssim": test_m["ssim"],
               "test_mse": test_m["mse"], "train_minutes": (time.perf_counter() - start) / 60,
               "device": device.type}
    return model, history, summary


def load_model(cfg, device=None):
    device = device or get_device()
    model = build_model(cfg["arch"], **cfg.get("model_kwargs", {})).to(device)
    model.load_state_dict(torch.load(WEIGHTS / f"{cfg['name']}.pt", map_location=device))
    return model.eval()


def run_experiment(cfg, data=None, force=False, verbose=True):
    """Обучает или берёт из кэша. Возвращает (model, history, summary)."""
    WEIGHTS.mkdir(exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    w_path, log_path = WEIGHTS / f"{cfg['name']}.pt", LOGS / f"{cfg['name']}.json"
    if log_path.exists() and w_path.exists() and not force:
        rec = json.loads(log_path.read_text())
        device = data["x_train"].device if data is not None else get_device()
        return load_model(cfg, device), rec["history"], rec["summary"]
    data = data or prepare_data(get_device())
    model, history, summary = train(cfg, data, verbose=verbose)
    torch.save(model.state_dict(), w_path)
    log_path.write_text(json.dumps({"config": cfg, "history": history, "summary": summary}, indent=1))
    return model, history, summary
