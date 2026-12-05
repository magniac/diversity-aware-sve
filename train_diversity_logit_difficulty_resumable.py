import argparse
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

from sve import SVE


# name: (class, num_classes, train kwargs, val kwargs or None, test kwargs)
DATASETS = {
    "flowers102": (datasets.Flowers102, 102, {"split": "train"}, {"split": "val"}, {"split": "test"}),
    "dtd": (datasets.DTD, 47, {"split": "train"}, {"split": "val"}, {"split": "test"}),
    "aircraft": (datasets.FGVCAircraft, 100, {"split": "train"}, {"split": "val"}, {"split": "test"}),
    "pets": (datasets.OxfordIIITPet, 37, {"split": "trainval"}, None, {"split": "test"}),
    "food101": (datasets.Food101, 101, {"split": "train"}, None, {"split": "test"}),
    "cifar100": (datasets.CIFAR100, 100, {"train": True}, None, {"train": False}),
}


def parse_args():
    p = argparse.ArgumentParser("Diversity-aware Singular Value Ensemble on DINO")
    p.add_argument("--dataset", default="flowers102", choices=list(DATASETS))
    p.add_argument("--data_root", default="./data")
    p.add_argument("--backbone", default="vit_small_patch16_224.dino")
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--n_members", type=int, default=4)
    p.add_argument("--init_std", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--out", default="checkpoints/diversity")
    p.add_argument("--resume", nargs="?", const="auto", default=None,
                   help="Resume from a latest checkpoint; bare --resume uses --out/latest_*.pth")
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)

    # New settings for difficulty-weighted mutual information.
    p.add_argument("--lambda_div", type=float, default=0.1)
    p.add_argument("--div_warmup_fraction", type=float, default=0.5)
    p.add_argument("--difficulty_gamma", type=float, default=1.0,
                   help="Difficulty exponent. gamma=1 reproduces original loss; gamma>1 concentrates on harder examples.")
    p.add_argument("--normalize_difficulty", action="store_true",
                   help="Rescale powered weights per batch to match mean original (1-p_true) weight. For gamma=1, identical to original objective.")
    p.add_argument("--difficulty_source", choices=("prob", "logit"), default="prob",
                   help="Whether difficulty uses the mean of member probabilities or the softmax of mean member logits.")
    p.add_argument("--weight_mode", choices=("batch_unit", "ema_unit"), required=True,
                   help="New experiments: normalize difficulty^gamma to unit mean per batch, or using an EMA of its batch mean.")
    p.add_argument("--ema_beta", type=float, default=0.99,
                   help="EMA decay used only for ema_unit (default 0.99).")
    p.add_argument("--weight_cap", type=float, default=None,
                   help="Optional cap on normalized difficulty weights; no cap by default.")
    args = p.parse_args()
    if not 0 <= args.ema_beta < 1:
        p.error("--ema_beta must be in [0, 1)")
    if args.weight_cap is not None and (not math.isfinite(args.weight_cap) or args.weight_cap <= 0):
        p.error("--weight_cap must be positive and finite")
    if args.normalize_difficulty:
        p.error("--normalize_difficulty is the OLD gamma=2 normalization. Use --weight_mode instead.")
    if not math.isfinite(args.difficulty_gamma) or args.difficulty_gamma <= 0:
        p.error("--difficulty_gamma must be finite and positive")
    if args.lambda_div < 0:
        p.error("--lambda_div must be nonnegative")
    if not 0 <= args.div_warmup_fraction <= 1:
        p.error("--div_warmup_fraction must be in [0, 1]")
    return args


def get_loaders(args):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4),
        transforms.ToTensor(), norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(args.image_size * 256 / 224)),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(), norm,
    ])

    cls, num_classes, train_kw, val_kw, test_kw = DATASETS[args.dataset]
    make = lambda kw, tf: cls(root=args.data_root, download=True, transform=tf, **kw)

    train_ds, test_ds = make(train_kw, train_tf), make(test_kw, eval_tf)
    if val_kw is not None:
        val_ds = make(val_kw, eval_tf)
    else:
        idx = list(range(len(train_ds)))
        random.Random(args.seed).shuffle(idx)
        n_val = int(len(idx) * args.val_fraction)
        val_ds = Subset(make(train_kw, eval_tf), idx[:n_val])
        train_ds = Subset(train_ds, idx[n_val:])

    # Identical deterministic subsetting to train.py.
    if args.max_train_samples is not None:
        n_samples = min(args.max_train_samples, len(train_ds))
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(len(train_ds), size=n_samples, replace=False)
        train_ds = Subset(train_ds, indices.tolist())

    if args.max_val_samples is not None:
        n = min(args.max_val_samples, len(val_ds))
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(len(val_ds), size=n, replace=False)
        val_ds = Subset(val_ds, indices.tolist())

    if args.max_test_samples is not None:
        n = min(args.max_test_samples, len(test_ds))
        rng = np.random.default_rng(args.seed + 1)
        indices = rng.choice(len(test_ds), size=n, replace=False)
        test_ds = Subset(test_ds, indices.tolist())

    loader = lambda ds, shuffle: DataLoader(
        ds, batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.num_workers, pin_memory=(args.device == "cuda"),
    )
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}", flush=True)
    return loader(train_ds, True), loader(val_ds, False), loader(test_ds, False), num_classes


class DifficultyNormalizer:
    """Tracks the EMA of mean (1-p_true)^gamma on the training batches only.

    On the first batch, bootstrap from that batch to avoid an arbitrary initial
    scale. For later batches, *use the previous EMA* then update it, which
    avoids letting the current batch influence its own normalization statistic.
    Its state persists across epochs and is included in latest checkpoints.
    """

    def __init__(self, mode, beta=0.99, weight_cap=None):
        self.mode = mode
        self.beta = beta
        self.weight_cap = weight_cap
        self.ema = None

    def normalize(self, powered):
        batch_mean = powered.detach().mean()
        if self.mode == "batch_unit":
            denominator = batch_mean
        else:
            if self.ema is None:
                self.ema = batch_mean.clone()
            denominator = self.ema
        weights = powered / denominator.clamp_min(1e-6)
        if self.weight_cap is not None:
            weights = weights.clamp(max=self.weight_cap)
        if self.mode == "ema_unit":
            # Avoid keeping a graph or synchronizing with the host.
            self.ema = self.beta * self.ema + (1 - self.beta) * batch_mean
        return weights, batch_mean

    def state_dict(self):
        return {"ema": None if self.ema is None else self.ema.detach().cpu()}

    def load_state_dict(self, state, device):
        value = state["ema"]
        self.ema = None if value is None else value.detach().to(device)


def weighted_mi_loss(logits, labels, gamma, normalizer, difficulty_source="prob"):
    """Return negative weighted MI, mean MI, mean weight, batch mean difficulty^gamma.

    MI always uses member probabilities; only the true-class probability
    used for difficulty changes with difficulty_source.
    """
    probs = logits.float().softmax(dim=-1)
    mean_probs = probs.mean(dim=1)
    eps = 1e-8
    predictive_entropy = -(mean_probs * mean_probs.clamp_min(eps).log()).sum(dim=-1)
    member_entropy = -(probs * probs.clamp_min(eps).log()).sum(dim=-1).mean(dim=1)
    mi = predictive_entropy - member_entropy
    if difficulty_source == "prob":
        difficulty_probs = mean_probs
    elif difficulty_source == "logit":
        difficulty_probs = logits.float().mean(dim=1).softmax(dim=-1)
    else:
        raise ValueError(f"Unknown difficulty_source: {difficulty_source}")
    p_true = difficulty_probs.gather(1, labels[:, None]).squeeze(1)
    powered = (1.0 - p_true).detach().pow(gamma)
    weights, batch_power_mean = normalizer.normalize(powered)
    return (-(weights * mi).mean(), mi.mean().detach(),
            weights.mean().detach(), batch_power_mean.detach())


def train_one_epoch(model, loader, optimizer, scaler, args, epoch, normalizer):
    model.train()
    loss_sum = torch.zeros((), device=args.device)
    ce_sum = torch.zeros((), device=args.device)
    mi_sum = torch.zeros((), device=args.device)
    weighted_mi_sum = torch.zeros((), device=args.device)
    weight_sum = torch.zeros((), device=args.device)
    powered_sum = torch.zeros((), device=args.device)
    lambda_sum = 0.0
    correct = torch.zeros((), device=args.device)
    n = 0

    total_steps = args.epochs * len(loader)
    warmup_steps = int(total_steps * args.div_warmup_fraction)

    for batch_idx, (x, y) in enumerate(tqdm(loader, desc=f"Training {epoch + 1}/{args.epochs}", leave=True)):
        x, y = x.to(args.device), y.to(args.device)
        global_step = epoch * len(loader) + batch_idx
        lambda_t = (
            args.lambda_div
            if warmup_steps == 0
            else args.lambda_div * min(1.0, global_step / warmup_steps)
        )

        with torch.autocast(args.device, enabled=args.amp):
            logits = model(x)  # [B, M, C]
            ce_loss = F.cross_entropy(
                logits.flatten(0, 1),
                y.repeat_interleave(args.n_members),
            )
            div_loss, mean_mi, mean_weight, mean_power = weighted_mi_loss(
                logits, y, gamma=args.difficulty_gamma, normalizer=normalizer,
                difficulty_source=args.difficulty_source
            )
            loss = ce_loss + lambda_t * div_loss

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            b = len(y)
            loss_sum += loss.detach() * b
            ce_sum += ce_loss.detach() * b
            mi_sum += mean_mi * b
            weighted_mi_sum += (-div_loss.detach()) * b
            weight_sum += mean_weight * b
            powered_sum += mean_power * b
            lambda_sum += lambda_t * b
            correct += logits.detach().mean(1).argmax(1).eq(y).sum()
            n += b

    return {
        "loss": loss_sum.item() / n,
        "ce": ce_sum.item() / n,
        "mi": mi_sum.item() / n,
        "weighted_mi": weighted_mi_sum.item() / n,
        "weight_avg": weight_sum.item() / n,
        "difficulty_power_avg": powered_sum.item() / n,
        "difficulty_ema": None if normalizer.ema is None else normalizer.ema.item(),
        "lambda_avg": lambda_sum / n,
        "acc": correct.item() / n,
    }


@torch.no_grad()
def predict(model, loader, device, desc="Evaluation"):
    """Preserve baseline evaluation: softmax of mean member logits."""
    model.eval()
    logits, labels = [], []
    for x, y in tqdm(loader, desc=desc, leave=True):
        logits.append(model(x.to(device)).float().mean(1).cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def ece_score(probs, labels, n_bins=15):
    conf, pred = probs.max(1)
    acc = pred.eq(labels).float()
    bins = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean() * (conf[m].mean() - acc[m].mean()).abs()
    return float(ece)


def metrics(logits, labels, T=1.0):
    probs = F.softmax(logits / T, dim=1)
    onehot = F.one_hot(labels, probs.shape[1]).float()
    return {
        "acc": probs.argmax(1).eq(labels).float().mean().item(),
        "nll": F.cross_entropy(logits / T, labels).item(),
        "brier": ((probs - onehot) ** 2).sum(1).mean().item(),
        "ece": ece_score(probs, labels),
    }


def fit_temperature(logits, labels):
    T = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([T], lr=0.01, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / T, labels)
        loss.backward()
        return loss

    opt.step(closure)
    return T.item()


def checkpoint_config(args):
    """Settings that must agree for a faithful continuation."""
    fields = (
        "dataset", "data_root", "backbone", "image_size", "n_members", "init_std",
        "epochs", "warmup_epochs", "batch_size", "lr", "weight_decay",
        "grad_clip", "val_fraction", "num_workers", "seed", "amp",
        "max_train_samples", "max_val_samples", "max_test_samples",
    )
    if hasattr(args, "lambda_div"):
        fields += ("lambda_div", "div_warmup_fraction", "difficulty_gamma",
                   "weight_mode", "ema_beta", "weight_cap", "difficulty_source")
    return {key: getattr(args, key) for key in fields}


def rng_snapshot():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state") and torch.backends.mps.is_available():
        state["torch_mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if "torch_mps" in state and torch.backends.mps.is_available() and hasattr(torch.mps, "set_rng_state"):
        torch.mps.set_rng_state(state["torch_mps"])


def save_latest(path, model, optimizer, scheduler, scaler, args, epoch, best, best_checkpoint, normalizer):
    # Save only at an epoch boundary. Write atomically to avoid partially written checkpoints.
    payload = {
        "format_version": 1,
        "completed_epoch": epoch + 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "best_val_acc": best,
        "best_checkpoint": best_checkpoint,
        "config": checkpoint_config(args),
        "rng": rng_snapshot(),
        "difficulty_normalizer": normalizer.state_dict(),
    }
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def resume_from(path, model, optimizer, scheduler, scaler, args, normalizer):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    # weights_only=False is needed for Python / NumPy RNG states. Load only YOUR trusted checkpoints.
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("format_version") != 1 or "optimizer" not in saved:
        raise ValueError("Not a resumable checkpoint. Supply latest_*.pth, not the best-model weights file.")
    expected = checkpoint_config(args)
    previous = saved["config"]
    mismatched = [(k, previous.get(k), v) for k, v in expected.items() if previous.get(k) != v]
    if mismatched:
        detail = "\n".join(f"  {k}: saved={old!r}, current={new!r}" for k, old, new in mismatched)
        raise ValueError("Resume configuration differs from saved run:\n" + detail)
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    scaler.load_state_dict(saved["scaler"])
    restore_rng(saved["rng"])
    normalizer.load_state_dict(saved["difficulty_normalizer"], args.device)
    return saved["completed_epoch"], saved["best_val_acc"], saved["best_checkpoint"]


def main():
    args = parse_args()
    args.device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Device: {args.device}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_loader, val_loader, test_loader, num_classes = get_loaders(args)
    model = SVE(args.backbone, num_classes, args.n_members, args.init_std).to(args.device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in params):,}")

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / args.warmup_epochs
        progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler(enabled=args.amp)
    normalizer = DifficultyNormalizer(args.weight_mode, args.ema_beta, args.weight_cap)

    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, f"sve_{args.dataset}_M{args.n_members}.pth")
    latest = os.path.join(args.out, f"latest_{args.dataset}_M{args.n_members}.pth")
    best = -1.0
    start_epoch = 0

    if args.resume is not None:
        resume_path = latest if args.resume == "auto" else args.resume
        start_epoch, best, _ = resume_from(
            resume_path, model, optimizer, scheduler, scaler, args, normalizer
        )
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(
                f"Best-model checkpoint missing at {ckpt}. "
                "Use the original --out directory when resuming."
            )
        print(f"Resumed after epoch {start_epoch}/{args.epochs}; best val acc={best:.4f}", flush=True)
    print(
        f"Diversity: lambda_max={args.lambda_div}, "
        f"warmup_fraction={args.div_warmup_fraction}, "
        f"difficulty_gamma={args.difficulty_gamma}, "
        f"weight_mode={args.weight_mode}, difficulty_source={args.difficulty_source}, "
        f"ema_beta={args.ema_beta}, "
        f"weight_cap={args.weight_cap}", flush=True
    )

    for epoch in range(start_epoch, args.epochs):
        train = train_one_epoch(model, train_loader, optimizer, scaler, args, epoch, normalizer)
        scheduler.step()
        val_acc = metrics(*predict(model, val_loader, args.device, desc="Validation"))["acc"]
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={train['loss']:.4f} ce={train['ce']:.4f} "
            f"train_acc={train['acc']:.4f} | val_acc={val_acc:.4f} | "
            f"MI={train['mi']:.5f} weighted_MI={train['weighted_mi']:.5f} "
            f"mean_weight={train['weight_avg']:.4f} "
            f"mean_difficulty_power={train['difficulty_power_avg']:.5f} "
            f"difficulty_ema={train['difficulty_ema']} "
            f"avg_lambda={train['lambda_avg']:.4f}",
            flush=True,
        )
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), ckpt)
        save_latest(latest, model, optimizer, scheduler, scaler, args, epoch, best, ckpt, normalizer)
        print(f"Saved resume checkpoint: {latest}", flush=True)

    model.load_state_dict(torch.load(ckpt, map_location=args.device))
    val_logits, val_labels = predict(model, val_loader, args.device, desc="Final validation")
    test_logits, test_labels = predict(model, test_loader, args.device, desc="Testing")
    T = fit_temperature(val_logits, val_labels)

    print(f"\nBest val acc: {best:.4f}")
    for name, t in [("Test", 1.0), (f"Test (T={T:.3f})", T)]:
        m = metrics(test_logits, test_labels, t)
        print(
            f"{name}: acc={m['acc']:.4f} nll={m['nll']:.4f} "
            f"brier={m['brier']:.4f} ece={m['ece']:.4f}"
        )


if __name__ == "__main__":
    main()
