"""World-model training loop shared by Method 1 and Method 2."""
from __future__ import annotations

import csv
import os
from typing import Dict, Optional, Sequence

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data.dataset import TrajectoryDataset, split_files
from .models.world_model import WorldModel


def build_datasets(data_dirs: Sequence[str], cfg: dict):
    m = cfg["model"]
    train_files, val_files = split_files(data_dirs, cfg["train"].get("val_fraction", 0.1), cfg.get("seed", 0))
    kw = dict(num_hist=m["num_hist"], num_pred=m.get("num_pred", 1), frameskip=m["frameskip"])
    train = TrajectoryDataset(data_dirs, files=train_files, **kw)
    val = TrajectoryDataset(data_dirs, files=val_files, **kw) if val_files else None
    return train, val


def build_world_model(cfg: dict, wm_action_dim: int, device) -> WorldModel:
    return WorldModel(cfg["model"], action_dim=wm_action_dim).to(device)


def save_checkpoint(wm: WorldModel, cfg: dict, path: str, extra: Optional[dict] = None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state = {k: v for k, v in wm.state_dict().items() if not (wm.encoder.frozen and k.startswith("encoder."))}
    torch.save({"model": state, "cfg": cfg, "action_dim": wm.action_dim, **(extra or {})}, path)


def load_checkpoint(path: str, device) -> WorldModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    wm = WorldModel(ckpt["cfg"]["model"], action_dim=ckpt["action_dim"]).to(device)
    missing, unexpected = wm.load_state_dict(ckpt["model"], strict=False)
    bad = [k for k in missing if not k.startswith("encoder.")]
    if bad or unexpected:
        raise RuntimeError(f"Checkpoint mismatch. missing={bad} unexpected={unexpected}")
    wm.eval()
    return wm


@torch.no_grad()
def evaluate(wm: WorldModel, loader: DataLoader, device) -> Dict[str, float]:
    wm.eval()
    sums: Dict[str, float] = {}
    n = 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        out = wm.loss(batch)
        bs = batch["obs"].shape[0]
        for k, v in out.items():
            sums[k] = sums.get(k, 0.0) + v.item() * bs
        n += bs
    return {k: v / max(n, 1) for k, v in sums.items()}


def train_world_model(
    wm: WorldModel,
    train_set: TrajectoryDataset,
    val_set: Optional[TrajectoryDataset],
    cfg: dict,
    out_dir: str,
    device,
    epochs: Optional[int] = None,
    tag: str = "",
) -> Dict[str, float]:
    t = cfg["train"]
    epochs = epochs if epochs is not None else t["epochs"]
    loader = DataLoader(train_set, batch_size=t["batch_size"], shuffle=True,
                        num_workers=t.get("num_workers", 4), drop_last=len(train_set) > t["batch_size"],
                        pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=t["batch_size"], num_workers=t.get("num_workers", 4)) if val_set else None
    params = [p for p in wm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(t["lr"]), weight_decay=float(t.get("weight_decay", 1e-4)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(loader)))
    use_amp = device.type == "cuda" and t.get("amp", True)

    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train_log.csv")
    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="")
    writer = csv.writer(logf)
    if new_log:
        writer.writerow(["tag", "epoch", "train_loss", "val_loss", "val_pred_loss", "lr"])

    best_val, last = float("inf"), {}
    for ep in range(1, epochs + 1):
        wm.train()
        running, count = 0.0, 0
        pbar = tqdm(loader, desc=f"{tag}epoch {ep}/{epochs}", leave=False)
        for batch in pbar:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = wm.loss(batch)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(params, t.get("grad_clip", 1.0))
            opt.step()
            sched.step()
            running += out["loss"].item()
            count += 1
            pbar.set_postfix(loss=f"{running / count:.4f}")
        train_loss = running / max(count, 1)
        val = evaluate(wm, val_loader, device) if val_loader else {}
        val_loss = val.get("loss", train_loss)
        writer.writerow([tag, ep, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{val.get('pred_loss', float('nan')):.6f}",
                         f"{sched.get_last_lr()[0]:.2e}"])
        logf.flush()
        print(f"[{tag}epoch {ep}] train={train_loss:.5f} val={val_loss:.5f}")
        save_checkpoint(wm, cfg, os.path.join(out_dir, "last.pt"), {"epoch": ep})
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(wm, cfg, os.path.join(out_dir, "best.pt"), {"epoch": ep, "val_loss": val_loss})
        last = {"train_loss": train_loss, "val_loss": val_loss}
    logf.close()
    return last
