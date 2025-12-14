import json
import math
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

from autohdr.losses import CombinedLoss
from autohdr.train.ema import EMA
from autohdr.utils.logging import get_logger
from autohdr.utils.torch_utils import autocast_if_available, get_amp_dtype, maybe_compile


class Trainer:
    def __init__(
        self,
        cfg: Dict,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        device: torch.device,
    ):
        self.cfg = cfg
        self.model = maybe_compile(model.to(device), cfg.get("torch_compile", False))
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        ocfg = cfg["optim"]
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=ocfg["lr"],
            weight_decay=ocfg.get("weight_decay", 0.0),
            betas=tuple(ocfg.get("betas", (0.9, 0.999))),
        )
        self.scaler = GradScaler(enabled=get_amp_dtype(cfg["precision"]) == torch.float16)
        self.loss_cfg_base = cfg["loss"]
        self.loss_fn = CombinedLoss(self.loss_cfg_base.copy())
        self.ema = EMA(self.model, decay=ocfg.get("ema_decay", 0.999))
        self.amp_dtype = get_amp_dtype(cfg["precision"])
        self.logger = get_logger("trainer")
        self.accum_steps = cfg["data"].get("accum_steps", 1)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=ocfg.get("max_epochs", 1) * len(train_loader)
        )
        self.clip_grad = ocfg.get("clip_grad", 1.0)
        self.log_every = cfg["logging"].get("log_every", 50)
        self.ckpt_every = cfg["logging"].get("ckpt_every", 1)
        self.audit_every = cfg["logging"].get("audit_every", 5)
        self.runs_root = Path(cfg["paths"]["runs_root"])
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.run_name = cfg.get("run_name", "run")
        self.ckpt_dir = self.runs_root / self.run_name
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _step_batch(self, batch, step: int, epoch: int):
        self.model.train()
        if step % self.accum_steps == 0:
            self.optimizer.zero_grad(set_to_none=True)
        meta = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch["meta"].items()}
        with autocast_if_available(self.device, self.amp_dtype):
            pred, aux = self.model(batch["input"].to(self.device), batch["thumb"].to(self.device), meta)
            losses = self.loss_fn(pred, batch["target"].to(self.device), aux)
            loss = losses["total"] / self.accum_steps
        self.scaler.scale(loss).backward()
        if (step + 1) % self.accum_steps == 0:
            if self.clip_grad:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.ema.update(self.model)
        if step % self.log_every == 0:
            msg = f"epoch {epoch} step {step} loss {losses['total'].item():.4f}"
            self.logger.info(msg)

    def validate(self, epoch: int) -> float:
        if self.val_loader is None:
            return 0.0
        self.model.eval()
        total = 0.0
        n = 0
        with torch.no_grad():
            for batch in self.val_loader:
                meta = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch["meta"].items()}
                with autocast_if_available(self.device, self.amp_dtype):
                    pred, aux = self.model(
                        batch["input"].to(self.device), batch["thumb"].to(self.device), meta
                    )
                    losses = self.loss_fn(pred, batch["target"].to(self.device), aux)
                    total += losses["total"].item()
                    n += 1
        val_loss = total / max(1, n)
        self.logger.info(f"epoch {epoch} val_loss {val_loss:.4f}")
        return val_loss

    def save_ckpt(self, epoch: int, is_best: bool = False):
        path = self.ckpt_dir / f"epoch_{epoch}.pt"
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "ema": self.ema.shadow,
        }
        torch.save(state, path)
        if is_best:
            best_path = self.ckpt_dir / "best.pt"
            torch.save(state, best_path)

    def train(self):
        best_val = math.inf
        epochs = self.cfg["optim"]["max_epochs"]
        for epoch in range(1, epochs + 1):
            self._apply_loss_schedule(epoch)
            for step, batch in enumerate(self.train_loader):
                self._step_batch(batch, step, epoch)
            val_loss = self.validate(epoch)
            is_best = val_loss < best_val
            best_val = min(best_val, val_loss)
            if epoch % self.ckpt_every == 0 or is_best:
                self.save_ckpt(epoch, is_best=is_best)
            if self.audit_every and epoch % self.audit_every == 0:
                self.run_audit(epoch)

    def _apply_loss_schedule(self, epoch: int):
        schedule = self.loss_cfg_base.get("schedule")
        if not schedule:
            return
        # schedule is list of {"epoch": int, "weights": {...}}
        current = None
        for entry in schedule:
            if epoch >= entry.get("epoch", 0):
                current = entry
        if current:
            new_w = self.loss_cfg_base.copy()
            new_w.update(current.get("weights", {}))
            self.loss_fn.update_weights(new_w)

    def run_audit(self, epoch: int):
        audit_ids_file = self.cfg["logging"].get("audit_ids")
        if not audit_ids_file:
            return
        path = Path(audit_ids_file)
        if not path.exists():
            return
        ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if not ids:
            return
        # lazy import to avoid cycle
        from autohdr.infer.engine import infer_single

        audit_dir = self.runs_root / self.run_name / "audit" / f"epoch_{epoch}"
        audit_dir.mkdir(parents=True, exist_ok=True)
        for img_id in ids:
            infer_single(self.model, self.cfg, img_id, audit_dir)

