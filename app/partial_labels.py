"""Loss и проверка для фотографий с неполной разметкой классов."""

import copy
import json
from pathlib import Path

import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils.loss import v8DetectionLoss


class CoveredBCE(nn.BCEWithLogitsLoss):
    def __init__(self):
        super().__init__(reduction="none")
        self.coverage = None

    def forward(self, predictions, targets):
        losses = super().forward(predictions, targets)
        # Неизвестный класс может присутствовать в кадре. Его отсутствие в txt
        # не даёт оснований учить модель подавлять все его предсказания.
        active = self.coverage[:, None, :] | targets.gt(0)
        return losses * active


class PartialDetectionLoss(v8DetectionLoss):
    def __init__(self, model, coverage):
        super().__init__(model)
        self.coverage = coverage
        self.bce = CoveredBCE()

    def __call__(self, preds, batch):
        valid = torch.zeros(
            (len(batch["im_file"]), self.nc), dtype=torch.bool, device=self.device
        )
        for i, path in enumerate(batch["im_file"]):
            valid[i, self.coverage[Path(path).name]] = True
        self.bce.coverage = valid
        return super().__call__(preds, batch)


class PartialValidator(DetectionValidator):
    def __init__(self, *args, coverage, **kwargs):
        super().__init__(*args, **kwargs)
        self.coverage = coverage

    def update_metrics(self, preds, batch):
        copied = dict(batch)
        keep_targets = torch.zeros_like(batch["batch_idx"], dtype=torch.bool)
        filtered = []
        for i, (path, pred) in enumerate(zip(batch["im_file"], preds, strict=True)):
            verified = torch.tensor(
                self.coverage[Path(path).name], device=batch["cls"].device
            )
            keep_targets |= (batch["batch_idx"] == i) & torch.isin(
                batch["cls"].view(-1), verified
            )
            keep = torch.isin(pred["cls"], verified.to(pred["cls"].device))
            filtered.append({key: value[keep] for key, value in pred.items()})
        for key in ("cls", "bboxes", "batch_idx"):
            copied[key] = batch[key][keep_targets]
        return super().update_metrics(filtered, copied)


class PartialTrainer(DetectionTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.coverage = json.loads(
            (Path(self.args.data).parent / "coverage.json").read_text()
        )
        self.add_callback("on_pretrain_routine_end", self.install_loss)

    def install_loss(self, trainer):
        self.model.criterion = PartialDetectionLoss(self.model, self.coverage)
        if self.ema is not None:
            self.ema.ema.criterion = PartialDetectionLoss(self.ema.ema, self.coverage)

    def get_validator(self):
        self.loss_names = ("box_loss", "cls_loss", "dfl_loss")
        return PartialValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy.copy(self.args),
            _callbacks=self.callbacks,
            coverage=self.coverage,
        )
