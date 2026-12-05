import torch

from app.partial_labels import CoveredBCE, PartialValidator


def test_unknown_negative_has_no_gradient_but_annotated_positive_does():
    loss = CoveredBCE()
    loss.coverage = torch.tensor([[True, False, False]])
    logits = torch.zeros((1, 2, 3), requires_grad=True)
    targets = torch.tensor([[[0.0, 0.0, 0.7], [0.0, 0.0, 0.0]]])
    loss(logits, targets).sum().backward()
    assert logits.grad[0, 0, 0] > 0
    assert logits.grad[0, 0, 1] == 0
    assert logits.grad[0, 0, 2] != 0
    assert logits.grad[0, 1, 2] == 0


def test_validation_excludes_unverified_classes_from_predictions_and_targets(
    monkeypatch,
):
    captured = {}
    monkeypatch.setattr(
        PartialValidator.__mro__[1],
        "update_metrics",
        lambda self, preds, batch: captured.update(preds=preds, batch=batch),
    )
    validator = object.__new__(PartialValidator)
    validator.coverage = {"first.jpg": [0], "second.jpg": [1]}
    batch = {
        "im_file": ["first.jpg", "second.jpg"],
        "cls": torch.tensor([[0.0], [1.0], [1.0], [0.0]]),
        "batch_idx": torch.tensor([0.0, 0.0, 1.0, 1.0]),
        "bboxes": torch.zeros((4, 4)),
    }
    predictions = [
        {
            "cls": torch.tensor([0.0, 1.0]),
            "conf": torch.ones(2),
            "bboxes": torch.zeros((2, 4)),
        }
        for _ in range(2)
    ]
    validator.update_metrics(predictions, batch)
    assert captured["batch"]["cls"].view(-1).tolist() == [0, 1]
    assert [p["cls"].tolist() for p in captured["preds"]] == [[0], [1]]
    assert len(batch["cls"]) == 4


def test_partial_loss_runs_through_actual_yolo_forward_and_backward():
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    from app.partial_labels import PartialDetectionLoss

    model = YOLO("yolo11n.yaml").model
    model.requires_grad_(True)
    model.args = get_cfg()
    model.train()
    predictions = model(torch.rand((2, 3, 64, 64)))
    criterion = PartialDetectionLoss(model, {"a.jpg": [0], "b.jpg": []})
    batch = {
        "im_file": ["a.jpg", "b.jpg"],
        "batch_idx": torch.tensor([0.0]),
        "cls": torch.tensor([[0.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
    }
    losses, _detached = criterion(predictions, batch)
    assert torch.isfinite(losses).all()
    losses.sum().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
