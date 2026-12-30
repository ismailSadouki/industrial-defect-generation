"""ResNet-18 classifier for industrial defect classification."""

import torch
import torch.nn as nn
from torchvision.models import resnet18

from evaluation.metrics import compute_classification_metrics

class DefectClassifier(nn.Module):
    """ResNet-18 adapted for six industrial defect classes."""

    def __init__(self, num_classes=6):
        super(DefectClassifier, self).__init__()

        self.backbone = resnet18(weights=None)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)


    def extract_features(self, x):
        """Extract 512-dimensional penultimate ResNet-18 features.

        Args:
            x: Tensor of shape (B, 3, H, W).

        Returns:
            Features of shape (B, 512).
        """
        if x.ndim != 4 or x.size(1) != 3:
            raise ValueError("Expected input shape (B, 3, H, W).")

        backbone = self.backbone

        x = backbone.conv1(x)
        x = backbone.bn1(x)
        x = backbone.relu(x)
        x = backbone.maxpool(x)

        x = backbone.layer1(x)
        x = backbone.layer2(x)
        x = backbone.layer3(x)
        x = backbone.layer4(x)

        x = backbone.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x):
        """Return class logits.

        Args:
            x: Float tensor of shape (B, 3, 64, 64).

        Returns:
            Logits of shape (B, num_classes).
        """
        if x.ndim != 4:
            raise ValueError(
                "Expected input shape (B, C, H, W), "
                "got {}".format(tuple(x.shape))
            )

        if x.size(1) != 3:
            raise ValueError(
                "Expected 3 RGB channels, got {}".format(x.size(1))
            )

        return self.backbone(x)


def evaluate_classifier(
    model,
    dataloader,
    device,
    class_names,
):
    """
    Evaluate a classifier over a complete dataloader.

    Returns:
        Dictionary containing validation loss and classification metrics.
    """
    model.eval()

    criterion = nn.CrossEntropyLoss(reduction="sum")

    all_targets = []
    all_predictions = []

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            if logits.ndim != 2 or logits.size(1) != len(class_names):
                raise ValueError("Unexpected classifier output shape.")

            loss = criterion(logits, labels)

            predictions = torch.argmax(logits, dim=1)

            total_loss += loss.item()
            total_samples += labels.size(0)

            all_targets.append(labels.cpu())
            all_predictions.append(predictions.cpu())

    if total_samples == 0:
        raise ValueError("Cannot evaluate an empty dataloader.")

    y_true = torch.cat(all_targets)
    y_pred = torch.cat(all_predictions)

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=len(class_names),
        class_names=class_names,
    )

    metrics["loss"] = total_loss / total_samples

    return metrics