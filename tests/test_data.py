import torch
import pytest

from data_pipeline.dataset import DefectDataset
from data_pipeline.loaders import create_dataloader


@pytest.mark.parametrize(
    "list_file, expected_size",
    [
        ("data_prep/train20.csv", 120),
        ("data_prep/train100.csv", 600),
    ],
)
def test_dataset_basic_properties(list_file, expected_size):
    dataset = DefectDataset(list_file=list_file)

    assert len(dataset) == expected_size

    image, label = dataset[0]

    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 64, 64)
    assert image.dtype == torch.float32
    assert torch.isfinite(image).all()
    assert image.min().item() >= -1.0
    assert image.max().item() <= 1.0

    assert isinstance(label, torch.Tensor)
    assert label.ndim == 0
    assert label.dtype == torch.int64
    assert 0 <= label.item() < 6


@pytest.mark.parametrize(
    "list_file",
    [
        "data_prep/train20.csv",
        "data_prep/train100.csv",
    ],
)
def test_dataloader_batch(list_file):
    loader = create_dataloader(
        list_file=list_file,
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    images, labels = next(iter(loader))

    assert images.shape == (16, 3, 64, 64)
    assert images.dtype == torch.float32
    assert torch.isfinite(images).all()
    assert images.min().item() >= -1.0
    assert images.max().item() <= 1.0

    assert labels.shape == (16,)
    assert labels.dtype == torch.int64
    assert torch.all((labels >= 0) & (labels < 6))


def test_train20_class_balance():
    dataset = DefectDataset(list_file="data_prep/train20.csv")

    counts = [0] * 6

    for _, label in dataset:
        counts[label.item()] += 1

    assert counts == [20, 20, 20, 20, 20, 20]


def test_train100_class_balance():
    dataset = DefectDataset(list_file="data_prep/train100.csv")

    counts = [0] * 6

    for _, label in dataset:
        counts[label.item()] += 1

    assert counts == [100, 100, 100, 100, 100, 100]
