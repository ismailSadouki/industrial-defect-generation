import torch
from torch.utils.data import DataLoader

from data_pipeline.dataset import DefectDataset


def create_dataloader(
    list_file,
    batch_size,
    shuffle=False,
    data_root="data",
    classes_file="configs/classes.json",
    num_workers=2,
    seed=42,
):
    dataset = DefectDataset(
        list_file=list_file,
        data_root=data_root,
        classes_file=classes_file,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        generator=generator,
        drop_last=False,
    )
