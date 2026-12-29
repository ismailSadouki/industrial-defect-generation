import time

import torch
import torch.nn as nn

from data_pipeline.loaders import create_dataloader
from evaluation.classifier import DefectClassifier


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")
    batch_size = 64
    warmup_steps = 5
    measured_steps = 20

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Batch size:", batch_size)
    print("AMP: enabled")

    loader = create_dataloader(
        list_file="data_prep/train100.csv",
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        seed=42,
    )

    model = DefectClassifier(num_classes=6).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    model.train()

    def train_step(images, labels):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=True):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    # Warm-up: initialize CUDA kernels, cuDNN algorithms and optimizer state.
    iterator = iter(loader)
    completed = 0

    while completed < warmup_steps:
        try:
            images, labels = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            continue

        if images.size(0) != batch_size:
            continue

        train_step(images, labels)
        completed += 1

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Measure 20 full training steps.
    iterator = iter(loader)
    start = time.perf_counter()

    completed = 0
    while completed < measured_steps:
        try:
            images, labels = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            continue

        if images.size(0) != batch_size:
            continue

        train_step(images, labels)
        completed += 1

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    seconds_per_step = elapsed / measured_steps
    peak_memory_gb = torch.cuda.max_memory_allocated() / 1e9
    steps_per_epoch = len(loader)
    estimated_epoch_seconds = seconds_per_step * steps_per_epoch

    print("\n===== BENCHMARK RESULTS =====")
    print("Measured steps:", measured_steps)
    print("Elapsed time:", round(elapsed, 3), "seconds")
    print("Seconds per step:", round(seconds_per_step, 4))
    print("Peak allocated GPU memory:", round(peak_memory_gb, 3), "GB")
    print("Steps per train100 epoch:", steps_per_epoch)
    print("Estimated epoch time:", round(estimated_epoch_seconds, 2), "seconds")
    print("Estimated epoch time:", round(estimated_epoch_seconds / 60, 2), "minutes")


if __name__ == "__main__":
    main()
