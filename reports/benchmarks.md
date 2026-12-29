# GPU Benchmark Results

Date: 2026-12-29

## ResNet-18 classifier

| Parameter | Value |
|---|---:|
| Input resolution | 64x64 RGB |
| Batch size | 64 |
| Precision | AMP (CUDA) |
| Warm-up steps | 5 |
| Measured steps | 20 |
| Seconds per step | 0.1165 |
| Peak allocated GPU memory | 0.263 GB |
| train100 steps per epoch | 10 |
| Estimated epoch time | 1.17 seconds |

### Notes

- Each measured step includes forward pass, cross-entropy loss,
  backward pass, and optimizer update.
- Timing excludes warm-up.
- Peak memory is PyTorch allocated memory, not total GPU usage.
- Epoch duration is estimated from step time and DataLoader length.
- Validation and checkpoint overhead are excluded.
- The benchmark skips partial batches to maintain batch size 64.

### Hardware metadata

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| Total VRAM | 4096 MiB (4 GB) |
| NVIDIA driver | 610.43.02 |