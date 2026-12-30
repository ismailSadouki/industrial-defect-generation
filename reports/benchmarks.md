# Training Benchmarks

Date: 2026-12-29

## Conditional DDPM

### Environment
- GPU: NVIDIA RTX 3050 Laptop GPU (4 GB)
- PyTorch: 2.4.1+cu121
- Precision: Automatic Mixed Precision (AMP)
- Model: ConditionalUNet
- Base channels: 64
- Diffusion steps: 1000
- Optimizer: Adam
- Learning rate: 0.0002

### Benchmark configuration
- Dataset: train100
- Batch size: 16
- Warm-up steps: 2
- Measured steps: 20

### Results

| Metric | Result |
|---|---:|
| Mean training step | 0.146 s |
| Peak allocated VRAM | 0.88 GB |
| train20 batches per epoch | 8 |
| train20 estimated training time | 1.17 s |
| train100 batches per epoch | 38 |
| train100 estimated training time | 5.55 s |

### Decision
Batch size 16 is viable. No OOM occurred, so no batch-size
reduction is necessary.

Epoch estimates include training steps only. They exclude
validation, checkpoint saving, and sample generation.

## ResNet-18 Classifier

### Benchmark configuration
- Dataset: train100
- Batch size: 64
- Warm-up steps: 5
- Measured steps: 20
- Optimizer: AdamW
- Precision: Automatic Mixed Precision (AMP)

### Results

| Metric | Result |
|---|---:|
| Mean training step | 0.4721 s |
| Peak allocated VRAM | 0.263 GB |
| train100 batches per epoch | 10 |
| train100 estimated training time | 4.72 s |

Epoch estimates include training steps only. They exclude
validation, checkpoint saving, and sample generation.
