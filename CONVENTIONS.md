# Project Conventions

## Image representation
- Resolution: 64 x 64
- Channels: RGB
- Tensor layout: NCHW
- Dtype: float32
- Value range: [-1, 1]

## Labels
- Number of classes: 6
- Label dtype: int64
- Class-to-index mapping must be loaded from configs/classes.json.
- Never hard-code class indices.

## Data splits
- Training: train20 or train100 only.
- Validation: model selection and early stopping.
- Test: final evaluation on Day 4 only.

## Reproducibility
- Base seed: 42
- Classifier seeds: 0, 1, 2

## Git workflow
- main is the integration branch.
- Each teammate works on a feature branch.
- Changes are reviewed before merging.
- Checkpoints and generated samples are not committed.

## Model interfaces
- All generators expose the same external generate() interface.
- All generated images use RGB, 64x64, and [-1, 1].
- Checkpoints must contain model configuration and experiment metadata.
